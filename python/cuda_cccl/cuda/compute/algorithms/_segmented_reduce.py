# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np

from .. import _bindings
from .. import _cccl_interop as cccl
from .._caching import cache_build_results, cache_with_registered_key_functions
from .._cccl_interop import (
    get_value_type,
    set_cccl_iterator_state,
    set_cccl_value_state,
)
from .._proxy import ProxyValue
from .._serialization import BUILD_RESULTS, ITER, OP, VALUE, Serializable
from .._utils.protocols import (
    get_data_pointer,
    validate_and_get_stream,
)
from .._utils.temp_storage_buffer import TempStorageBuffer
from ..op import UNCHANGED, OpAdapter, _Unchanged, make_op_adapter, rebind_op_state
from ..typing import DeviceArrayLike, GpuStruct, IteratorT, Operator

try:
    from .._build_info import USING_V2  # type: ignore[import-not-found]
except ImportError:
    USING_V2 = False


def _normalize_max_segment_size(max_segment_size: int | None) -> int:
    if max_segment_size is None:
        return 0  # CCCL.c treats 0 as "not specified"
    if USING_V2 and max_segment_size > 0:
        warnings.warn(
            "max_segment_size is not used by the v2 backend and will be ignored",
            stacklevel=3,
        )
        return 0
    return max_segment_size


class _SegmentedReduce(Serializable):
    __slots__ = [
        "_bound_build_result",
        "build_results",
        "d_in_cccl",
        "d_out_cccl",
        "start_offsets_in_cccl",
        "end_offsets_in_cccl",
        "h_init_cccl",
        "op_cccl",
        "_args_with_unset_state",
    ]

    __serialization_schema__ = (
        ("d_in_cccl", ITER),
        ("d_out_cccl", ITER),
        ("start_offsets_in_cccl", ITER),
        ("end_offsets_in_cccl", ITER),
        ("h_init_cccl", VALUE),
        ("op_cccl", OP),
        ("build_results", BUILD_RESULTS(_bindings.DeviceSegmentedReduceBuildResult)),
    )

    def __init__(
        self,
        d_in: DeviceArrayLike | IteratorT,
        d_out: DeviceArrayLike | IteratorT,
        start_offsets_in: DeviceArrayLike | IteratorT,
        end_offsets_in: DeviceArrayLike | IteratorT,
        op: OpAdapter,
        h_init: np.ndarray | GpuStruct,
        compute_capability=None,
    ):
        self.d_in_cccl = cccl.to_cccl_input_iter(d_in)
        self.d_out_cccl = cccl.to_cccl_output_iter(d_out)
        self.start_offsets_in_cccl = cccl.to_cccl_input_iter(start_offsets_in)
        self.end_offsets_in_cccl = cccl.to_cccl_input_iter(end_offsets_in)
        self.h_init_cccl = cccl.to_cccl_value(h_init)

        # Compile the op with value types
        value_type = get_value_type(h_init)

        self.op_cccl = op.compile((value_type, value_type), value_type)
        self._args_with_unset_state: tuple[str, ...] = ()

        self.build_results, self._bound_build_result = cache_build_results(
            _bindings.DeviceSegmentedReduceBuildResult,
            d_in,
            d_out,
            start_offsets_in,
            end_offsets_in,
            op,
            h_init,
            compute_capability=compute_capability,
            builder=lambda: cccl.build_for_ccs(
                _bindings.DeviceSegmentedReduceBuildResult,
                self.d_in_cccl,
                self.d_out_cccl,
                self.start_offsets_in_cccl,
                self.end_offsets_in_cccl,
                self.op_cccl,
                self.h_init_cccl,
                compute_capability=compute_capability,
            ),
        )

    def _after_deserialize(self) -> None:
        self._args_with_unset_state = (
            ("op", "h_init") if self.op_cccl.state else ("h_init",)
        )

    def _copy_for_factory(
        self, *, op: Operator, h_init: np.ndarray | GpuStruct, **kwargs
    ) -> _SegmentedReduce:
        executor = self._copy_descriptors(bound_build_result=self._bound_build_result)
        rebind_op_state(executor.op_cccl, op)
        executor.h_init_cccl = cccl.to_cccl_value(h_init)
        executor._args_with_unset_state = (
            ("h_init",) if isinstance(h_init, ProxyValue) else ()
        )
        return executor

    def __call__(
        self,
        *,
        temp_storage,
        d_in,
        d_out,
        num_segments: int,
        start_offsets_in,
        end_offsets_in,
        op: Callable | OpAdapter | _Unchanged = UNCHANGED,
        h_init=UNCHANGED,
        max_segment_size: int | None = None,
        stream=None,
    ):
        """``op``/``h_init`` default to ``UNCHANGED``: omit them to reuse
        whatever was last bound (construction, or a previous call that
        passed them), skipping their re-derivation entirely.

        After cloning or deserializing, pass ``h_init`` and any stateful ``op``
        explicitly before omitting them on later calls.
        """
        args_with_unset_state = self._args_with_unset_state
        if args_with_unset_state:
            if h_init is UNCHANGED and "h_init" in args_with_unset_state:
                raise ValueError(
                    "Pass h_init explicitly to set the segmented reduction initializer"
                )
            if op is UNCHANGED and "op" in args_with_unset_state:
                raise ValueError(
                    "Pass op explicitly to set the segmented reduction operator state"
                )

        # Select (and lazily load) the build result for the current device.
        loaded_build_result = cccl.resolve_build_result(
            self.build_results, self._bound_build_result
        )

        if num_segments > np.iinfo(np.int32).max:
            raise RuntimeError(
                "Segmented sort does not currently support more than 2^31-1 segments."
            )

        max_segment_size = _normalize_max_segment_size(max_segment_size)

        set_cccl_iterator_state(self.d_in_cccl, d_in)
        set_cccl_iterator_state(self.d_out_cccl, d_out)
        set_cccl_iterator_state(self.start_offsets_in_cccl, start_offsets_in)
        set_cccl_iterator_state(self.end_offsets_in_cccl, end_offsets_in)

        # Publish the new operator state only after the initializer update succeeds.
        op_state = make_op_adapter(op).get_state() if op is not UNCHANGED else None

        if h_init is not UNCHANGED:
            set_cccl_value_state(self.h_init_cccl, h_init)

        if op_state is not None:
            self.op_cccl.state = op_state
        if args_with_unset_state:
            self._args_with_unset_state = ()

        stream_handle = validate_and_get_stream(stream)

        if temp_storage is None:
            temp_storage_bytes = 0
            d_temp_storage = 0
        else:
            temp_storage_bytes = temp_storage.nbytes
            d_temp_storage = get_data_pointer(temp_storage)

        temp_storage_bytes = loaded_build_result.compute(
            d_temp_storage,
            temp_storage_bytes,
            self.d_in_cccl,
            self.d_out_cccl,
            num_segments,
            self.start_offsets_in_cccl,
            self.end_offsets_in_cccl,
            self.op_cccl,
            self.h_init_cccl,
            max_segment_size,
            stream_handle,
        )
        return temp_storage_bytes


@cache_with_registered_key_functions(copy_result=_SegmentedReduce._copy_for_factory)
def make_segmented_reduce(
    *,
    d_in: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    start_offsets_in: DeviceArrayLike | IteratorT,
    end_offsets_in: DeviceArrayLike | IteratorT,
    op: Operator,
    h_init: np.ndarray | GpuStruct,
    compute_capability=None,
):
    """Computes a device-wide segmented reduction using the specified binary ``op`` and initial value ``init``.

    Example:
        Below, ``make_segmented_reduce`` is used to create a segmented reduction object that can be reused.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/segmented/segmented_reduce_object.py
            :language: python
            :start-after: # example-begin


    Args:
        d_in: Device array or iterator containing the input sequence of data items
        d_out: Device array that will store the result of the reduction
        start_offsets_in: Device array or iterator containing offsets to start of segments
        end_offsets_in: Device array or iterator containing offsets to end of segments
        op: Binary operator to apply.
            The signature is ``(T, T) -> T``, where ``T`` is
            the data type of the initial value ``h_init``.
        init: Numpy array storing initial value of the reduction
        compute_capability: Compute capability, or list of capabilities, to
            build for ahead of time. Accepts a packed int (e.g. ``90``), a
            ``(major, minor)`` pair, a string (e.g. ``"9.0"``), or a list
            thereof. When ``None`` (the default), the current device's
            architecture is used.

    Returns:
        A callable reduction executor with independent operator and initializer state.
    """
    op_adapter = make_op_adapter(op)
    return _SegmentedReduce(
        d_in,
        d_out,
        start_offsets_in,
        end_offsets_in,
        op_adapter,
        h_init,
        compute_capability=compute_capability,
    )


def segmented_reduce(
    *,
    d_in: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    num_segments: int,
    start_offsets_in: DeviceArrayLike | IteratorT,
    end_offsets_in: DeviceArrayLike | IteratorT,
    op: Operator,
    h_init: np.ndarray | GpuStruct,
    max_segment_size: int | None = None,
    stream=None,
):
    """
    Performs device-wide segmented reduction.

    This function automatically handles temporary storage allocation and execution.

    Example:
        Below, ``segmented_reduce`` is used to compute the minimum value of segments in a sequence of integers.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/segmented/segmented_reduce_basic.py
            :language: python
            :start-after: # example-begin


    Args:
        d_in: Device array or iterator containing the input sequence of data items
        d_out: Device array to store the result of the reduction for each segment
        num_segments: Number of segments to reduce
        start_offsets_in: Device array or iterator containing the sequence of beginning offsets
        end_offsets_in: Device array or iterator containing the sequence of ending offsets
        op: Binary operator to apply.
            The signature is ``(T, T) -> T``, where ``T`` is
            the data type of the initial value ``h_init``.
        h_init: Initial value for the reduction
        max_segment_size: The number of elements in the largest segment (optional)
            If provided, this information is used to dispatch to the
            optimal kernel for best performance.
        stream: CUDA stream for the operation (optional)
    """
    reducer = make_segmented_reduce(
        d_in=d_in,
        d_out=d_out,
        start_offsets_in=start_offsets_in,
        end_offsets_in=end_offsets_in,
        op=op,
        h_init=h_init,
    )
    # Handle the hint once before querying and then executing the same reducer.
    max_segment_size = _normalize_max_segment_size(max_segment_size)
    tmp_storage_bytes = reducer(
        temp_storage=None,
        d_in=d_in,
        d_out=d_out,
        num_segments=num_segments,
        start_offsets_in=start_offsets_in,
        end_offsets_in=end_offsets_in,
        max_segment_size=max_segment_size,
        stream=stream,
    )
    tmp_storage = TempStorageBuffer(tmp_storage_bytes, stream)
    reducer(
        temp_storage=tmp_storage,
        d_in=d_in,
        d_out=d_out,
        num_segments=num_segments,
        start_offsets_in=start_offsets_in,
        end_offsets_in=end_offsets_in,
        max_segment_size=max_segment_size,
        stream=stream,
    )
