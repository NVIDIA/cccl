# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from typing import Callable, cast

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
from .._serialization import (
    BUILD_RESULTS,
    CONDITIONAL,
    ENUM,
    ITER,
    OP,
    VALUE,
    Serializable,
)
from .._utils import get_init_kind
from .._utils.protocols import get_data_pointer, get_dtype, validate_and_get_stream
from .._utils.temp_storage_buffer import TempStorageBuffer
from ..determinism import Determinism
from ..op import UNCHANGED, OpAdapter, _Unchanged, make_op_adapter, rebind_op_state
from ..typing import (
    DeviceArrayLike,
    GpuStruct,
    IteratorBase,
    IteratorT,
    Operator,
    _Struct,
)


class _Reduce(Serializable):
    __slots__ = [
        "_bound_build_result",
        "d_in_cccl",
        "d_out_cccl",
        "h_init_cccl",
        "op_cccl",
        "init_kind",
        "build_results",
        "device_reduce_fn",
        "_args_with_unset_state",
        # Perf cache, keyed by identity (strong ref, so no GC-reuse false
        # positives). h_init isn't cached this way: it's mutable, and
        # identity can't detect an in-place change.
        "_last_loaded_build_result",
    ]

    __serialization_schema__ = (
        ("init_kind", ENUM(_bindings.InitKind)),
        ("d_in_cccl", ITER),
        ("d_out_cccl", ITER),
        ("op_cccl", OP),
        (
            "h_init_cccl",
            CONDITIONAL(
                "init_kind",
                {
                    _bindings.InitKind.NO_INIT: None,
                    _bindings.InitKind.VALUE_INIT: VALUE,
                },
            ),
        ),
        ("build_results", BUILD_RESULTS(_bindings.DeviceReduceBuildResult)),
    )

    # TODO: constructor shouldn't require concrete `d_in`, `d_out`:
    def __init__(
        self,
        d_in: DeviceArrayLike | IteratorT,
        d_out: DeviceArrayLike | IteratorT,
        op: OpAdapter,
        h_init: np.ndarray | GpuStruct | None,
        determinism: Determinism,
        compute_capability=None,
    ):
        self.d_in_cccl = cccl.to_cccl_input_iter(d_in)
        self.d_out_cccl = cccl.to_cccl_output_iter(d_out)

        self.init_kind = get_init_kind(h_init)

        self.h_init_cccl: _bindings.Value | None

        match self.init_kind:
            case _bindings.InitKind.NO_INIT:
                # The non-deterministic (atomic) kernel folds the initial value
                # into block zero's aggregate, so it requires one to exist.
                if Determinism(determinism) is Determinism.NOT_GUARANTEED:
                    raise ValueError(
                        "h_init=None is not supported with Determinism.NOT_GUARANTEED"
                    )
                self.h_init_cccl = None
                value_type = get_value_type(d_in)
                init_value_type_info = self.d_in_cccl.value_type

            case _bindings.InitKind.FUTURE_VALUE_INIT:
                raise ValueError(
                    "Passing a device array as h_init is not supported for reduction"
                )

            case _bindings.InitKind.VALUE_INIT:
                h_init_typed = cast("np.ndarray | GpuStruct", h_init)
                self.h_init_cccl = cccl.to_cccl_value(h_init_typed)
                value_type = get_value_type(h_init_typed)
                init_value_type_info = self.h_init_cccl.type

        # Compile the op with value types
        self.op_cccl = op.compile((value_type, value_type), value_type)

        # The compute method is bound lazily on the first __call__.
        self._last_loaded_build_result = None
        self._args_with_unset_state: tuple[str, ...] = ()
        self.build_results, self._bound_build_result = cache_build_results(
            _bindings.DeviceReduceBuildResult,
            d_in,
            d_out,
            op,
            h_init,
            determinism,
            self.init_kind,
            compute_capability=compute_capability,
            builder=lambda: cccl.build_for_ccs(
                _bindings.DeviceReduceBuildResult,
                self.d_in_cccl,
                self.d_out_cccl,
                self.op_cccl,
                init_value_type_info,
                self.init_kind,
                determinism,
                compute_capability=compute_capability,
            ),
        )

    def _after_deserialize(self) -> None:
        # deserialize() bypasses __init__ (see Serializable.deserialize),
        # where this cache is otherwise initialized -- without this, a
        # deserialized _Reduce would raise AttributeError the first time
        # _bind_device_reduce_fn reads it.
        self._last_loaded_build_result = None
        # The descriptor codecs restore sizes and types with zero-filled state.
        self._args_with_unset_state = ("op",) if self.op_cccl.state else ()
        if self.init_kind is _bindings.InitKind.VALUE_INIT:
            self._args_with_unset_state += ("h_init",)

    def _copy_for_factory(
        self,
        *,
        op: Operator,
        h_init: np.ndarray | GpuStruct | ProxyValue | None = None,
        **kwargs,
    ) -> _Reduce:
        # The factory cache already selected the device. Reuse the loaded
        # build result so calls through the copy need no device query.
        executor = self._copy_descriptors(bound_build_result=self._bound_build_result)
        rebind_op_state(executor.op_cccl, op)
        if isinstance(h_init, ProxyValue):
            executor._args_with_unset_state = ("h_init",)
        else:
            if h_init is not None:
                executor.h_init_cccl = cccl.to_cccl_value(h_init)
            executor._args_with_unset_state = ()
        return executor

    def _bind_device_reduce_fn(self, loaded_build_result) -> None:
        # Derived from the loaded build result (not serialized); bound at __call__
        # once resolve_build_result picks + loads the current device's build result.
        # compute() handles both init kinds: it ignores h_init for NO_INIT builds.
        # Perf: device_reduce_fn depends only on loaded_build_result's
        # identity, so skip re-deriving it when that's unchanged.
        if loaded_build_result is self._last_loaded_build_result:
            return
        if Determinism(loaded_build_result.determinism) is Determinism.NOT_GUARANTEED:
            self.device_reduce_fn = loaded_build_result.compute_nondeterministic
        else:
            self.device_reduce_fn = loaded_build_result.compute
        self._last_loaded_build_result = loaded_build_result

    def __call__(
        self,
        *,
        temp_storage,
        d_in,
        d_out,
        num_items: int,
        op: Callable | OpAdapter | _Unchanged = UNCHANGED,
        h_init: np.ndarray | GpuStruct | None | _Unchanged = UNCHANGED,
        stream=None,
    ):
        """``op``/``h_init`` default to ``UNCHANGED``: omit them to reuse
        whatever was last bound (construction, or a previous call that
        passed them), skipping their re-derivation entirely.

        A cloned or deserialized executor requires an explicit ``h_init``
        if it uses an initializer, and an explicit ``op`` if the operator
        has runtime state. After binding, later calls may omit them.
        """
        args_with_unset_state = self._args_with_unset_state
        if args_with_unset_state:
            if h_init is UNCHANGED and "h_init" in args_with_unset_state:
                raise ValueError(
                    "Pass h_init explicitly to bind the reduction initializer"
                )
            if op is UNCHANGED and "op" in args_with_unset_state:
                raise ValueError(
                    "Pass op explicitly to bind the reduction operator state"
                )

        # Select (and lazily load) the current device's build result, then bind the
        # derived compute fn from it.
        loaded_build_result = cccl.resolve_build_result(
            self.build_results, self._bound_build_result
        )
        self._bind_device_reduce_fn(loaded_build_result)

        set_cccl_iterator_state(self.d_in_cccl, d_in)
        set_cccl_iterator_state(self.d_out_cccl, d_out)

        # Derive the operator state before changing the initializer, and
        # publish it only after the initializer update succeeds.
        op_state = make_op_adapter(op).get_state() if op is not UNCHANGED else None

        if h_init is not UNCHANGED and self.init_kind is _bindings.InitKind.VALUE_INIT:
            # We know that h_init_cccl is a Value here, so this cast tells MyPy
            # what the actual type is. cast() is a no-op at runtime, which makes
            # it better than isinstance() since this is a hot path and we have
            # to minimize the work we do prior to calling the kernel.
            self.h_init_cccl = cast(_bindings.Value, self.h_init_cccl)
            set_cccl_value_state(
                self.h_init_cccl, cast("np.ndarray | GpuStruct", h_init)
            )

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

        temp_storage_bytes = self.device_reduce_fn(
            d_temp_storage,
            temp_storage_bytes,
            self.d_in_cccl,
            self.d_out_cccl,
            num_items,
            self.op_cccl,
            self.h_init_cccl,
            stream_handle,
        )
        return temp_storage_bytes


@cache_with_registered_key_functions(copy_result=_Reduce._copy_for_factory)
def make_reduce_into(
    *,
    d_in: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    op: Operator,
    h_init: np.ndarray | GpuStruct | None = None,
    **kwargs,
):
    """Computes a device-wide reduction using the specified binary ``op`` and initial value ``init``.

    Example:
        Below, ``make_reduce_into`` is used to create a reduction object that can be reused.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/reduction/reduce_object.py
            :language: python
            :start-after: # example-begin


    Args:
        d_in: Device array or iterator containing the input sequence of data items
        d_out: Device array (of size 1) or iterator that will store the result of the reduction
        op: Binary operator to apply.
            The signature is ``(T, T) -> T``, where ``T`` is the data type of
            the initial value ``h_init`` (or of the input items when ``h_init``
            is None).
            Keep any captured device arrays alive at their bound addresses
            through completion of every launch that uses that operator state,
            including calls that omit ``op``. Pass ``op`` again to refresh the
            binding if those addresses change.
        h_init: Numpy array or GPU struct storing initial value of the
            reduction, or None for no initial value
        compute_capability: Compute capability, or list of capabilities, to
            build for ahead of time. Accepts a packed int (e.g. ``90``), a
            ``(major, minor)`` pair, a string (e.g. ``"9.0"``), or a list
            thereof. When ``None`` (the default), the current device's
            architecture is used.

    Returns:
        A callable reduction executor with bindings independent of other factory results.
    """
    if h_init is not None:
        try:
            accum_dtype = get_dtype(h_init)
        except (AttributeError, TypeError) as e:
            raise TypeError(
                "Could not determine accumulator dtype from h_init; "
                "expected numpy array or object with .dtype"
            ) from e

        # Validate d_in and d_out if they are device arrays (iterators may not expose
        # dtype reliably here). Additionally, only require equality of dtypes for
        # struct objects; mixed scalar dtypes (e.g. int8 input with int64 output)
        # is acceptable
        if isinstance(h_init, _Struct):
            for arr, name in ((d_in, "input"), (d_out, "output")):
                if isinstance(arr, IteratorBase):
                    continue

                dtype = get_dtype(arr)
                if dtype != accum_dtype:
                    raise TypeError(
                        f"reduce_into dtype mismatch: {name} dtype {dtype} != "
                        f"accumulator dtype {accum_dtype}. "
                        f"Ensure {name} elements and h_init have identical dtype to "
                        "avoid truncation or misinterpretation."
                    )

    op_adapter = make_op_adapter(op)
    return _Reduce(
        d_in,
        d_out,
        op_adapter,
        h_init,
        kwargs.get("determinism", Determinism.RUN_TO_RUN),
        compute_capability=kwargs.get("compute_capability"),
    )


def reduce_into(
    *,
    d_in: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    num_items: int,
    op: Operator,
    h_init: np.ndarray | GpuStruct | None = None,
    stream=None,
    **kwargs,
):
    """
    Performs device-wide reduction.

    This function automatically handles temporary storage allocation and execution.

    Example:
        Below, ``reduce_into`` is used to compute the sum of a sequence of integers.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/reduction/sum_reduction.py
            :language: python
            :start-after: # example-begin

    Args:
        d_in: Device array or iterator containing the input sequence of data items
        d_out: Device array or iterator to store the result of the reduction
        num_items: Number of items to reduce
        op: Binary operator to apply.
            The signature is ``(T, T) -> T``, where ``T`` is the data type of
            the initial value ``h_init`` (or of the input items when ``h_init``
            is None).
        h_init: Initial value for the reduction, or None for no initial value.
            With None, the result is the reduction of just the input elements
            (equivalent to having the first element of ``d_in`` be the initial
            value). If ``num_items`` is also zero, ``d_out`` is unmodified.
        stream: CUDA stream for the operation (optional)
    """
    reducer = make_reduce_into(d_in=d_in, d_out=d_out, op=op, h_init=h_init, **kwargs)
    tmp_storage_bytes = reducer(
        temp_storage=None,
        d_in=d_in,
        d_out=d_out,
        num_items=num_items,
        op=op,
        h_init=h_init,
        stream=stream,
    )
    tmp_storage = TempStorageBuffer(tmp_storage_bytes, stream)
    reducer(
        temp_storage=tmp_storage,
        d_in=d_in,
        d_out=d_out,
        num_items=num_items,
        stream=stream,
    )
