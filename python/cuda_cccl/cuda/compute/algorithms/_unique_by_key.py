# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception


from __future__ import annotations

from .. import _bindings, types
from .. import _cccl_interop as cccl
from .._caching import cache_build_results, cache_with_registered_key_functions
from .._cccl_interop import set_cccl_iterator_state
from .._serialization import BUILD_RESULTS, ITER, OP, Serializable
from .._utils.protocols import (
    get_data_pointer,
    validate_and_get_stream,
)
from .._utils.temp_storage_buffer import TempStorageBuffer
from ..op import UNCHANGED, OpAdapter, _Unchanged, make_op_adapter, rebind_op_state
from ..typing import DeviceArrayLike, IteratorT, Operator


class _UniqueByKey(Serializable):
    __slots__ = [
        "_bound_build_result",
        "build_results",
        "d_in_keys_cccl",
        "d_in_items_cccl",
        "d_out_keys_cccl",
        "d_out_items_cccl",
        "d_out_num_selected_cccl",
        "op_cccl",
        "_args_with_unset_state",
    ]

    __serialization_schema__ = (
        ("d_in_keys_cccl", ITER),
        ("d_in_items_cccl", ITER),
        ("d_out_keys_cccl", ITER),
        ("d_out_items_cccl", ITER),
        ("d_out_num_selected_cccl", ITER),
        ("op_cccl", OP),
        ("build_results", BUILD_RESULTS(_bindings.DeviceUniqueByKeyBuildResult)),
    )

    def __init__(
        self,
        d_in_keys: DeviceArrayLike | IteratorT,
        d_in_items: DeviceArrayLike | IteratorT,
        d_out_keys: DeviceArrayLike | IteratorT,
        d_out_items: DeviceArrayLike | IteratorT,
        d_out_num_selected: DeviceArrayLike,
        op: OpAdapter,
        compute_capability=None,
    ):
        self.d_in_keys_cccl = cccl.to_cccl_input_iter(d_in_keys)
        self.d_in_items_cccl = cccl.to_cccl_input_iter(d_in_items)
        self.d_out_keys_cccl = cccl.to_cccl_output_iter(d_out_keys)
        self.d_out_items_cccl = cccl.to_cccl_output_iter(d_out_items)
        self.d_out_num_selected_cccl = cccl.to_cccl_output_iter(d_out_num_selected)

        # Compile the op - unique_by_key expects bool return (comparison)
        value_type = cccl.get_value_type(d_in_keys)
        self.op_cccl = op.compile((value_type, value_type), types.uint8)
        self._args_with_unset_state: tuple[str, ...] = ()

        self.build_results, self._bound_build_result = cache_build_results(
            _bindings.DeviceUniqueByKeyBuildResult,
            d_in_keys,
            d_in_items,
            d_out_keys,
            d_out_items,
            d_out_num_selected,
            op,
            compute_capability=compute_capability,
            builder=lambda: cccl.build_for_ccs(
                _bindings.DeviceUniqueByKeyBuildResult,
                self.d_in_keys_cccl,
                self.d_in_items_cccl,
                self.d_out_keys_cccl,
                self.d_out_items_cccl,
                self.d_out_num_selected_cccl,
                self.op_cccl,
                compute_capability=compute_capability,
            ),
        )

    def _after_deserialize(self) -> None:
        self._args_with_unset_state = ("op",) if self.op_cccl.state else ()

    def _copy_for_factory(self, *, op: Operator, **kwargs) -> _UniqueByKey:
        executor = self._copy_descriptors(bound_build_result=self._bound_build_result)
        rebind_op_state(executor.op_cccl, op)
        executor._args_with_unset_state = ()
        return executor

    def __call__(
        self,
        *,
        temp_storage,
        d_in_keys: DeviceArrayLike | IteratorT,
        d_in_items: DeviceArrayLike | IteratorT,
        d_out_keys: DeviceArrayLike | IteratorT,
        d_out_items: DeviceArrayLike | IteratorT,
        d_out_num_selected: DeviceArrayLike,
        op: Operator | _Unchanged = UNCHANGED,
        num_items: int,
        stream=None,
    ):
        """``op`` defaults to ``UNCHANGED``: omit it to reuse whatever was
        last bound (construction, or a previous call that passed it),
        skipping its re-derivation entirely.

        A stateful operator must be supplied explicitly after cloning or
        deserializing before later calls can omit it.
        """
        if self._args_with_unset_state and op is UNCHANGED:
            raise ValueError(
                "Pass op explicitly to set the unique-by-key operator state"
            )

        # Select (and lazily load) the build result for the current device.
        loaded_build_result = cccl.resolve_build_result(
            self.build_results, self._bound_build_result
        )

        set_cccl_iterator_state(self.d_in_keys_cccl, d_in_keys)
        set_cccl_iterator_state(self.d_in_items_cccl, d_in_items)
        set_cccl_iterator_state(self.d_out_keys_cccl, d_out_keys)
        set_cccl_iterator_state(self.d_out_items_cccl, d_out_items)
        set_cccl_iterator_state(self.d_out_num_selected_cccl, d_out_num_selected)

        if op is not UNCHANGED:
            rebind_op_state(self.op_cccl, op)
            self._args_with_unset_state = ()

        stream_handle = validate_and_get_stream(stream)
        if temp_storage is None:
            temp_storage_bytes = 0
            d_temp_storage = 0
        else:
            temp_storage_bytes = temp_storage.nbytes
            # Note: this is slightly slower, but supports all ndarray-like objects as long as they support CAI
            # TODO: switch to use gpumemoryview once it's ready
            d_temp_storage = get_data_pointer(temp_storage)

        temp_storage_bytes = loaded_build_result.compute(
            d_temp_storage,
            temp_storage_bytes,
            self.d_in_keys_cccl,
            self.d_in_items_cccl,
            self.d_out_keys_cccl,
            self.d_out_items_cccl,
            self.d_out_num_selected_cccl,
            self.op_cccl,
            num_items,
            stream_handle,
        )
        return temp_storage_bytes


@cache_with_registered_key_functions(copy_result=_UniqueByKey._copy_for_factory)
def make_unique_by_key(
    *,
    d_in_keys: DeviceArrayLike | IteratorT,
    d_in_items: DeviceArrayLike | IteratorT,
    d_out_keys: DeviceArrayLike | IteratorT,
    d_out_items: DeviceArrayLike | IteratorT,
    d_out_num_selected: DeviceArrayLike,
    op: Operator,
    compute_capability=None,
):
    """Implements a device-wide unique by key operation using ``d_in_keys`` and the comparison operator ``op``. Only the first key and its value from each run is selected and the total number of items selected is also reported.

    Example:
        Below, ``make_unique_by_key`` is used to create a unique by key object that can be reused.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/unique/unique_by_key_object.py
          :language: python
          :start-after: # example-begin


    Args:
        d_in_keys: Device array or iterator containing the input sequence of keys
        d_in_items: Device array or iterator that contains each key's corresponding item
        d_out_keys: Device array or iterator to store the outputted keys
        d_out_items: Device array or iterator to store each outputted key's item
        d_out_num_selected: Device array to store how many items were selected
        op: Callable or OpKind representing the equality operator
        compute_capability: Compute capability, or list of capabilities, to
            build for ahead of time. Accepts a packed int (e.g. ``90``), a
            ``(major, minor)`` pair, a string (e.g. ``"9.0"``), or a list
            thereof. When ``None`` (the default), the current device's
            architecture is used.

    Returns:
        A callable unique-by-key executor with independent operator state.
    """
    op_adapter = make_op_adapter(op)
    return _UniqueByKey(
        d_in_keys,
        d_in_items,
        d_out_keys,
        d_out_items,
        d_out_num_selected,
        op_adapter,
        compute_capability=compute_capability,
    )


def unique_by_key(
    *,
    d_in_keys: DeviceArrayLike | IteratorT,
    d_in_items: DeviceArrayLike | IteratorT,
    d_out_keys: DeviceArrayLike | IteratorT,
    d_out_items: DeviceArrayLike | IteratorT,
    d_out_num_selected: DeviceArrayLike,
    op: Operator,
    num_items: int,
    stream=None,
):
    """
    Performs device-wide unique by key operation using the single-phase API.

    This function automatically handles temporary storage allocation and execution.

    Example:
        Below, ``unique_by_key`` is used to populate the arrays of output keys and items with the first key and its corresponding item from each sequence of equal keys. It also outputs the number of items selected.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/unique/unique_by_key_basic.py
            :language: python
            :start-after: # example-begin


    Args:
        d_in_keys: Device array or iterator containing the input sequence of keys
        d_in_items: Device array or iterator that contains each key's corresponding item
        d_out_keys: Device array or iterator to store the outputted keys
        d_out_items: Device array or iterator to store each outputted key's item
        d_out_num_selected: Device array to store how many items were selected
        op: Callable or OpKind representing the equality operator
        num_items: Number of items to process
        stream: CUDA stream for the operation (optional)
    """
    uniquer = make_unique_by_key(
        d_in_keys=d_in_keys,
        d_in_items=d_in_items,
        d_out_keys=d_out_keys,
        d_out_items=d_out_items,
        d_out_num_selected=d_out_num_selected,
        op=op,
    )
    tmp_storage_bytes = uniquer(
        temp_storage=None,
        d_in_keys=d_in_keys,
        d_in_items=d_in_items,
        d_out_keys=d_out_keys,
        d_out_items=d_out_items,
        d_out_num_selected=d_out_num_selected,
        op=op,
        num_items=num_items,
        stream=stream,
    )
    tmp_storage = TempStorageBuffer(tmp_storage_bytes, stream)
    uniquer(
        temp_storage=tmp_storage,
        d_in_keys=d_in_keys,
        d_in_items=d_in_items,
        d_out_keys=d_out_keys,
        d_out_items=d_out_items,
        d_out_num_selected=d_out_num_selected,
        num_items=num_items,
        stream=stream,
    )
