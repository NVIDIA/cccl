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
from .._proxy import is_proxy
from .._serialization import (
    BOOL,
    BUILD_RESULTS,
    CONDITIONAL,
    ENUM,
    ITER,
    OP,
    VALUE,
    Serializable,
)
from .._utils import get_init_kind
from .._utils.protocols import (
    get_data_pointer,
    validate_and_get_stream,
)
from .._utils.temp_storage_buffer import TempStorageBuffer
from ..op import UNCHANGED, OpAdapter, _Unchanged, make_op_adapter, rebind_op_state
from ..typing import DeviceArrayLike, GpuStruct, IteratorT, Operator


class _Scan(Serializable):
    __slots__ = [
        "_bound_build_result",
        "build_results",
        "d_in_cccl",
        "d_out_cccl",
        "init_value_cccl",
        "_device_init_owner",
        "op_cccl",
        "init_kind",
        "force_inclusive",
        "device_scan_fn",
        "_args_with_unset_state",
        # Perf cache; see _Reduce.__slots__ for rationale. init_value isn't
        # cached this way -- same reason h_init isn't: it's mutable.
        "_last_loaded_build_result",
    ]

    __serialization_schema__ = (
        ("init_kind", ENUM(_bindings.InitKind)),
        ("force_inclusive", BOOL),
        ("d_in_cccl", ITER),
        ("d_out_cccl", ITER),
        ("op_cccl", OP),
        (
            "init_value_cccl",
            CONDITIONAL(
                "init_kind",
                {
                    _bindings.InitKind.NO_INIT: None,
                    _bindings.InitKind.FUTURE_VALUE_INIT: ITER,
                    _bindings.InitKind.VALUE_INIT: VALUE,
                },
            ),
        ),
        ("build_results", BUILD_RESULTS(_bindings.DeviceScanBuildResult)),
    )

    # TODO: constructor shouldn't require concrete `d_in`, `d_out`:
    def __init__(
        self,
        d_in: DeviceArrayLike | IteratorT,
        d_out: DeviceArrayLike | IteratorT,
        op: OpAdapter,
        init_value: np.ndarray | DeviceArrayLike | GpuStruct | None,
        force_inclusive: bool,
        compute_capability=None,
    ):
        self.d_in_cccl = cccl.to_cccl_input_iter(d_in)
        self.d_out_cccl = cccl.to_cccl_output_iter(d_out)

        self.init_kind = get_init_kind(init_value)
        self._device_init_owner: DeviceArrayLike | None = None

        self.init_value_cccl: _bindings.Iterator | _bindings.Value | None

        match self.init_kind:
            case _bindings.InitKind.NO_INIT:
                self.init_value_cccl = None
                value_type = get_value_type(d_in)
                init_value_type_info = self.d_in_cccl.value_type

            case _bindings.InitKind.FUTURE_VALUE_INIT:
                self.init_value_cccl = cccl.to_cccl_input_iter(
                    cast(DeviceArrayLike, init_value)
                )
                value_type = get_value_type(cast(DeviceArrayLike, init_value))
                init_value_type_info = self.init_value_cccl.value_type

            case _bindings.InitKind.VALUE_INIT:
                init_value_typed = cast("np.ndarray | GpuStruct", init_value)
                self.init_value_cccl = cccl.to_cccl_value(init_value_typed)
                value_type = get_value_type(init_value_typed)
                init_value_type_info = self.init_value_cccl.type

        self.force_inclusive = force_inclusive

        # Compile the op with value types
        self.op_cccl = op.compile((value_type, value_type), value_type)

        # The compute method is bound lazily on the first __call__.
        self._last_loaded_build_result = None
        self._args_with_unset_state: tuple[str, ...] = ()
        self.build_results, self._bound_build_result = cache_build_results(
            _bindings.DeviceScanBuildResult,
            d_in,
            d_out,
            op,
            init_value,
            force_inclusive,
            self.init_kind,
            compute_capability=compute_capability,
            builder=lambda: cccl.build_for_ccs(
                _bindings.DeviceScanBuildResult,
                self.d_in_cccl,
                self.d_out_cccl,
                self.op_cccl,
                init_value_type_info,
                force_inclusive,
                self.init_kind,
                compute_capability=compute_capability,
            ),
        )

    def _after_deserialize(self) -> None:
        # deserialize() bypasses __init__ (see Serializable.deserialize),
        # where this cache is otherwise initialized.
        self._last_loaded_build_result = None
        # Reconstruction drops runtime bytes and device addresses.
        self._device_init_owner = None
        self._args_with_unset_state = ("op",) if self.op_cccl.state else ()
        if self.init_kind is not _bindings.InitKind.NO_INIT:
            self._args_with_unset_state += ("init_value",)

    def _copy_for_factory(
        self,
        *,
        op: Operator,
        init_value: np.ndarray | DeviceArrayLike | GpuStruct | None = None,
        **kwargs,
    ) -> _Scan:
        executor = self._copy_descriptors(bound_build_result=self._bound_build_result)
        rebind_op_state(executor.op_cccl, op)
        if is_proxy(init_value):
            executor._args_with_unset_state = ("init_value",)
            return executor
        if init_value is not None:
            # The cached template was built with a proxy for a device initializer.
            # Bind the original factory argument before the executor can launch.
            if self.init_kind is _bindings.InitKind.FUTURE_VALUE_INIT:
                executor.init_value_cccl = cccl.to_cccl_input_iter(init_value)
                executor._device_init_owner = cast(DeviceArrayLike, init_value)
            else:
                executor.init_value_cccl = cccl.to_cccl_value(
                    cast("np.ndarray | GpuStruct", init_value)
                )
        executor._args_with_unset_state = ()
        return executor

    def _bind_device_scan_fn(self, loaded_build_result) -> None:
        # Derived from force_inclusive + init_kind, from the loaded build result (not
        # serialized as a function); bound at __call__ once resolve_build_result picks
        # + loads the current device's build result.
        #
        # Perf: skip re-deriving when loaded_build_result's identity is
        # unchanged (see _Reduce._bind_device_reduce_fn).
        if loaded_build_result is self._last_loaded_build_result:
            return
        match (self.force_inclusive, self.init_kind):
            case (True, _bindings.InitKind.FUTURE_VALUE_INIT):
                self.device_scan_fn = loaded_build_result.compute_inclusive_future_value
            case (True, _bindings.InitKind.VALUE_INIT):
                self.device_scan_fn = loaded_build_result.compute_inclusive
            case (True, _bindings.InitKind.NO_INIT):
                self.device_scan_fn = loaded_build_result.compute_inclusive_no_init
            case (False, _bindings.InitKind.FUTURE_VALUE_INIT):
                self.device_scan_fn = loaded_build_result.compute_exclusive_future_value
            case (False, _bindings.InitKind.VALUE_INIT):
                self.device_scan_fn = loaded_build_result.compute_exclusive
            case (False, _bindings.InitKind.NO_INIT):
                raise ValueError("Exclusive scan with No init value is not supported")
        self._last_loaded_build_result = loaded_build_result

    def __call__(
        self,
        *,
        temp_storage,
        d_in,
        d_out,
        op: Callable | OpAdapter | _Unchanged = UNCHANGED,
        init_value: np.ndarray | DeviceArrayLike | GpuStruct | None | _Unchanged = (
            UNCHANGED
        ),
        num_items: int,
        stream=None,
    ):
        """Omit ``op`` or ``init_value`` to reuse the value passed at construction
        or the last value supplied in a call.

        A cloned or deserialized executor requires an explicit ``init_value``
        if it uses an initializer, and an explicit ``op`` if the operator
        has runtime state. After setting that state, later calls may omit them.
        """
        args_with_unset_state = self._args_with_unset_state
        if args_with_unset_state:
            if init_value is UNCHANGED and "init_value" in args_with_unset_state:
                raise ValueError(
                    "Pass init_value explicitly to set the scan initializer"
                )
            if op is UNCHANGED and "op" in args_with_unset_state:
                raise ValueError("Pass op explicitly to set the scan operator state")

        # Select (and lazily load) the current device's build result, then bind the
        # derived compute fn from it.
        loaded_build_result = cccl.resolve_build_result(
            self.build_results, self._bound_build_result
        )
        self._bind_device_scan_fn(loaded_build_result)

        stream_handle = validate_and_get_stream(stream)

        set_cccl_iterator_state(self.d_in_cccl, d_in)
        set_cccl_iterator_state(self.d_out_cccl, d_out)

        # Publish the new operator state only after the initializer update succeeds.
        op_state = make_op_adapter(op).get_state() if op is not UNCHANGED else None

        if init_value is not UNCHANGED:
            match self.init_kind:
                case _bindings.InitKind.FUTURE_VALUE_INIT:
                    # We know that the init_value_cccl is an Iterator, so this cast
                    # tells MyPy what the actual type is. cast() is a no-op at runtime,
                    # which makes it better than isinstance() since this is a hot path
                    # and we have to minimize the work we do prior to calling the
                    # kernel.
                    self.init_value_cccl = cast(
                        _bindings.Iterator, self.init_value_cccl
                    )
                    device_init = cast(DeviceArrayLike, init_value)
                    set_cccl_iterator_state(self.init_value_cccl, device_init)
                    self._device_init_owner = device_init

                case _bindings.InitKind.VALUE_INIT:
                    self.init_value_cccl = cast(_bindings.Value, self.init_value_cccl)
                    set_cccl_value_state(
                        self.init_value_cccl,
                        cast("np.ndarray | GpuStruct", init_value),
                    )

        if op_state is not None:
            self.op_cccl.state = op_state
        if args_with_unset_state:
            self._args_with_unset_state = ()

        if temp_storage is None:
            temp_storage_bytes = 0
            d_temp_storage = 0
        else:
            temp_storage_bytes = temp_storage.nbytes
            d_temp_storage = get_data_pointer(temp_storage)

        temp_storage_bytes = self.device_scan_fn(
            d_temp_storage,
            temp_storage_bytes,
            self.d_in_cccl,
            self.d_out_cccl,
            num_items,
            self.op_cccl,
            self.init_value_cccl,
            stream_handle,
        )
        return temp_storage_bytes


# TODO Figure out `sum` without operator and initial value
# TODO Accept stream
@cache_with_registered_key_functions(copy_result=_Scan._copy_for_factory)
def make_exclusive_scan(
    *,
    d_in: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    op: Operator,
    init_value: np.ndarray | DeviceArrayLike | GpuStruct,
    compute_capability=None,
):
    """Computes a device-wide scan using the specified binary ``op`` and initial value ``init``.

    Example:
        Below, ``make_exclusive_scan`` is used to create an exclusive scan object that can be reused.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/scan/exclusive_scan_object.py
          :language: python
          :start-after: # example-begin


    Args:
        d_in: Device array or iterator containing the input sequence of data items
        d_out: Device array that will store the result of the scan
        op: Binary scan operator.
            The signature is ``(T, T) -> T``, where ``T`` is the data type of
            the initial value ``init_value``.
        init_value: Numpy array, device array, or GPU struct storing initial value of the scan
            The executor holds a reference to the currently bound device array.
            When replacing it or releasing the executor, keep the array alive
            until all GPU work that uses it has completed.
        compute_capability: Compute capability, or list of capabilities, to
            build for ahead of time. Accepts a packed int (e.g. ``90``), a
            ``(major, minor)`` pair, a string (e.g. ``"9.0"``), or a list
            thereof. When ``None`` (the default), the current device's
            architecture is used.

    Returns:
        A callable scan executor with bindings independent of other factory results.
    """
    op_adapter = make_op_adapter(op)
    return _Scan(
        d_in,
        d_out,
        op_adapter,
        init_value,
        False,
        compute_capability=compute_capability,
    )


def exclusive_scan(
    *,
    d_in: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    op: Operator,
    init_value: np.ndarray | DeviceArrayLike | GpuStruct,
    num_items: int,
    stream=None,
):
    """
    Performs device-wide exclusive scan.

    This function automatically handles temporary storage allocation and execution.

    Example:
        Below, ``exclusive_scan`` is used to compute an exclusive scan with max operation.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/scan/exclusive_scan_max.py
            :language: python
            :start-after: # example-begin


    Args:
        d_in: Device array or iterator containing the input sequence of data items
        d_out: Device array or iterator to store the result of the scan
        op: Binary scan operator.
            The signature is ``(T, T) -> T``, where ``T`` is the data type of
            the initial value ``init_value``.
        init_value: Initial value for the scan
        num_items: Number of items to scan
        stream: CUDA stream for the operation (optional)
    """
    scanner = make_exclusive_scan(d_in=d_in, d_out=d_out, op=op, init_value=init_value)
    tmp_storage_bytes = scanner(
        temp_storage=None,
        d_in=d_in,
        d_out=d_out,
        num_items=num_items,
        stream=stream,
    )
    tmp_storage = TempStorageBuffer(tmp_storage_bytes, stream)
    scanner(
        temp_storage=tmp_storage,
        d_in=d_in,
        d_out=d_out,
        num_items=num_items,
        stream=stream,
    )


# TODO Figure out `sum` without operator and initial value
# TODO Accept stream
@cache_with_registered_key_functions(copy_result=_Scan._copy_for_factory)
def make_inclusive_scan(
    *,
    d_in: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    op: Operator,
    init_value: np.ndarray | DeviceArrayLike | GpuStruct | None = None,
    compute_capability=None,
):
    """Computes a device-wide scan using the specified binary ``op`` and initial value ``init``.

    Example:
        Below, ``make_inclusive_scan`` is used to create an inclusive scan object that can be reused.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/scan/inclusive_scan_object.py
          :language: python
          :start-after: # example-begin


    Args:
        d_in: Device array or iterator containing the input sequence of data items
        d_out: Device array that will store the result of the scan
        op: Binary scan operator.
            The signature is ``(T, T) -> T``, where ``T`` is the data type of
            the initial value ``init_value``.
        init_value: Numpy array, device array, or GPU struct storing initial value of the scan, or None for no initial value
            The executor holds a reference to the currently bound device array.
            When replacing it or releasing the executor, keep the array alive
            until all GPU work that uses it has completed.
        compute_capability: Compute capability, or list of capabilities, to
            build for ahead of time. Accepts a packed int (e.g. ``90``), a
            ``(major, minor)`` pair, a string (e.g. ``"9.0"``), or a list
            thereof. When ``None`` (the default), the current device's
            architecture is used.

    Returns:
        A callable scan executor with bindings independent of other factory results.
    """
    op_adapter = make_op_adapter(op)
    return _Scan(
        d_in,
        d_out,
        op_adapter,
        init_value,
        True,
        compute_capability=compute_capability,
    )


def inclusive_scan(
    *,
    d_in: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    op: Operator,
    init_value: np.ndarray | DeviceArrayLike | GpuStruct | None = None,
    num_items: int,
    stream=None,
):
    """
    Performs device-wide inclusive scan.

    This function automatically handles temporary storage allocation and execution.

    Example:
        Below, ``inclusive_scan`` is used to compute an inclusive scan (prefix sum).

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/scan/inclusive_scan_custom.py
            :language: python
            :start-after: # example-begin


    Args:
        d_in: Device array or iterator containing the input sequence of data items
        d_out: Device array or iterator to store the result of the scan
        op: Binary scan operator.
            The signature is ``(T, T) -> T``, where ``T`` is the data type of
            the initial value ``init_value``.
        init_value: Initial value for the scan
        num_items: Number of items to scan
        stream: CUDA stream for the operation (optional)
    """
    scanner = make_inclusive_scan(d_in=d_in, d_out=d_out, op=op, init_value=init_value)
    tmp_storage_bytes = scanner(
        temp_storage=None,
        d_in=d_in,
        d_out=d_out,
        num_items=num_items,
        stream=stream,
    )
    tmp_storage = TempStorageBuffer(tmp_storage_bytes, stream)
    scanner(
        temp_storage=tmp_storage,
        d_in=d_in,
        d_out=d_out,
        num_items=num_items,
        stream=stream,
    )
