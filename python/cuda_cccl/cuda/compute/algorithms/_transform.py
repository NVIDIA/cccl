# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from typing import Callable

from .. import _bindings
from .. import _cccl_interop as cccl
from .._caching import cache_build_results, cache_with_registered_key_functions
from .._cccl_interop import set_cccl_iterator_state
from .._serialization import BUILD_RESULTS, ITER, OP, Serializable
from .._utils import protocols
from ..op import UNCHANGED, OpAdapter, _Unchanged, make_op_adapter, rebind_op_state
from ..typing import DeviceArrayLike, IteratorT, Operator


class _UnaryTransform(Serializable):
    __slots__ = [
        "_bound_build_result",
        "d_in_cccl",
        "d_out_cccl",
        "op_cccl",
        "build_results",
        "_args_with_unset_state",
    ]

    __serialization_schema__ = (
        ("d_in_cccl", ITER),
        ("d_out_cccl", ITER),
        ("op_cccl", OP),
        ("build_results", BUILD_RESULTS(_bindings.DeviceUnaryTransform)),
    )

    def __init__(
        self,
        d_in: DeviceArrayLike | IteratorT,
        d_out: DeviceArrayLike | IteratorT,
        op: OpAdapter,
        compute_capability=None,
    ):
        self.d_in_cccl = cccl.to_cccl_input_iter(d_in)
        self.d_out_cccl = cccl.to_cccl_output_iter(d_out)

        # Compile the op with input/output types
        in_type = cccl.get_value_type(d_in)
        out_type = cccl.get_value_type(d_out)
        self.op_cccl = op.compile((in_type,), out_type)
        self._args_with_unset_state: tuple[str, ...] = ()

        self.build_results, self._bound_build_result = cache_build_results(
            _bindings.DeviceUnaryTransform,
            d_in,
            d_out,
            op,
            compute_capability=compute_capability,
            builder=lambda: cccl.build_for_ccs(
                _bindings.DeviceUnaryTransform,
                self.d_in_cccl,
                self.d_out_cccl,
                self.op_cccl,
                compute_capability=compute_capability,
            ),
        )

    def _after_deserialize(self) -> None:
        self._args_with_unset_state = ("op",) if self.op_cccl.state else ()

    def __call__(
        self,
        *,
        d_in,
        d_out,
        op: Callable | OpAdapter | _Unchanged = UNCHANGED,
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
            raise ValueError("Pass op explicitly to set the transform operator state")

        # Select (and lazily load) the build result for the current device.
        loaded_build_result = cccl.resolve_build_result(
            self.build_results, self._bound_build_result
        )

        set_cccl_iterator_state(self.d_in_cccl, d_in)
        set_cccl_iterator_state(self.d_out_cccl, d_out)
        if op is not UNCHANGED:
            rebind_op_state(self.op_cccl, op)
            self._args_with_unset_state = ()

        stream_handle = protocols.validate_and_get_stream(stream)
        loaded_build_result.compute(
            self.d_in_cccl,
            self.d_out_cccl,
            num_items,
            self.op_cccl,
            stream_handle,
        )
        return None


class _BinaryTransform(Serializable):
    __slots__ = [
        "_bound_build_result",
        "d_in1_cccl",
        "d_in2_cccl",
        "d_out_cccl",
        "op_cccl",
        "build_results",
        "_args_with_unset_state",
    ]

    __serialization_schema__ = (
        ("d_in1_cccl", ITER),
        ("d_in2_cccl", ITER),
        ("d_out_cccl", ITER),
        ("op_cccl", OP),
        ("build_results", BUILD_RESULTS(_bindings.DeviceBinaryTransform)),
    )

    def __init__(
        self,
        d_in1: DeviceArrayLike | IteratorT,
        d_in2: DeviceArrayLike | IteratorT,
        d_out: DeviceArrayLike | IteratorT,
        op: OpAdapter,
        compute_capability=None,
    ):
        self.d_in1_cccl = cccl.to_cccl_input_iter(d_in1)
        self.d_in2_cccl = cccl.to_cccl_input_iter(d_in2)
        self.d_out_cccl = cccl.to_cccl_output_iter(d_out)

        # Compile the op with input/output types
        in1_type = cccl.get_value_type(d_in1)
        in2_type = cccl.get_value_type(d_in2)
        out_type = cccl.get_value_type(d_out)
        self.op_cccl = op.compile((in1_type, in2_type), out_type)
        self._args_with_unset_state: tuple[str, ...] = ()

        self.build_results, self._bound_build_result = cache_build_results(
            _bindings.DeviceBinaryTransform,
            d_in1,
            d_in2,
            d_out,
            op,
            compute_capability=compute_capability,
            builder=lambda: cccl.build_for_ccs(
                _bindings.DeviceBinaryTransform,
                self.d_in1_cccl,
                self.d_in2_cccl,
                self.d_out_cccl,
                self.op_cccl,
                compute_capability=compute_capability,
            ),
        )

    def _after_deserialize(self) -> None:
        self._args_with_unset_state = ("op",) if self.op_cccl.state else ()

    def __call__(
        self,
        *,
        d_in1,
        d_in2,
        d_out,
        op: Callable | OpAdapter | _Unchanged = UNCHANGED,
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
            raise ValueError("Pass op explicitly to set the transform operator state")

        # Select (and lazily load) the build result for the current device.
        loaded_build_result = cccl.resolve_build_result(
            self.build_results, self._bound_build_result
        )

        set_cccl_iterator_state(self.d_in1_cccl, d_in1)
        set_cccl_iterator_state(self.d_in2_cccl, d_in2)
        set_cccl_iterator_state(self.d_out_cccl, d_out)

        if op is not UNCHANGED:
            rebind_op_state(self.op_cccl, op)
            self._args_with_unset_state = ()

        stream_handle = protocols.validate_and_get_stream(stream)
        loaded_build_result.compute(
            self.d_in1_cccl,
            self.d_in2_cccl,
            self.d_out_cccl,
            num_items,
            self.op_cccl,
            stream_handle,
        )
        return None


def _copy_transform_for_factory(
    transform: _UnaryTransform | _BinaryTransform, *, op: Operator, **kwargs
) -> _UnaryTransform | _BinaryTransform:
    executor = transform._copy_descriptors(
        bound_build_result=transform._bound_build_result
    )
    rebind_op_state(executor.op_cccl, op)
    executor._args_with_unset_state = ()
    return executor


@cache_with_registered_key_functions(copy_result=_copy_transform_for_factory)
def make_unary_transform(
    *,
    d_in: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    op: Operator,
    compute_capability=None,
):
    """
    Create a unary transform object that can be called to apply a transformation
    to each element of the input according to the unary operation ``op``.

    This is the object-oriented API that allows explicit control over temporary
    storage allocation. For simpler usage, consider using :func:`unary_transform`.

    Example:
        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/transform/unary_transform_object.py
           :language: python
           :start-after: # example-begin


    Args:
        d_in: Device array or iterator containing the input sequence of data items.
        d_out: Device array or iterator to store the result of the transformation.
        op: Unary operation to apply to each element.
            The signature is ``(T) -> U``, where ``T`` is
            the input data type and ``U`` is the output data type.
        compute_capability: Compute capability, or list of capabilities, to
            build for ahead of time. Accepts a packed int (e.g. ``90``), a
            ``(major, minor)`` pair, a string (e.g. ``"9.0"``), or a list
            thereof. When ``None`` (the default), the current device's
            architecture is used.

    Returns:
        A callable transform executor with independent operator state.
    """
    op_adapter = make_op_adapter(op)
    return _UnaryTransform(
        d_in, d_out, op_adapter, compute_capability=compute_capability
    )


@cache_with_registered_key_functions(copy_result=_copy_transform_for_factory)
def make_binary_transform(
    *,
    d_in1: DeviceArrayLike | IteratorT,
    d_in2: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    op: Operator,
    compute_capability=None,
):
    """
    Create a binary transform object that can be called to apply a transformation
    to the given pair of input sequences according to the binary operation ``op``.

    This is the object-oriented API that allows explicit control over temporary
    storage allocation. For simpler usage, consider using :func:`binary_transform`.

    Example:
        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/transform/binary_transform_object.py
           :language: python
           :start-after: # example-begin


    Args:
        d_in1: Device array or iterator containing the first input sequence of data items.
        d_in2: Device array or iterator containing the second input sequence of data items.
        d_out: Device array or iterator to store the result of the transformation.
        op: Binary operation.
            The signature is ``(T1, T2) -> U``, where ``T1`` and ``T2`` are the input data types and
            ``U`` is the output data type.
        compute_capability: Compute capability, or list of capabilities, to
            build for ahead of time. Accepts a packed int (e.g. ``90``), a
            ``(major, minor)`` pair, a string (e.g. ``"9.0"``), or a list
            thereof. When ``None`` (the default), the current device's
            architecture is used.

    Returns:
        A callable transform executor with independent operator state.
    """
    op_adapter = make_op_adapter(op)
    return _BinaryTransform(
        d_in1, d_in2, d_out, op_adapter, compute_capability=compute_capability
    )


def unary_transform(
    *,
    d_in: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    op: Operator,
    num_items: int,
    stream=None,
):
    """
    Performs device-wide unary transform.

    This function automatically handles temporary storage allocation and execution.

    The ``op`` function can reference device arrays as globals or closures - they will
    be automatically captured as state arrays, enabling stateful operations like counting.

    Example:
        Below, ``unary_transform`` is used to apply a transformation to each element of the input.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/transform/unary_transform_basic.py
           :language: python
           :start-after: # example-begin

        When working with custom struct types, you need to provide type annotations
        to help with type inference. See the binary transform struct example for reference:

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/struct/struct_transform.py
           :language: python
           :start-after: # example-begin


    Args:
        d_in: Device array or iterator containing the input sequence of data items.
        d_out: Device array or iterator to store the result of the transformation.
        op: Unary operation to apply to each element.
            The signature is ``(T) -> U``, where ``T`` is
            the input data type and ``U`` is the output data type.
            Can reference device arrays as globals/closures - they will be automatically captured.
        num_items: Number of items to transform.
        stream: CUDA stream to use for the operation.
    """
    op_adapter = make_op_adapter(op)
    transformer = make_unary_transform(d_in=d_in, d_out=d_out, op=op_adapter)
    transformer(
        d_in=d_in, d_out=d_out, op=op_adapter, num_items=num_items, stream=stream
    )


def binary_transform(
    *,
    d_in1: DeviceArrayLike | IteratorT,
    d_in2: DeviceArrayLike | IteratorT,
    d_out: DeviceArrayLike | IteratorT,
    op: Operator,
    num_items: int,
    stream=None,
):
    """
    Performs device-wide binary transform.

    This function automatically handles temporary storage allocation and execution.

    Example:
        Below, ``binary_transform`` is used to apply a transformation to pairs of elements from two input sequences.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/transform/binary_transform_basic.py
           :language: python
           :start-after: # example-begin

        When working with custom struct types, you need to provide type annotations
        to help with type inference. See the following example:

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/struct/struct_transform.py
           :language: python
           :start-after: # example-begin


    Args:
        d_in1: Device array or iterator containing the first input sequence of data items.
        d_in2: Device array or iterator containing the second input sequence of data items.
        d_out: Device array or iterator to store the result of the transformation.
        op: Binary operation.
            The signature is ``(T1, T2) -> U``, where ``T1`` and ``T2`` are the input data types and
            ``U`` is the output data type.
            Can reference device arrays as globals/closures - they will be automatically captured.
        num_items: Number of items to transform.
        stream: CUDA stream to use for the operation.
    """
    op_adapter = make_op_adapter(op)
    transformer = make_binary_transform(
        d_in1=d_in1, d_in2=d_in2, d_out=d_out, op=op_adapter
    )
    transformer(
        d_in1=d_in1,
        d_in2=d_in2,
        d_out=d_out,
        op=op_adapter,
        num_items=num_items,
        stream=stream,
    )
