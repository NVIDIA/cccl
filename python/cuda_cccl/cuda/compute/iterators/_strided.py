# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""StridedIterator implementation."""

from __future__ import annotations

import struct
from textwrap import dedent

import numpy as np

from .._bindings import Op, OpKind
from .._cpp_compile import compile_cpp_op_code
from .._utils.protocols import get_dtype, is_contiguous, is_device_array
from ._base import IteratorBase, compose_state_blobs
from ._common import CUDA_PREAMBLE, ensure_iterator


class StridedIterator(IteratorBase):
    """
    Iterator that advances an underlying iterator by a fixed stride.

    At logical position ``i``, dereferences the underlying iterator at position
    ``i * stride``. Supports both input (reading) and output (writing) when the
    underlying iterator supports them, as well as positive, negative, and zero
    strides.

    Example:
        The code snippet below demonstrates the usage of a ``StridedIterator``
        to reduce every second element of an array without copying:

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/iterator/strided_iterator_basic.py
            :language: python
            :start-after: # example-begin

    Args:
        underlying: The underlying iterator or device array to stride over.
        stride: Step size in elements applied to the underlying iterator for
            each unit advance. May be positive, negative, or zero.
    """

    __slots__ = [
        "_underlying",
        "_stride",
        "_underlying_offset",
        "_stride_offset",
    ]

    def __init__(self, underlying, stride: int):
        if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)):
            raise TypeError(f"stride must be an integer, got {type(stride).__name__}")

        effective_stride = int(stride)
        if is_device_array(underlying) and not is_contiguous(underlying):
            cai = underlying.__cuda_array_interface__
            shape = cai["shape"]
            strides = cai.get("strides")
            if len(shape) != 1 or strides is None:
                raise ValueError(
                    "Non-contiguous multi-dimensional arrays are not supported "
                    "by 1D StridedIterator"
                )
            itemsize = get_dtype(underlying).itemsize
            byte_stride = strides[0]
            if byte_stride % itemsize != 0:
                raise ValueError(
                    f"Non-contiguous array byte stride ({byte_stride}) must be "
                    f"a multiple of element size ({itemsize})"
                )
            effective_stride *= byte_stride // itemsize

        self._underlying = ensure_iterator(underlying)
        self._stride = effective_stride

        stride_bytes = struct.pack("<q", self._stride)
        combined_state, combined_alignment, offsets = compose_state_blobs(
            [
                (
                    bytes(memoryview(self._underlying.state)),
                    self._underlying.state_alignment,
                ),
                (stride_bytes, 8),
            ]
        )
        self._underlying_offset = offsets[0]
        self._stride_offset = offsets[1]

        super().__init__(
            state_bytes=combined_state,
            state_alignment=combined_alignment,
            value_type=self._underlying.value_type,
        )

    def _make_advance_op(self) -> Op:
        """Provide Op for advance that scales offset by stride."""
        child_op = self._underlying.get_advance_op()
        symbol = self._make_advance_symbol()

        source = dedent(f"""
            {CUDA_PREAMBLE}

            extern "C" __device__ void {child_op.name}(void* state, void* offset);

            extern "C" __device__ void {symbol}(void* state, void* offset) {{
                char* underlying_state = static_cast<char*>(state) + {self._underlying_offset};
                int64_t stride = *reinterpret_cast<const int64_t*>(
                    static_cast<const char*>(state) + {self._stride_offset}
                );
                int64_t scaled_offset = *static_cast<const int64_t*>(offset) * stride;
                {child_op.name}(underlying_state, &scaled_offset);
            }}
        """).strip()

        code = compile_cpp_op_code(source)

        return Op(
            operator_type=OpKind.STATELESS,
            name=symbol,
            ltoir=code,
            extra_ltoirs=[child_op.code, *child_op.extra_code],
        )

    def _make_input_deref_op(self) -> Op | None:
        """Provide Op for input dereference that delegates to underlying."""
        child_op = self._underlying.get_input_deref_op()
        if child_op is None:
            return None

        symbol = self._make_input_deref_symbol()

        source = dedent(f"""
            {CUDA_PREAMBLE}

            extern "C" __device__ void {child_op.name}(void* state, void* result);

            extern "C" __device__ void {symbol}(void* state, void* result) {{
                char* underlying_state = static_cast<char*>(state) + {self._underlying_offset};
                {child_op.name}(underlying_state, result);
            }}
        """).strip()

        code = compile_cpp_op_code(source)

        return Op(
            operator_type=OpKind.STATELESS,
            name=symbol,
            ltoir=code,
            extra_ltoirs=[child_op.code, *child_op.extra_code],
        )

    def _make_output_deref_op(self) -> Op | None:
        """Provide Op for output dereference that delegates to underlying."""
        child_op = self._underlying.get_output_deref_op()
        if child_op is None:
            return None

        symbol = self._make_output_deref_symbol()

        source = dedent(f"""
            {CUDA_PREAMBLE}

            extern "C" __device__ void {child_op.name}(void* state, void* value);

            extern "C" __device__ void {symbol}(void* state, void* value) {{
                char* underlying_state = static_cast<char*>(state) + {self._underlying_offset};
                {child_op.name}(underlying_state, value);
            }}
        """).strip()

        code = compile_cpp_op_code(source)

        return Op(
            operator_type=OpKind.STATELESS,
            name=symbol,
            ltoir=code,
            extra_ltoirs=[child_op.code, *child_op.extra_code],
        )

    @property
    def children(self):
        return (self._underlying,)

    @property
    def kind(self):
        """Return a hashable kind for caching purposes."""
        return ("StridedIterator", self._underlying.kind)

    def __add__(self, offset: int) -> "StridedIterator":
        return StridedIterator(self._underlying + offset * self._stride, self._stride)
