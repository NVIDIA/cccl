# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""LLDB pretty printer for cuda::std::complex and cuda::complex."""

from __future__ import annotations

import re
import struct

import cccl_common

import lldb

_COMPLEX_PATTERN = re.compile(r"^cuda::(?:std::)?complex<.+>$")
_CHILD_NAMES = ("real", "imag")
_PACKED_BITS_FIELD = "__x"
InternalDict = dict[str, object]


def _raw_child(value: lldb.SBValue, name: str) -> lldb.SBValue:
    child = value.GetChildMemberWithName(name)
    if child.IsValid():
        return child.GetNonSyntheticValue()
    return child


def decode_packed_halves(
    x_bits: int, y_bits: int, type_name: str
) -> tuple[float, float]:
    """Decode the 16-bit patterns of both parts of a complex into a pair of floats.

    The parts of such a complex are CUDA 16-bit floating-point types whose
    only member is the raw bit pattern, so the debugger would otherwise show an
    integer. Every __half and __nv_bfloat16 value is exactly representable as a
    32-bit float: a __half is IEEE binary16, and a __nv_bfloat16 is the upper
    half of a binary32 whose lower half the pad bytes below supply.
    """
    if "bfloat16" in type_name:
        return struct.unpack("<2f", struct.pack("<2xH2xH", x_bits, y_bits))
    return struct.unpack("<2e", struct.pack("<2H", x_bits, y_bits))


def _as_floats(real: lldb.SBValue, imag: lldb.SBValue) -> list[lldb.SBValue]:
    """Return 16-bit parts as float children, and other parts unchanged."""
    raw_real = _raw_child(real, _PACKED_BITS_FIELD)
    raw_imag = _raw_child(imag, _PACKED_BITS_FIELD)
    if not raw_real.IsValid() or not raw_imag.IsValid():
        return [part.Clone(name) for name, part in zip(_CHILD_NAMES, (real, imag))]
    decoded = decode_packed_halves(
        raw_real.GetValueAsUnsigned(),
        raw_imag.GetValueAsUnsigned(),
        cccl_common.canonical_type_name(real.GetType()),
    )
    target = real.GetTarget()
    float_type = target.GetBasicType(lldb.eBasicTypeFloat)
    parts = []
    for name, part, value in zip(_CHILD_NAMES, (real, imag), decoded):
        float_bits = struct.unpack("<I", struct.pack("<f", value))[0]
        data = lldb.SBData.CreateDataFromUInt32Array(
            target.GetByteOrder(), target.GetAddressByteSize(), [float_bits]
        )
        parts.append(part.CreateValueFromData(name, data, float_type))
    return parts


def is_cuda_complex(value_type: lldb.SBType, _internal_dict: InternalDict) -> bool:
    type_name = cccl_common.canonical_type_name(value_type)
    return _COMPLEX_PATTERN.fullmatch(type_name) is not None


class ComplexSyntheticProvider:
    """Expose complex real and imaginary parts as LLDB synthetic children."""

    def __init__(self, value: lldb.SBValue, _internal_dict: InternalDict) -> None:
        value = cccl_common.strip_reference_value(value)
        self.value = value.GetNonSyntheticValue()
        self.update()

    def update(self) -> bool:
        self.type_name = (
            self.value.GetType()
            .GetCanonicalType()
            .GetUnqualifiedType()
            .GetDisplayTypeName()
            or ""
        )
        self.parts: list[lldb.SBValue] = []
        # cuda::std::complex keeps its parts in a struct, cuda::complex holds
        # them directly.
        holder = _raw_child(self.value, "__parts_")
        if not holder.IsValid():
            holder = self.value
        real = _raw_child(holder, "__re_")
        imag = _raw_child(holder, "__im_")
        if not real.IsValid() or not imag.IsValid():
            # A binary built with an older release keeps the parts of a
            # cuda::std::complex of __half or __nv_bfloat16 in a __half2 or
            # __nv_bfloat162.
            packed = _raw_child(self.value, "__repr_")
            real = _raw_child(packed, "x")
            imag = _raw_child(packed, "y")
        if not real.IsValid() or not imag.IsValid():
            return False
        self.parts = _as_floats(real, imag)
        return True

    def num_children(self) -> int:
        return len(self.parts)

    def has_children(self) -> bool:
        return bool(self.parts)

    def get_type_name(self) -> str:
        return self.type_name

    def get_child_index(self, name: str) -> int:
        if name in _CHILD_NAMES:
            return _CHILD_NAMES.index(name)
        return -1

    def get_child_at_index(self, index: int) -> lldb.SBValue | None:
        if 0 <= index < len(self.parts):
            return self.parts[index]
        return None


def register(debugger: lldb.SBDebugger, category: str, module: str) -> None:
    """Register the cuda complex formatter in an LLDB category."""
    debugger.HandleCommand(
        f"type synthetic add --category {category} --python-class {module}.ComplexSyntheticProvider "
        f"--recognizer-function {module}.is_cuda_complex"
    )
