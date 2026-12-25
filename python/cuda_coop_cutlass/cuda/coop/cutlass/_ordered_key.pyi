# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Preserve scalar versus payload form and exact bit widths for ordered keys.

NumPy models ``_16Bit`` as a subtype of ``_32Bit`` and ``_32Bit`` as a subtype
of ``_64Bit``, so narrower NumPy widths precede wider ones and suppress mypy's
return-type overlap check where ``Uint16``, ``Uint32``, and ``Uint64`` are
distinct CUTLASS classes. Sixteen-bit ordered keys require an explicit
``Float16`` or ``BFloat16`` selector when decoding because both share
``Uint16``. Invariant ``_ExactScalar[float]`` matching keeps Python ``int`` and
``numpy.float64`` out of the Python ``float`` overload.
"""

from typing import Any, TypeAlias, overload

import numpy as np

from cutlass import (
    BFloat16,
    Float16,
    Float32,
    Float64,
    Uint16,
    Uint32,
    Uint64,
)

from ._thread_data import ThreadData
from ._typing import _ExactScalar, _RegisterPayload

_Float16Selector: TypeAlias = (
    type[Float16] | type[np.float16] | np.dtype[np.float16]
)
_BFloat16Selector: TypeAlias = type[BFloat16]
_Float32Selector: TypeAlias = (
    type[Float32] | type[np.float32] | np.dtype[np.float32]
)
_Float64Selector: TypeAlias = (
    type[Float64] | type[np.float64] | np.dtype[np.float64]
)

@overload
def to_ordered_key(
    keys: _RegisterPayload,
    /,
    *,
    signed_zero: bool = True,
) -> ThreadData[Any]: ...
@overload
def to_ordered_key(  # type: ignore[overload-overlap]
    keys: ThreadData[Float16] | ThreadData[BFloat16] | ThreadData[np.float16],
    /,
    *,
    signed_zero: bool = True,
) -> ThreadData[Uint16]: ...
@overload
def to_ordered_key(  # type: ignore[overload-overlap]
    keys: ThreadData[Float32] | ThreadData[np.float32] | ThreadData[float],
    /,
    *,
    signed_zero: bool = True,
) -> ThreadData[Uint32]: ...
@overload
def to_ordered_key(
    keys: ThreadData[Float64] | ThreadData[np.float64],
    /,
    *,
    signed_zero: bool = True,
) -> ThreadData[Uint64]: ...
@overload
def to_ordered_key(  # type: ignore[overload-overlap]
    keys: Float16 | BFloat16 | np.float16,
    /,
    *,
    signed_zero: bool = True,
) -> Uint16: ...
@overload
def to_ordered_key(  # type: ignore[overload-overlap]
    keys: Float32 | np.float32 | _ExactScalar[float],
    /,
    *,
    signed_zero: bool = True,
) -> Uint32: ...
@overload
def to_ordered_key(
    keys: Float64 | np.float64,
    /,
    *,
    signed_zero: bool = True,
) -> Uint64: ...
@overload
def from_ordered_key(  # type: ignore[overload-overlap]
    keys: _RegisterPayload,
    /,
    dtype: _Float16Selector,
) -> ThreadData[Float16]: ...
@overload
def from_ordered_key(
    keys: _RegisterPayload,
    /,
    dtype: _BFloat16Selector,
) -> ThreadData[BFloat16]: ...
@overload
def from_ordered_key(  # type: ignore[overload-overlap]
    keys: _RegisterPayload,
    /,
    dtype: _Float32Selector,
) -> ThreadData[Float32]: ...
@overload
def from_ordered_key(
    keys: _RegisterPayload,
    /,
    dtype: _Float64Selector,
) -> ThreadData[Float64]: ...
@overload
def from_ordered_key(
    keys: _RegisterPayload,
    /,
    dtype: None = None,
) -> ThreadData[Any]: ...
@overload
def from_ordered_key(  # type: ignore[overload-overlap]
    keys: ThreadData[Uint16] | ThreadData[np.uint16],
    /,
    dtype: _Float16Selector,
) -> ThreadData[Float16]: ...
@overload
def from_ordered_key(
    keys: ThreadData[Uint16] | ThreadData[np.uint16],
    /,
    dtype: _BFloat16Selector,
) -> ThreadData[BFloat16]: ...
@overload
def from_ordered_key(  # type: ignore[overload-overlap]
    keys: ThreadData[Uint32] | ThreadData[np.uint32],
    /,
    dtype: _Float32Selector | None = None,
) -> ThreadData[Float32]: ...
@overload
def from_ordered_key(
    keys: ThreadData[Uint64] | ThreadData[np.uint64],
    /,
    dtype: _Float64Selector | None = None,
) -> ThreadData[Float64]: ...
@overload
def from_ordered_key(  # type: ignore[overload-overlap]
    keys: Uint16 | np.uint16,
    /,
    dtype: _Float16Selector,
) -> Float16: ...
@overload
def from_ordered_key(
    keys: Uint16 | np.uint16,
    /,
    dtype: _BFloat16Selector,
) -> BFloat16: ...
@overload
def from_ordered_key(  # type: ignore[overload-overlap]
    keys: Uint32 | np.uint32,
    /,
    dtype: _Float32Selector | None = None,
) -> Float32: ...
@overload
def from_ordered_key(
    keys: Uint64 | np.uint64,
    /,
    dtype: _Float64Selector | None = None,
) -> Float64: ...
