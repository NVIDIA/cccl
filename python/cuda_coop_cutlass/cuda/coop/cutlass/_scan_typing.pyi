# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Pair NumPy and CUTLASS scalar types for Scan initial values.

One overload covers both spellings of a dtype for each group and input
shape. Its bounded TypeVar preserves the input type in the result and
aggregate. The seed can use either spelling of the same dtype.

Each seed has a distinct protocol so mypy can distinguish NumPy widths
when checking for overlapping overloads. ``_ExactScalar`` keeps the seed
invariant and ``_CompilerIdentity`` also requires a compiler scalar.
"""

from typing import Protocol, TypeAlias, TypeVar

import numpy

from cuda.coop.cutlass._typing import CompilerScalarLike, _ExactScalar

# CUTLASS is optional for consumers of the CUTLASS API.
from cutlass import (
    Float16,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
)

# Missing CUTLASS types become Any only inside these guarded protocols.
# The per-class ignores cover that optional import, not consumer arguments.
_T = TypeVar("_T")

class _CompilerIdentity(CompilerScalarLike, _ExactScalar[_T], Protocol[_T]): ...
class _CutlassInt8(_CompilerIdentity[Int8], Protocol):  # type: ignore[no-any-unimported, unused-ignore]
    ...
class _NumpyInt8(_ExactScalar[numpy.int8], Protocol): ...

_SeedInt8: TypeAlias = _NumpyInt8 | _CutlassInt8  # noqa: PYI047 - Imported by scan overloads.
_Int8T = TypeVar("_Int8T", bound=numpy.int8 | _CutlassInt8)  # noqa: PYI018 - Imported by scan overloads.

class _CutlassUint8(_CompilerIdentity[Uint8], Protocol):  # type: ignore[no-any-unimported, unused-ignore]
    ...
class _NumpyUint8(_ExactScalar[numpy.uint8], Protocol): ...

_SeedUint8: TypeAlias = _NumpyUint8 | _CutlassUint8  # noqa: PYI047 - Imported by scan overloads.
_Uint8T = TypeVar("_Uint8T", bound=numpy.uint8 | _CutlassUint8)  # noqa: PYI018 - Imported by scan overloads.

class _CutlassInt16(_CompilerIdentity[Int16], Protocol):  # type: ignore[no-any-unimported, unused-ignore]
    ...
class _NumpyInt16(_ExactScalar[numpy.int16], Protocol): ...

_SeedInt16: TypeAlias = _NumpyInt16 | _CutlassInt16  # noqa: PYI047 - Imported by scan overloads.
_Int16T = TypeVar("_Int16T", bound=numpy.int16 | _CutlassInt16)  # noqa: PYI018 - Imported by scan overloads.

class _CutlassUint16(_CompilerIdentity[Uint16], Protocol):  # type: ignore[no-any-unimported, unused-ignore]
    ...
class _NumpyUint16(_ExactScalar[numpy.uint16], Protocol): ...

_SeedUint16: TypeAlias = _NumpyUint16 | _CutlassUint16  # noqa: PYI047 - Imported by scan overloads.
_Uint16T = TypeVar("_Uint16T", bound=numpy.uint16 | _CutlassUint16)  # noqa: PYI018 - Imported by scan overloads.

class _CutlassInt32(_CompilerIdentity[Int32], Protocol):  # type: ignore[no-any-unimported, unused-ignore]
    ...
class _NumpyInt32(_ExactScalar[numpy.int32], Protocol): ...

_SeedInt32: TypeAlias = _NumpyInt32 | _CutlassInt32  # noqa: PYI047 - Imported by scan overloads.
_Int32T = TypeVar("_Int32T", bound=numpy.int32 | _CutlassInt32)  # noqa: PYI018 - Imported by scan overloads.

class _CutlassUint32(_CompilerIdentity[Uint32], Protocol):  # type: ignore[no-any-unimported, unused-ignore]
    ...
class _NumpyUint32(_ExactScalar[numpy.uint32], Protocol): ...

_SeedUint32: TypeAlias = _NumpyUint32 | _CutlassUint32  # noqa: PYI047 - Imported by scan overloads.
_Uint32T = TypeVar("_Uint32T", bound=numpy.uint32 | _CutlassUint32)  # noqa: PYI018 - Imported by scan overloads.

class _CutlassInt64(_CompilerIdentity[Int64], Protocol):  # type: ignore[no-any-unimported, unused-ignore]
    ...
class _NumpyInt64(_ExactScalar[numpy.int64], Protocol): ...

_SeedInt64: TypeAlias = _NumpyInt64 | _CutlassInt64  # noqa: PYI047 - Imported by scan overloads.
_Int64T = TypeVar("_Int64T", bound=numpy.int64 | _CutlassInt64)  # noqa: PYI018 - Imported by scan overloads.

class _CutlassUint64(_CompilerIdentity[Uint64], Protocol):  # type: ignore[no-any-unimported, unused-ignore]
    ...
class _NumpyUint64(_ExactScalar[numpy.uint64], Protocol): ...

_SeedUint64: TypeAlias = _NumpyUint64 | _CutlassUint64  # noqa: PYI047 - Imported by scan overloads.
_Uint64T = TypeVar("_Uint64T", bound=numpy.uint64 | _CutlassUint64)  # noqa: PYI018 - Imported by scan overloads.

class _CutlassFloat16(_CompilerIdentity[Float16], Protocol):  # type: ignore[no-any-unimported, unused-ignore]
    ...
class _NumpyFloat16(_ExactScalar[numpy.float16], Protocol): ...

_SeedFloat16: TypeAlias = _NumpyFloat16 | _CutlassFloat16  # noqa: PYI047 - Imported by scan overloads.
_Float16T = TypeVar("_Float16T", bound=numpy.float16 | _CutlassFloat16)  # noqa: PYI018 - Imported by scan overloads.

class _CutlassFloat32(_CompilerIdentity[Float32], Protocol):  # type: ignore[no-any-unimported, unused-ignore]
    ...
class _NumpyFloat32(_ExactScalar[numpy.float32], Protocol): ...

_SeedFloat32: TypeAlias = _NumpyFloat32 | _CutlassFloat32  # noqa: PYI047 - Imported by scan overloads.
_Float32T = TypeVar("_Float32T", bound=numpy.float32 | _CutlassFloat32)  # noqa: PYI018 - Imported by scan overloads.

class _CutlassFloat64(_CompilerIdentity[Float64], Protocol):  # type: ignore[no-any-unimported, unused-ignore]
    ...
class _NumpyFloat64(_ExactScalar[numpy.float64], Protocol): ...

_SeedFloat64: TypeAlias = _NumpyFloat64 | _CutlassFloat64  # noqa: PYI047 - Imported by scan overloads.
_Float64T = TypeVar("_Float64T", bound=numpy.float64 | _CutlassFloat64)  # noqa: PYI018 - Imported by scan overloads.
