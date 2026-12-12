# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Type striped warp sorts on ThreadData and CuTe register operands."""

from typing import Any, TypeAlias, overload

from typing_extensions import TypeVar

from cutlass import Int8, Int16, Int32, Int64, Uint8, Uint16, Uint32

from ._thread_data import ThreadData
from ._typing import NumericScalar, TraceInteger, WarpGroup, _RegisterPayload

_KeyT = TypeVar("_KeyT", bound=NumericScalar)
_ValueT = TypeVar("_ValueT", bound=NumericScalar)
_Count: TypeAlias = (
    TraceInteger | Int8 | Int16 | Int32 | Int64 | Uint8 | Uint16 | Uint32
)

@overload
def bitonic_sort_keys(
    group: WarpGroup,
    keys: _RegisterPayload,
    /,
    *,
    descending: bool = False,
    valid_items: _Count | None = None,
) -> ThreadData[Any]: ...
@overload
def bitonic_sort_keys(
    group: WarpGroup,
    keys: ThreadData[_KeyT],
    /,
    *,
    descending: bool = False,
    valid_items: _Count | None = None,
) -> ThreadData[_KeyT]: ...
@overload
def bitonic_sort_pairs(
    group: WarpGroup,
    keys: _RegisterPayload,
    values: _RegisterPayload,
    /,
    *,
    descending: bool = False,
    valid_items: _Count | None = None,
) -> tuple[ThreadData[Any], ThreadData[Any]]: ...
@overload
def bitonic_sort_pairs(
    group: WarpGroup,
    keys: _RegisterPayload,
    values: ThreadData[_ValueT],
    /,
    *,
    descending: bool = False,
    valid_items: _Count | None = None,
) -> tuple[ThreadData[Any], ThreadData[_ValueT]]: ...
@overload
def bitonic_sort_pairs(
    group: WarpGroup,
    keys: ThreadData[_KeyT],
    values: _RegisterPayload,
    /,
    *,
    descending: bool = False,
    valid_items: _Count | None = None,
) -> tuple[ThreadData[_KeyT], ThreadData[Any]]: ...
@overload
def bitonic_sort_pairs(
    group: WarpGroup,
    keys: ThreadData[_KeyT],
    values: ThreadData[_ValueT],
    /,
    *,
    descending: bool = False,
    valid_items: _Count | None = None,
) -> tuple[ThreadData[_KeyT], ThreadData[_ValueT]]: ...
