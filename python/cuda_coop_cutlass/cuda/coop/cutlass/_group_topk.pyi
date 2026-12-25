# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Preserve independent key/value types in TopK payload results.

Every overload returns ThreadData, including for CuTe register inputs.
Register overloads return ``ThreadData[Any]`` because their element type is
known only during kernel tracing. Block results use a blocked prefix. Warp
results use a striped prefix.
"""

from typing import Any, TypeAlias, overload

import numpy as np
from typing_extensions import TypeVar

from cutlass import Int8, Int16, Int32, Int64, Uint8, Uint16, Uint32

from ._temp_storage import TempStorage
from ._thread_data import ThreadData
from ._typing import (
    BlockGroup,
    NumericScalar,
    TraceInteger,
    WarpGroup,
    _RegisterPayload,
)

_KeyT = TypeVar("_KeyT", bound=NumericScalar)
_ValueT = TypeVar("_ValueT", bound=NumericScalar)
_Count: TypeAlias = (
    int
    | np.int8
    | np.int16
    | np.int32
    | np.int64
    | np.uint8
    | np.uint16
    | np.uint32
    | Int8
    | Int16
    | Int32
    | Int64
    | Uint8
    | Uint16
    | Uint32
)

@overload
def topk_min_keys(
    group: BlockGroup,
    keys: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> ThreadData[Any]: ...
@overload
def topk_min_keys(
    group: BlockGroup,
    keys: ThreadData[_KeyT],
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> ThreadData[_KeyT]: ...
@overload
def topk_min_keys(
    group: WarpGroup,
    keys: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> ThreadData[Any]: ...
@overload
def topk_min_keys(
    group: WarpGroup,
    keys: ThreadData[_KeyT],
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> ThreadData[_KeyT]: ...
@overload
def topk_min_pairs(
    group: BlockGroup,
    keys: _RegisterPayload,
    values: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> tuple[ThreadData[Any], ThreadData[Any]]: ...
@overload
def topk_min_pairs(
    group: BlockGroup,
    keys: _RegisterPayload,
    values: ThreadData[_ValueT],
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> tuple[ThreadData[Any], ThreadData[_ValueT]]: ...
@overload
def topk_min_pairs(
    group: BlockGroup,
    keys: ThreadData[_KeyT],
    values: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> tuple[ThreadData[_KeyT], ThreadData[Any]]: ...
@overload
def topk_min_pairs(
    group: BlockGroup,
    keys: ThreadData[_KeyT],
    values: ThreadData[_ValueT],
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> tuple[ThreadData[_KeyT], ThreadData[_ValueT]]: ...
@overload
def topk_min_pairs(
    group: WarpGroup,
    keys: _RegisterPayload,
    values: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> tuple[ThreadData[Any], ThreadData[Any]]: ...
@overload
def topk_min_pairs(
    group: WarpGroup,
    keys: _RegisterPayload,
    values: ThreadData[_ValueT],
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> tuple[ThreadData[Any], ThreadData[_ValueT]]: ...
@overload
def topk_min_pairs(
    group: WarpGroup,
    keys: ThreadData[_KeyT],
    values: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> tuple[ThreadData[_KeyT], ThreadData[Any]]: ...
@overload
def topk_min_pairs(
    group: WarpGroup,
    keys: ThreadData[_KeyT],
    values: ThreadData[_ValueT],
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> tuple[ThreadData[_KeyT], ThreadData[_ValueT]]: ...
@overload
def topk_max_keys(
    group: BlockGroup,
    keys: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> ThreadData[Any]: ...
@overload
def topk_max_keys(
    group: BlockGroup,
    keys: ThreadData[_KeyT],
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> ThreadData[_KeyT]: ...
@overload
def topk_max_keys(
    group: WarpGroup,
    keys: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> ThreadData[Any]: ...
@overload
def topk_max_keys(
    group: WarpGroup,
    keys: ThreadData[_KeyT],
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> ThreadData[_KeyT]: ...
@overload
def topk_max_pairs(
    group: BlockGroup,
    keys: _RegisterPayload,
    values: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> tuple[ThreadData[Any], ThreadData[Any]]: ...
@overload
def topk_max_pairs(
    group: BlockGroup,
    keys: _RegisterPayload,
    values: ThreadData[_ValueT],
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> tuple[ThreadData[Any], ThreadData[_ValueT]]: ...
@overload
def topk_max_pairs(
    group: BlockGroup,
    keys: ThreadData[_KeyT],
    values: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> tuple[ThreadData[_KeyT], ThreadData[Any]]: ...
@overload
def topk_max_pairs(
    group: BlockGroup,
    keys: ThreadData[_KeyT],
    values: ThreadData[_ValueT],
    /,
    *,
    k: _Count,
    max_k: None = None,
    valid_items: _Count | None = None,
    temp_storage: TempStorage | None = None,
) -> tuple[ThreadData[_KeyT], ThreadData[_ValueT]]: ...
@overload
def topk_max_pairs(
    group: WarpGroup,
    keys: _RegisterPayload,
    values: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> tuple[ThreadData[Any], ThreadData[Any]]: ...
@overload
def topk_max_pairs(
    group: WarpGroup,
    keys: _RegisterPayload,
    values: ThreadData[_ValueT],
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> tuple[ThreadData[Any], ThreadData[_ValueT]]: ...
@overload
def topk_max_pairs(
    group: WarpGroup,
    keys: ThreadData[_KeyT],
    values: _RegisterPayload,
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> tuple[ThreadData[_KeyT], ThreadData[Any]]: ...
@overload
def topk_max_pairs(
    group: WarpGroup,
    keys: ThreadData[_KeyT],
    values: ThreadData[_ValueT],
    /,
    *,
    k: _Count,
    max_k: TraceInteger | None = None,
    valid_items: _Count | None = None,
    temp_storage: None = None,
) -> tuple[ThreadData[_KeyT], ThreadData[_ValueT]]: ...
