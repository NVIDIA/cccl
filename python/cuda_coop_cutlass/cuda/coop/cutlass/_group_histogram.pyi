# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Declare the block histogram's per-thread and shared-counter interfaces.

Histogram returns striped per-thread counts with the selected counter type.
Initialization returns a shared tensor. Composite adds a tile to that tensor.
"""

from typing import Literal, TypeAlias, overload

import numpy as np
from typing_extensions import TypeVar

from cutlass import Int32, Int64, Uint8, Uint32, Uint64, cute

from ._temp_storage import TempStorage
from ._thread_data import (
    CutlassTensorSample,
    CutlassTensorSSASample,
    ThreadData,
)
from ._typing import (
    BlockGroup,
    ReadableThreadDataLike,
)

_Sample: TypeAlias = (
    int
    | np.uint8
    | np.int32
    | np.uint32
    | np.int64
    | np.uint64
    | Uint8
    | Int32
    | Uint32
    | Int64
    | Uint64
)

_Samples: TypeAlias = (
    ReadableThreadDataLike[_Sample]
    | CutlassTensorSample
    | CutlassTensorSSASample
)
_Counter = TypeVar(
    "_Counter",
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
    Int32,
    Uint32,
    Int64,
    Uint64,
)
_NumpyCounter = TypeVar(
    "_NumpyCounter", np.int32, np.uint32, np.int64, np.uint64
)

@overload
def histogram(
    group: BlockGroup,
    samples: _Samples,
    /,
    *,
    bins: int,
    bins_per_thread: int = 1,
    counter_dtype: None | type[int] = None,
    algorithm: Literal["atomic", "sort"] = "atomic",
    temp_storage: TempStorage | None = None,
) -> ThreadData[Int32]: ...
@overload
def histogram(
    group: BlockGroup,
    samples: _Samples,
    /,
    *,
    bins: int,
    bins_per_thread: int = 1,
    counter_dtype: np.dtype[_NumpyCounter],
    algorithm: Literal["atomic", "sort"] = "atomic",
    temp_storage: TempStorage | None = None,
) -> ThreadData[_NumpyCounter]: ...
@overload
def histogram(
    group: BlockGroup,
    samples: _Samples,
    /,
    *,
    bins: int,
    bins_per_thread: int = 1,
    counter_dtype: type[_Counter],
    algorithm: Literal["atomic", "sort"] = "atomic",
    temp_storage: TempStorage | None = None,
) -> ThreadData[_Counter]: ...
@overload
def histogram_init(
    group: BlockGroup,
    /,
    *,
    bins: int,
    counter_dtype: type[int | _Counter] | np.dtype[_NumpyCounter] | None = None,
) -> cute.Tensor: ...
@overload
def histogram_init(
    group: BlockGroup, counters: cute.Tensor, /
) -> cute.Tensor: ...
@overload
def histogram_composite(
    group: BlockGroup,
    samples: _Samples,
    counters: cute.Tensor,
    /,
    *,
    algorithm: Literal["atomic", "sort"] = "atomic",
    temp_storage: None = None,
) -> None: ...
@overload
def histogram_composite(
    group: BlockGroup,
    samples: _Samples,
    counters: cute.Tensor,
    /,
    *,
    algorithm: Literal["sort"],
    temp_storage: TempStorage | None,
) -> None: ...
