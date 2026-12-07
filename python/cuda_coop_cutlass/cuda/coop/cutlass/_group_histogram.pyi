# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Declare static result types for ``cuda.coop.cutlass.histogram``.

Histogram returns CuTe counters of the width and signedness selected by
counter_dtype. An omitted selector or Python int gives Int32 counters.
The result contains bins_per_thread items.
"""

from typing import Literal, TypeAlias, overload

import numpy as np
from typing_extensions import TypeVar

from cutlass import Int32, Int64, Uint8, Uint32, Uint64

from ._temp_storage import TempStorage
from ._thread_data import (
    CutlassTensorSample,
    CutlassTensorSSASample,
    ThreadData,
)
from ._typing import BlockGroup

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

_SampleT = TypeVar("_SampleT", bound=_Sample)
_Samples: TypeAlias = (
    ThreadData[_SampleT] | CutlassTensorSample | CutlassTensorSSASample
)

_Counter = TypeVar("_Counter", Int32, Uint32, Int64, Uint64)

@overload
def histogram(
    group: BlockGroup,
    samples: _Samples[_SampleT],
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
    samples: _Samples[_SampleT],
    /,
    *,
    bins: int,
    bins_per_thread: int = 1,
    counter_dtype: type[_Counter],
    algorithm: Literal["atomic", "sort"] = "atomic",
    temp_storage: TempStorage | None = None,
) -> ThreadData[_Counter]: ...

# NumPy's width types overlap in mypy. Match the 64-bit selectors first.
@overload
def histogram(
    group: BlockGroup,
    samples: _Samples[_SampleT],
    /,
    *,
    bins: int,
    bins_per_thread: int = 1,
    counter_dtype: type[np.int64] | np.dtype[np.int64],
    algorithm: Literal["atomic", "sort"] = "atomic",
    temp_storage: TempStorage | None = None,
) -> ThreadData[Int64]: ...
@overload
def histogram(
    group: BlockGroup,
    samples: _Samples[_SampleT],
    /,
    *,
    bins: int,
    bins_per_thread: int = 1,
    counter_dtype: type[np.uint64] | np.dtype[np.uint64],
    algorithm: Literal["atomic", "sort"] = "atomic",
    temp_storage: TempStorage | None = None,
) -> ThreadData[Uint64]: ...
@overload
def histogram(
    group: BlockGroup,
    samples: _Samples[_SampleT],
    /,
    *,
    bins: int,
    bins_per_thread: int = 1,
    counter_dtype: type[np.int32] | np.dtype[np.int32],
    algorithm: Literal["atomic", "sort"] = "atomic",
    temp_storage: TempStorage | None = None,
) -> ThreadData[Int32]: ...
@overload
def histogram(
    group: BlockGroup,
    samples: _Samples[_SampleT],
    /,
    *,
    bins: int,
    bins_per_thread: int = 1,
    counter_dtype: type[np.uint32] | np.dtype[np.uint32],
    algorithm: Literal["atomic", "sort"] = "atomic",
    temp_storage: TempStorage | None = None,
) -> ThreadData[Uint32]: ...
