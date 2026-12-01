# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Reject unsupported histogram calls through stubs."""

from __future__ import annotations

from typing import Literal

import numpy as np
from cutlass import Int32

import cuda.coop.cutlass as coop

block = coop.this_block()
warp = coop.this_warp()
logical = warp.group_by(8)
mapped = block.group_by(2)
scalar = Int32(1)
values = coop.ThreadData(items_per_thread=2, dtype=np.int32)


coop.histogram(warp, values, bins=32)  # expected-error: [arg-type]
coop.histogram(  # expected-error: [call-overload]
    block, scalar, bins=32
)
coop.histogram(
    block,
    values,
    bins=32,
    counter_dtype=np.float32,  # expected-error: [arg-type]
)
coop.histogram(  # expected-error: [call-overload]
    block, values, bins=32, algorithm="other"
)

counters = coop.histogram_init(block, bins=70)
coop.histogram_init(block, counters, bins=70)  # expected-error: [call-overload]
coop.histogram_init(block)  # expected-error: [call-overload]
coop.histogram_composite(warp, values, counters)  # expected-error: [arg-type]
coop.histogram_composite(  # expected-error: [call-overload]
    block, values, counters, bins_per_thread=2
)


def reject_atomic_scratch(algorithm: Literal["atomic", "sort"]) -> None:
    scratch = coop.TempStorage()
    coop.histogram_composite(  # expected-error: [call-overload]
        block, values, counters, temp_storage=scratch
    )
    coop.histogram_composite(  # expected-error: [call-overload]
        block, values, counters, algorithm="atomic", temp_storage=scratch
    )
    coop.histogram_composite(
        block,
        values,
        counters,
        algorithm=algorithm,  # expected-error: [arg-type]
        temp_storage=scratch,
    )


floats = coop.ThreadData.from_values(np.float32(1))
shorts = coop.ThreadData.from_values(np.int16(1))
coop.histogram(block, floats, bins=2)  # expected-error: [arg-type]
coop.histogram(block, shorts, bins=2)  # expected-error: [arg-type]
coop.histogram_composite(
    block,
    floats,  # expected-error: [arg-type]
    counters,
)
coop.histogram_composite(
    block,
    shorts,  # expected-error: [arg-type]
    counters,
)


def reject_untracked_scratch(storage: coop.TempStorageLike) -> None:
    coop.histogram(  # expected-error: [call-overload]
        block, values, bins=2, temp_storage=storage
    )
    coop.histogram_composite(  # expected-error: [call-overload]
        block, values, counters, algorithm="sort", temp_storage=storage
    )


coop.histogram(  # expected-error: [call-overload]
    block, values, bins=2, counter_dtype=1
)
coop.histogram_init(  # expected-error: [call-overload]
    block, bins=2, counter_dtype=np.uint32(1)
)
