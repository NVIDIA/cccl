# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check partition query types and callback arguments."""

from cutlass import Uint32
from typing_extensions import assert_type

import cuda.coop.cutlass as coop


def store(view: coop.WarpPartition, offset: int) -> None:
    assert_type(view.static_group_rank, int | None)
    assert_type(view.static_unit_count, int | None)
    assert_type(view.rank("warp"), Uint32)
    assert_type(view.count(), Uint32)


groups = coop.this_block().group_as(1, 1, 3)
assert_type(groups.warp_counts, tuple[int, ...])
groups.dispatch("group_rank", store, 1)
groups.dispatch("unit_count", store, 2)
