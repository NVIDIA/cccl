# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Turn 1024 counts into offsets that run through the whole array: sum each
tile, then scan each tile from the total of the tiles before it."""

from __future__ import annotations

# tile-whole-array-kernels-begin
import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256
TILE_COUNT = 4


@ct.kernel
def totals_kernel(counts, totals):
    tile_index = ct.bid(0)
    values = ct.load(counts, index=(tile_index,), shape=(TILE_ITEMS,))
    ct.store(totals, index=(tile_index,), tile=coop.sum(values))


@ct.kernel
def offsets_kernel(counts, starts, offsets):
    tile_index = ct.bid(0)
    values = ct.load(counts, index=(tile_index,), shape=(TILE_ITEMS,))
    start = ct.load(starts, index=(tile_index,), shape=(1,))
    sums = coop.exclusive_sum(values, prefix_value=start)
    ct.store(offsets, index=(tile_index,), tile=sums)
    # tile-whole-array-kernels-end


def main():
    import torch

    stream = torch.cuda.current_stream()
    size = TILE_COUNT * TILE_ITEMS
    counts = torch.arange(size, device="cuda", dtype=torch.int32) % 5
    totals = torch.empty(TILE_COUNT, device="cuda", dtype=torch.int32)
    offsets = torch.empty_like(counts)

    # tile-whole-array-launches-begin
    grid = (TILE_COUNT, 1, 1)
    ct.launch(stream, grid, totals_kernel, (counts, totals))
    # Where each tile starts: the exclusive sum of the totals.
    starts = totals.cumsum(dim=0, dtype=torch.int32) - totals
    ct.launch(stream, grid, offsets_kernel, (counts, starts, offsets))
    # tile-whole-array-launches-end

    # One scan of the whole array, which no tile boundary interrupts.
    expected = counts.cumsum(dim=0, dtype=torch.int32) - counts
    torch.testing.assert_close(offsets, expected)
    print(starts.tolist(), offsets[TILE_ITEMS : TILE_ITEMS + 4].tolist())


if __name__ == "__main__":
    main()
