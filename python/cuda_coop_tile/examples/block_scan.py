# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Turn the counts in two tiles into starting offsets and check them."""

from __future__ import annotations

import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def offsets_kernel(counts, offsets):
    tile_index = ct.bid(0)
    values = ct.load(counts, index=(tile_index,), shape=(TILE_ITEMS,))
    sums = coop.exclusive_sum(values)
    ct.store(offsets, index=(tile_index,), tile=sums)


def main():
    import torch

    # Two tiles of counts: 0, 1, 2, ... and 256, 257, 258, ...
    counts = torch.arange(2 * TILE_ITEMS, device="cuda", dtype=torch.int32)
    offsets = torch.empty_like(counts)

    # One block for each tile.
    stream = torch.cuda.current_stream()
    ct.launch(stream, (2, 1, 1), offsets_kernel, (counts, offsets))

    rows = counts.reshape(2, TILE_ITEMS)
    expected = rows.cumsum(dim=1, dtype=torch.int32) - rows
    result = offsets.reshape(2, TILE_ITEMS)
    torch.testing.assert_close(result, expected)
    print(result[:, :4].tolist())


if __name__ == "__main__":
    main()
