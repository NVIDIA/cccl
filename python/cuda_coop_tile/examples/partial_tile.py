# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Turn 456 counts into offsets: one full tile and one of 200 values."""

from __future__ import annotations

import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def offsets_kernel(counts, offsets):
    tile_index = ct.bid(0)
    values = ct.load(
        counts,
        index=(tile_index,),
        shape=(TILE_ITEMS,),
        padding_mode=ct.PaddingMode.ZERO,
    )
    sums = coop.exclusive_sum(values)
    ct.store(offsets, index=(tile_index,), tile=sums)


def main():
    import torch

    counts = torch.arange(456, device="cuda", dtype=torch.int32) % 5
    # The offsets sit at the front of a longer array that the kernel must
    # leave alone past position 455.
    storage = torch.full((512,), -1, device="cuda", dtype=torch.int32)
    offsets = storage[:456]

    # The last tile holds 200 counts, and it still takes a block.
    blocks = -(-len(counts) // TILE_ITEMS)
    stream = torch.cuda.current_stream()
    ct.launch(stream, (blocks, 1, 1), offsets_kernel, (counts, offsets))

    for start in range(0, len(counts), TILE_ITEMS):
        tile = counts[start : start + TILE_ITEMS]
        expected = tile.cumsum(dim=0, dtype=torch.int32) - tile
        torch.testing.assert_close(
            offsets[start : start + TILE_ITEMS], expected
        )
    assert bool((storage[456:] == -1).all())
    print(blocks, offsets[TILE_ITEMS : TILE_ITEMS + 6].tolist())


if __name__ == "__main__":
    main()
