# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Count the characters in each tile of a text, count two other ways, count
a partly filled tile, and count a tile of 32 samples."""

from __future__ import annotations

# tile-histogram-kernel-begin
import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def counts_kernel(text, counts_out):
    tile_index = ct.bid(0)
    samples = ct.load(text, index=(tile_index,), shape=(TILE_ITEMS,))
    counts = coop.histogram(samples, bins=128)
    ct.store(counts_out, index=(tile_index,), tile=counts)
    # tile-histogram-kernel-end


@ct.kernel
def variants_kernel(text, every_out, total_out):
    first = ct.load(text, index=(0,), shape=(TILE_ITEMS,))
    second = ct.load(text, index=(1,), shape=(TILE_ITEMS,))
    # tile-histogram-calls-begin
    every_byte = coop.histogram_256(first)
    same_counts = coop.histogram(first, bins=256)
    total = coop.histogram(first, bins=128) + coop.histogram(second, bins=128)
    # tile-histogram-calls-end
    ct.store(every_out, index=(0,), tile=every_byte)
    ct.store(every_out, index=(1,), tile=same_counts)
    ct.store(total_out, index=(0,), tile=total)


@ct.kernel
def padded_kernel(text, counts_out):
    tile_index = ct.bid(0)
    # tile-histogram-padded-begin
    samples = ct.load(
        text,
        index=(tile_index,),
        shape=(TILE_ITEMS,),
        padding_mode=ct.PaddingMode.ZERO,
    )
    counts = coop.histogram(samples, bins=128)
    # tile-histogram-padded-end
    ct.store(counts_out, index=(tile_index,), tile=counts)


# tile-histogram-small-begin
@ct.kernel(num_worker_warps=1)
def small_kernel(source, counts_out):
    samples = ct.load(source, index=(0,), shape=(32,))
    counts = coop.histogram(samples, bins=32)
    ct.store(counts_out, index=(0,), tile=counts)
    # tile-histogram-small-end


SENTENCE = b"the quick brown fox jumps over the lazy dog "


def counted(samples, bins):
    """How many of ``samples`` equal each value below ``bins``."""
    return [samples.count(value) for value in range(bins)]


def main():
    import torch

    stream = torch.cuda.current_stream()
    # 512 characters, two tiles. The code of every character is below 128.
    text = (SENTENCE * 12)[: 2 * TILE_ITEMS]
    first, second = text[:TILE_ITEMS], text[TILE_ITEMS:]
    source = torch.tensor(list(text), device="cuda", dtype=torch.uint8)
    counts = torch.empty(2 * 128, device="cuda", dtype=torch.int32)
    ct.launch(stream, (2, 1, 1), counts_kernel, (source, counts))

    # Each tile has its own 128 counts.
    assert counts.tolist() == counted(first, 128) + counted(second, 128)

    # Two results of 256 counts: histogram_256, then histogram with 256 bins.
    every_byte = torch.empty(2 * 256, device="cuda", dtype=torch.int32)
    total = torch.empty(128, device="cuda", dtype=torch.int32)
    ct.launch(stream, (1, 1, 1), variants_kernel, (source, every_byte, total))
    assert every_byte.tolist() == counted(first, 256) * 2
    assert total.tolist() == counted(text, 128)

    # 456 characters: the second tile holds 200 of them and 56 zeros.
    padded = torch.empty(2 * 128, device="cuda", dtype=torch.int32)
    ct.launch(stream, (2, 1, 1), padded_kernel, (source[:456], padded))
    expected = counted(text[TILE_ITEMS:456], 128)
    # The text holds no zero, so bin 0 counts the padding and nothing else.
    assert expected[0] == 0
    expected[0] = 2 * TILE_ITEMS - 456
    assert padded.tolist() == counted(first, 128) + expected

    values = bytes(i * i % 32 for i in range(32))
    small_source = torch.tensor(list(values), device="cuda", dtype=torch.uint8)
    # The 32 counts sit at the front of a longer array, and the kernel must
    # leave the rest of it alone.
    small = torch.full((64,), -1, device="cuda", dtype=torch.int32)
    ct.launch(stream, (1, 1, 1), small_kernel, (small_source, small))
    assert small.tolist() == counted(values, 32) + [-1] * 32

    e = ord("e")
    print(
        [counts[e].item(), counts[128 + e].item()],
        total[e].item(),
        padded[128].item(),
        small[:5].tolist(),
    )


if __name__ == "__main__":
    main()
