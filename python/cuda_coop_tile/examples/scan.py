# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Turn the counts in each tile into starting offsets, scan one tile four
other ways, and scan a tile of 32 values."""

from __future__ import annotations

# tile-scan-kernel-begin
import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def offsets_kernel(counts, offsets):
    tile_index = ct.bid(0)
    values = ct.load(counts, index=(tile_index,), shape=(TILE_ITEMS,))
    sums = coop.exclusive_sum(values)
    ct.store(offsets, index=(tile_index,), tile=sums)
    # tile-scan-kernel-end


@ct.kernel
def variants_kernel(counts, first_offset, results):
    values = ct.load(counts, index=(0,), shape=(TILE_ITEMS,))
    # tile-scan-calls-begin
    shifted = coop.exclusive_sum(values, prefix_value=first_offset)
    running = coop.inclusive_sum(values)
    largest = coop.inclusive_scan(values, scan_op="max")
    largest_before = coop.exclusive_scan(values, scan_op="max", initial_value=0)
    # tile-scan-calls-end
    ct.store(results, index=(0,), tile=shifted)
    ct.store(results, index=(1,), tile=running)
    ct.store(results, index=(2,), tile=largest)
    ct.store(results, index=(3,), tile=largest_before)


# tile-scan-small-begin
@ct.kernel(num_worker_warps=1)
def small_kernel(counts, offsets):
    values = ct.load(counts, index=(0,), shape=(32,))
    sums = coop.exclusive_sum(values)
    ct.store(offsets, index=(0,), tile=sums)
    # tile-scan-small-end


def main():
    import torch

    stream = torch.cuda.current_stream()
    counts = torch.arange(2 * TILE_ITEMS, device="cuda", dtype=torch.int32) % 5
    offsets = torch.empty_like(counts)
    ct.launch(stream, (2, 1, 1), offsets_kernel, (counts, offsets))

    rows = counts.reshape(2, TILE_ITEMS)
    exclusive = rows.cumsum(dim=1, dtype=torch.int32) - rows
    torch.testing.assert_close(offsets.reshape(2, TILE_ITEMS), exclusive)

    first_offset = 1000
    results = torch.empty(4 * TILE_ITEMS, device="cuda", dtype=torch.int32)
    ct.launch(
        stream, (1, 1, 1), variants_kernel, (counts, first_offset, results)
    )

    values = rows[0]
    inclusive_max = values.cummax(dim=0).values
    exclusive_max = torch.cat(
        (torch.zeros_like(values[:1]), inclusive_max[:-1])
    )
    expected = torch.stack(
        (
            exclusive[0] + first_offset,
            values.cumsum(dim=0, dtype=torch.int32),
            inclusive_max,
            exclusive_max,
        )
    )
    torch.testing.assert_close(results.reshape(4, TILE_ITEMS), expected)

    small_counts = counts[:32].clone()
    small_offsets = torch.empty_like(small_counts)
    ct.launch(stream, (1, 1, 1), small_kernel, (small_counts, small_offsets))
    torch.testing.assert_close(small_offsets, exclusive[0, :32])
    print(offsets[:6].tolist())


if __name__ == "__main__":
    main()
