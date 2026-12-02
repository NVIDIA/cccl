# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Scan a tile of 64 counts and a tile of 512 in one kernel, and regroup a
tile of 512 values for 64 and for 256 threads."""

from __future__ import annotations

import cuda.tile as ct

import cuda.coop.tile as coop

SMALL_ITEMS = 64
LARGE_ITEMS = 512


# tile-compose-hint-begin
@ct.kernel(num_worker_warps=2)
def offsets_kernel(small_counts, large_counts, small_offsets, large_offsets):
    tile_index = ct.bid(0)
    small = ct.load(small_counts, index=(tile_index,), shape=(SMALL_ITEMS,))
    large = ct.load(large_counts, index=(tile_index,), shape=(LARGE_ITEMS,))
    small_sums = coop.exclusive_sum(small)
    large_sums = coop.exclusive_sum(large)
    ct.store(small_offsets, index=(tile_index,), tile=small_sums)
    ct.store(large_offsets, index=(tile_index,), tile=large_sums)
    # tile-compose-hint-end


# tile-compose-threads-begin
def regroup_kernel(threads):
    @ct.kernel(num_worker_warps=threads // 32)
    def kernel(source, results):
        values = ct.load(source, index=(0,), shape=(LARGE_ITEMS,))
        blocked = coop.exchange_striped_to_blocked(
            values, block_threads=threads
        )
        restored = coop.exchange_blocked_to_striped(
            blocked, block_threads=threads
        )
        ct.store(results, index=(0,), tile=blocked)
        ct.store(results, index=(1,), tile=restored)

    return kernel
    # tile-compose-threads-end


def main():
    import torch

    stream = torch.cuda.current_stream()
    small_counts = (
        torch.arange(2 * SMALL_ITEMS, device="cuda", dtype=torch.int32) % 5
    )
    large_counts = (
        torch.arange(2 * LARGE_ITEMS, device="cuda", dtype=torch.int32) % 7 + 1
    )
    small_offsets = torch.empty_like(small_counts)
    large_offsets = torch.empty_like(large_counts)
    ct.launch(
        stream,
        (2, 1, 1),
        offsets_kernel,
        (small_counts, large_counts, small_offsets, large_offsets),
    )
    for counts, offsets, items in (
        (small_counts, small_offsets, SMALL_ITEMS),
        (large_counts, large_offsets, LARGE_ITEMS),
    ):
        rows = counts.reshape(2, items)
        expected = rows.cumsum(dim=1, dtype=torch.int32) - rows
        torch.testing.assert_close(offsets.reshape(2, items), expected)

    source = torch.arange(LARGE_ITEMS, device="cuda", dtype=torch.int32)
    begins = []
    for threads in (64, 256):
        results = torch.empty(2 * LARGE_ITEMS, device="cuda", dtype=torch.int32)
        ct.launch(stream, (1, 1, 1), regroup_kernel(threads), (source, results))
        blocked, restored = results.reshape(2, LARGE_ITEMS)
        # Thread t holds the values at positions t, t + threads and so on.
        items = LARGE_ITEMS // threads
        expected = source.reshape(items, threads).T.reshape(-1)
        torch.testing.assert_close(blocked, expected)
        torch.testing.assert_close(restored, source)
        begins.append(blocked[:3].tolist())
    print(small_offsets[:4].tolist(), large_offsets[:4].tolist(), *begins)


if __name__ == "__main__":
    main()
