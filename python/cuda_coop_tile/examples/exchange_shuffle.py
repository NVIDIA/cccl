# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Regroup a tile of 256 values for 128 threads, and put it back."""

from __future__ import annotations

import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256
THREADS = 128


# tile-exchange-kernel-begin
@ct.kernel
def exchange_kernel(source, results):
    values = ct.load(source, index=(0,), shape=(TILE_ITEMS,))
    blocked = coop.exchange_striped_to_blocked(values, block_threads=128)
    restored = coop.exchange_blocked_to_striped(blocked, block_threads=128)
    ct.store(results, index=(0,), tile=blocked)
    ct.store(results, index=(1,), tile=restored)
    # tile-exchange-kernel-end


def main():
    import torch

    source = torch.arange(TILE_ITEMS, device="cuda", dtype=torch.int32)
    results = torch.empty(2 * TILE_ITEMS, device="cuda", dtype=torch.int32)
    stream = torch.cuda.current_stream()
    ct.launch(stream, (1, 1, 1), exchange_kernel, (source, results))
    blocked, restored = results.reshape(2, TILE_ITEMS)

    # Thread t of 128 holds the items at positions t and t + 128.
    items = TILE_ITEMS // THREADS
    expected = source.reshape(items, THREADS).T.reshape(-1)
    torch.testing.assert_close(blocked, expected)
    torch.testing.assert_close(restored, source)
    print(blocked[:6].tolist())


if __name__ == "__main__":
    main()
