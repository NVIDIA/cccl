# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Regroup a tile of 256 values for 128 threads both ways and put it back,
regroup it for 64 threads, and shift tiles of 128 and of 256 values."""

from __future__ import annotations

# tile-exchange_shuffle-kernel-begin
import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def regroup_kernel(source, results):
    values = ct.load(source, index=(0,), shape=(TILE_ITEMS,))
    blocked = coop.exchange_striped_to_blocked(values, block_threads=128)
    striped = coop.exchange_blocked_to_striped(values, block_threads=128)
    ct.store(results, index=(0,), tile=blocked)
    ct.store(results, index=(1,), tile=striped)
    # tile-exchange_shuffle-kernel-end


# tile-exchange-kernel-begin
@ct.kernel
def exchange_kernel(source, results):
    values = ct.load(source, index=(0,), shape=(TILE_ITEMS,))
    blocked = coop.exchange_striped_to_blocked(values, block_threads=128)
    restored = coop.exchange_blocked_to_striped(blocked, block_threads=128)
    ct.store(results, index=(0,), tile=blocked)
    ct.store(results, index=(1,), tile=restored)
    # tile-exchange-kernel-end


# tile-exchange_shuffle-width-begin
@ct.kernel(num_worker_warps=2)
def width_kernel(source, results):
    values = ct.load(source, index=(0,), shape=(TILE_ITEMS,))
    blocked = coop.exchange_striped_to_blocked(values, block_threads=64)
    ct.store(results, index=(0,), tile=blocked)
    # tile-exchange_shuffle-width-end


@ct.kernel
def shuffle_kernel(source, distance, results):
    values = ct.load(source, index=(0,), shape=(128,))
    # tile-exchange_shuffle-calls-begin
    previous = coop.shuffle_up(values)
    following = coop.shuffle_down(values)
    shifted = coop.shuffle_offset(values, distance=3)
    rotated = coop.shuffle_rotate(values, distance=distance)
    # tile-exchange_shuffle-calls-end
    ct.store(results, index=(0,), tile=previous)
    ct.store(results, index=(1,), tile=following)
    ct.store(results, index=(2,), tile=shifted)
    ct.store(results, index=(3,), tile=rotated)


# tile-exchange_shuffle-long-begin
@ct.kernel(num_worker_warps=8)
def long_kernel(source, results):
    values = ct.load(source, index=(0,), shape=(TILE_ITEMS,))
    shifted = coop.shuffle_offset(values, distance=-3)
    rotated = coop.shuffle_rotate(values, distance=3)
    ct.store(results, index=(0,), tile=shifted)
    ct.store(results, index=(1,), tile=rotated)
    # tile-exchange_shuffle-long-end


def main():
    import torch

    stream = torch.cuda.current_stream()
    source = torch.arange(TILE_ITEMS, device="cuda", dtype=torch.int32)
    regrouped = torch.empty(2 * TILE_ITEMS, device="cuda", dtype=torch.int32)
    ct.launch(stream, (1, 1, 1), regroup_kernel, (source, regrouped))
    blocked, striped = regrouped.reshape(2, TILE_ITEMS)

    # Thread t of 128 holds the items at positions t and t + 128.
    paired = source.reshape(2, 128).T.reshape(-1)
    torch.testing.assert_close(blocked, paired)
    # The other way, the pair at 2t and 2t + 1 goes to t and t + 128.
    torch.testing.assert_close(striped, source.reshape(128, 2).T.reshape(-1))

    returned = torch.empty_like(regrouped)
    ct.launch(stream, (1, 1, 1), exchange_kernel, (source, returned))
    torch.testing.assert_close(returned[:TILE_ITEMS], paired)
    torch.testing.assert_close(returned[TILE_ITEMS:], source)

    # Thread t of 64 holds positions t, t + 64, t + 128 and t + 192.
    narrow = torch.empty_like(source)
    ct.launch(stream, (1, 1, 1), width_kernel, (source, narrow))
    torch.testing.assert_close(narrow, source.reshape(4, 64).T.reshape(-1))

    distance = 2
    moved = torch.empty(4 * 128, device="cuda", dtype=torch.int32)
    ct.launch(stream, (1, 1, 1), shuffle_kernel, (source, distance, moved))
    previous, following, shifted, rotated = moved.reshape(4, 128)
    first = source[:128]
    torch.testing.assert_close(previous, torch.cat((first[:1], first[:-1])))
    torch.testing.assert_close(following, torch.cat((first[1:], first[-1:])))
    # The last three positions have no value three after them.
    torch.testing.assert_close(shifted, torch.cat((first[3:], first[-3:])))
    torch.testing.assert_close(rotated, first.roll(-distance))

    longer = torch.empty_like(regrouped)
    ct.launch(stream, (1, 1, 1), long_kernel, (source, longer))
    back, around = longer.reshape(2, TILE_ITEMS)
    torch.testing.assert_close(back, torch.cat((source[:3], source[:-3])))
    torch.testing.assert_close(around, source.roll(-3))
    print(
        blocked[:6].tolist(),
        striped[:4].tolist(),
        shifted[-4:].tolist(),
        rotated[-4:].tolist(),
    )


if __name__ == "__main__":
    main()
