# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Subtract from each reading the one before it, in each of two tiles, flag
where the runs of equal readings begin and end, and flag a tile of 32
readings."""

from __future__ import annotations

# tile-adjacent_discontinuity-kernel-begin
import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def differences_kernel(readings, changes):
    tile_index = ct.bid(0)
    values = ct.load(readings, index=(tile_index,), shape=(TILE_ITEMS,))
    differences = coop.adjacent_difference_subtract_left(values)
    ct.store(changes, index=(tile_index,), tile=differences)
    # tile-adjacent_discontinuity-kernel-end


@ct.kernel
def variants_kernel(readings, right_out, heads_out, tails_out):
    tile_index = ct.bid(0)
    values = ct.load(readings, index=(tile_index,), shape=(TILE_ITEMS,))
    # tile-adjacent_discontinuity-calls-begin
    right = coop.adjacent_difference_subtract_right(values)
    heads = coop.discontinuity_flag_heads(values)
    tails = coop.discontinuity_flag_tails(values)
    # tile-adjacent_discontinuity-calls-end
    ct.store(right_out, index=(tile_index,), tile=right)
    ct.store(heads_out, index=(tile_index,), tile=heads)
    ct.store(tails_out, index=(tile_index,), tile=tails)


@ct.kernel
def run_ends_kernel(readings, heads_out, tails_out):
    tile_index = ct.bid(0)
    values = ct.load(readings, index=(tile_index,), shape=(TILE_ITEMS,))
    # tile-adjacent_discontinuity-pair-begin
    heads, tails = coop.discontinuity_flag_heads_and_tails(values)
    # tile-adjacent_discontinuity-pair-end
    ct.store(heads_out, index=(tile_index,), tile=heads)
    ct.store(tails_out, index=(tile_index,), tile=tails)


# tile-adjacent_discontinuity-small-begin
@ct.kernel(num_worker_warps=1)
def small_kernel(readings, heads_out):
    values = ct.load(readings, index=(0,), shape=(32,))
    heads = coop.discontinuity_flag_heads(values)
    ct.store(heads_out, index=(0,), tile=heads)
    # tile-adjacent_discontinuity-small-end


def main():
    import torch

    # Two tiles of readings in runs of three: 10, 10, 10, 12, 12, 12, 14, ...
    # The run at positions 255 to 257 has one reading in the first tile and
    # two in the second.
    position = torch.arange(2 * TILE_ITEMS, device="cuda", dtype=torch.int32)
    readings = 10 + (position // 3 * 7) % 5
    changes = torch.empty_like(readings)

    # One block for each tile.
    stream = torch.cuda.current_stream()
    ct.launch(stream, (2, 1, 1), differences_kernel, (readings, changes))

    # Each tile on its own: its first position keeps its reading, also in
    # the second tile, where the reading before it is the same.
    rows = readings.reshape(2, TILE_ITEMS)
    step = rows[:, 1:] - rows[:, :-1]
    left = rows.clone()
    left[:, 1:] = step
    result = changes.reshape(2, TILE_ITEMS)
    torch.testing.assert_close(result, left)

    right_out = torch.empty_like(readings)
    heads_out = torch.empty_like(readings)
    tails_out = torch.empty_like(readings)
    outputs = (right_out, heads_out, tails_out)
    ct.launch(stream, (2, 1, 1), variants_kernel, (readings, *outputs))

    # The last position of each tile keeps its reading, and a run begins and
    # ends with each tile.
    right = rows.clone()
    right[:, :-1] = -step
    heads = torch.ones_like(rows)
    heads[:, 1:] = (step != 0).to(torch.int32)
    tails = torch.ones_like(rows)
    tails[:, :-1] = (step != 0).to(torch.int32)
    torch.testing.assert_close(right_out.reshape(2, TILE_ITEMS), right)
    torch.testing.assert_close(heads_out.reshape(2, TILE_ITEMS), heads)
    torch.testing.assert_close(tails_out.reshape(2, TILE_ITEMS), tails)

    # One call returns the same two sets of flags.
    both_heads = torch.empty_like(readings)
    both_tails = torch.empty_like(readings)
    both = (both_heads, both_tails)
    ct.launch(stream, (2, 1, 1), run_ends_kernel, (readings, *both))
    torch.testing.assert_close(both_heads.reshape(2, TILE_ITEMS), heads)
    torch.testing.assert_close(both_tails.reshape(2, TILE_ITEMS), tails)

    small_readings = readings[:32].clone()
    small_heads = torch.empty_like(small_readings)
    ct.launch(stream, (1, 1, 1), small_kernel, (small_readings, small_heads))
    torch.testing.assert_close(small_heads, heads[0, :32])

    runs = heads_out.reshape(2, TILE_ITEMS).sum(dim=1)
    print(result[:, :4].tolist(), runs.tolist())


if __name__ == "__main__":
    main()
