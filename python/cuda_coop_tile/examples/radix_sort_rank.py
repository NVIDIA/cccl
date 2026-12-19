# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Sort the keys of each tile, sort three other ways, rank the keys of a tile,
and sort a tile of 32 keys."""

from __future__ import annotations

# tile-radix_sort_rank-kernel-begin
import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def sort_kernel(source, result):
    tile_index = ct.bid(0)
    keys = ct.load(source, index=(tile_index,), shape=(TILE_ITEMS,))
    ordered = coop.radix_sort_keys(keys)
    ct.store(result, index=(tile_index,), tile=ordered)
    # tile-radix_sort_rank-kernel-end


@ct.kernel
def variants_kernel(scores, ids, cells, row_bit, results):
    keys = ct.load(scores, index=(0,), shape=(TILE_ITEMS,))
    values = ct.load(ids, index=(0,), shape=(TILE_ITEMS,))
    packed = ct.load(cells, index=(0,), shape=(TILE_ITEMS,))
    # tile-radix_sort_rank-calls-begin
    best, best_ids = coop.radix_sort_pairs(keys, values, descending=True)
    by_column = coop.radix_sort_keys(packed, end_bit=4)
    by_row = coop.radix_sort_keys(packed, begin_bit=row_bit)
    # tile-radix_sort_rank-calls-end
    ct.store(results, index=(0,), tile=best)
    ct.store(results, index=(1,), tile=best_ids)
    ct.store(results, index=(2,), tile=by_column)
    ct.store(results, index=(3,), tile=by_row)


@ct.kernel
def rank_kernel(cells, row_bit, ranks):
    packed = ct.load(cells, index=(0,), shape=(TILE_ITEMS,))
    # tile-radix_sort_rank-rank-begin
    column_ranks = coop.radix_rank_keys(packed)
    row_ranks = coop.radix_rank_keys(packed, begin_bit=row_bit, descending=True)
    # tile-radix_sort_rank-rank-end
    ct.store(ranks, index=(0,), tile=column_ranks)
    ct.store(ranks, index=(1,), tile=row_ranks)


# tile-radix_sort_rank-small-begin
@ct.kernel(num_worker_warps=1)
def small_kernel(source, result):
    keys = ct.load(source, index=(0,), shape=(32,))
    ordered = coop.radix_sort_keys(keys)
    ct.store(result, index=(0,), tile=ordered)
    # tile-radix_sort_rank-small-end


def main():
    import torch

    stream = torch.cuda.current_stream()
    positions = torch.arange(2 * TILE_ITEMS, device="cuda", dtype=torch.int32)
    # Every key from -256 to 255 once, in a scattered order.
    keys = (positions * 73) % (2 * TILE_ITEMS) - TILE_ITEMS
    ordered = torch.empty_like(keys)
    ct.launch(stream, (2, 1, 1), sort_kernel, (keys, ordered))

    # Each tile is sorted on its own, with its negative keys first.
    rows = keys.reshape(2, TILE_ITEMS).tolist()
    first, second = ordered.reshape(2, TILE_ITEMS).tolist()
    assert first == sorted(rows[0]) and second == sorted(rows[1])

    ids = torch.arange(TILE_ITEMS, device="cuda", dtype=torch.int32)
    # Each score from 0 to 127 twice, at positions i and i + 128.
    scores = (ids * 37) % 128
    # Every cell of a grid of 16 rows and 16 columns once, in a scattered
    # order. A cell is row * 16 + column: bits 0 to 3 hold the column and
    # the bits from row_bit up hold the row.
    cells = (ids * 101 + 7) % TILE_ITEMS
    row_bit = 4
    results = torch.empty(4 * TILE_ITEMS, device="cuda", dtype=torch.int32)
    ct.launch(
        stream,
        (1, 1, 1),
        variants_kernel,
        (scores, ids, cells, row_bit, results),
    )
    best, best_ids, by_column, by_row = results.reshape(4, TILE_ITEMS).tolist()

    # The largest score comes first. Of two equal scores, the one that comes
    # first in the tile stays first, and each id moves with its score.
    held = scores.tolist()
    order = sorted(range(TILE_ITEMS), key=lambda i: -held[i])
    assert best == [held[i] for i in order] and best_ids == order
    # Cells of one column, or of one row, keep the order they have in the tile.
    packed = cells.tolist()
    assert by_column == sorted(packed, key=lambda cell: cell % 16)
    assert by_row == sorted(packed, key=lambda cell: cell // 16)

    ranks = torch.empty(2 * TILE_ITEMS, device="cuda", dtype=torch.int32)
    ct.launch(stream, (1, 1, 1), rank_kernel, (cells, row_bit, ranks))
    column_ranks, row_ranks = ranks.reshape(2, TILE_ITEMS).tolist()
    # A rank is the position that a sort on the same bits gives the key.
    assert [by_column[rank] for rank in column_ranks] == packed
    last_row_first = sorted(packed, key=lambda cell: -(cell // 16))
    assert [last_row_first[rank] for rank in row_ranks] == packed

    small_keys = keys[:32].clone()
    small = torch.empty_like(small_keys)
    ct.launch(stream, (1, 1, 1), small_kernel, (small_keys, small))
    assert small.tolist() == sorted(small_keys.tolist())
    print(first[:4], best_ids[:4], by_column[:4], column_ranks[:4])


if __name__ == "__main__":
    main()
