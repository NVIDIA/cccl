# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Sort the scores of each tile with their ids, sort scores alone in both
directions, then sort the first scores of a tile."""

from __future__ import annotations

# tile-merge_sort-kernel-begin
import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def sort_kernel(scores, ids, sorted_scores, sorted_ids):
    tile_index = ct.bid(0)
    keys = ct.load(scores, index=(tile_index,), shape=(TILE_ITEMS,))
    values = ct.load(ids, index=(tile_index,), shape=(TILE_ITEMS,))
    ordered_keys, ordered_values = coop.merge_sort_pairs(keys, values)
    ct.store(sorted_scores, index=(tile_index,), tile=ordered_keys)
    ct.store(sorted_ids, index=(tile_index,), tile=ordered_values)
    # tile-merge_sort-kernel-end


@ct.kernel
def variants_kernel(scores, smallest_first_out, largest_first_out):
    keys = ct.load(scores, index=(0,), shape=(TILE_ITEMS,))
    # tile-merge_sort-calls-begin
    smallest_first = coop.merge_sort_keys(keys)
    largest_first = coop.merge_sort_keys(keys, descending=True)
    # tile-merge_sort-calls-end
    ct.store(smallest_first_out, index=(0,), tile=smallest_first)
    ct.store(largest_first_out, index=(0,), tile=largest_first)


@ct.kernel
def partial_kernel(scores, ids, count, first_out, ranked_out, ranked_ids_out):
    keys = ct.load(scores, index=(0,), shape=(TILE_ITEMS,))
    values = ct.load(ids, index=(0,), shape=(TILE_ITEMS,))
    # tile-merge_sort-partial-begin
    first = coop.merge_sort_keys(
        keys, valid_items=count, oob_default=2147483647
    )
    ranked, ranked_ids = coop.merge_sort_pairs(
        keys, values, descending=True, valid_items=count, oob_default=-1
    )
    # tile-merge_sort-partial-end
    ct.store(first_out, index=(0,), tile=first)
    ct.store(ranked_out, index=(0,), tile=ranked)
    ct.store(ranked_ids_out, index=(0,), tile=ranked_ids)


def main():
    import torch

    stream = torch.cuda.current_stream()
    ids = torch.arange(2 * TILE_ITEMS, device="cuda", dtype=torch.int32)
    # Every score from 0 to 511 once, in a scattered order.
    scores = (ids * 73) % (2 * TILE_ITEMS)
    sorted_scores = torch.empty_like(scores)
    sorted_ids = torch.empty_like(ids)
    ct.launch(
        stream, (2, 1, 1), sort_kernel, (scores, ids, sorted_scores, sorted_ids)
    )

    # Each tile is sorted on its own, and each score keeps its id.
    expected = scores.reshape(2, TILE_ITEMS).sort(dim=1).values
    torch.testing.assert_close(sorted_scores.reshape(2, TILE_ITEMS), expected)
    torch.testing.assert_close(scores[sorted_ids.long()], sorted_scores)

    smallest_first = torch.empty(TILE_ITEMS, device="cuda", dtype=torch.int32)
    largest_first = torch.empty_like(smallest_first)
    ct.launch(
        stream,
        (1, 1, 1),
        variants_kernel,
        (scores, smallest_first, largest_first),
    )
    torch.testing.assert_close(smallest_first, expected[0])
    torch.testing.assert_close(largest_first, expected[0].flip(0))

    count = 193
    first = torch.empty_like(smallest_first)
    ranked = torch.empty_like(smallest_first)
    ranked_ids = torch.empty_like(smallest_first)
    ct.launch(
        stream,
        (1, 1, 1),
        partial_kernel,
        (scores, ids, count, first, ranked, ranked_ids),
    )
    valid = sorted(scores[:count].tolist())
    padding = TILE_ITEMS - count
    # oob_default sorts last both times and fills the other 63 positions.
    assert first.tolist() == valid + [2147483647] * padding
    assert ranked.tolist() == valid[::-1] + [-1] * padding
    torch.testing.assert_close(
        scores[ranked_ids[:count].long()], ranked[:count]
    )
    # A position that valid_items leaves out has the value 0.
    assert ranked_ids[count:].tolist() == [0] * padding
    print(
        sorted_scores[:4].tolist(),
        sorted_ids[:4].tolist(),
        first[count - 2 : count + 1].tolist(),
    )


if __name__ == "__main__":
    main()
