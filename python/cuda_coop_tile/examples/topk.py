# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Keep the 16 largest scores of a tile with their ids, select two other ways,
then sort a selection."""

from __future__ import annotations

# tile-topk-kernel-begin
import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def topk_kernel(scores, ids, best):
    keys = ct.load(scores, index=(0,), shape=(TILE_ITEMS,))
    values = ct.load(ids, index=(0,), shape=(TILE_ITEMS,))
    top_keys, top_values = coop.topk_max_pairs(keys, values, k=16)
    first_keys = ct.extract(top_keys, index=(0,), shape=(16,))
    first_values = ct.extract(top_values, index=(0,), shape=(16,))
    ct.store(best, index=(0,), tile=first_keys)
    ct.store(best, index=(1,), tile=first_values)
    # tile-topk-kernel-end


@ct.kernel
def variants_kernel(scores, count, smallest_out, largest_out):
    keys = ct.load(scores, index=(0,), shape=(TILE_ITEMS,))
    # tile-topk-calls-begin
    smallest = coop.topk_min_keys(keys, k=16)
    largest_of_first = coop.topk_max_keys(keys, k=count, valid_items=193)
    # tile-topk-calls-end
    ct.store(smallest_out, index=(0,), tile=smallest)
    ct.store(largest_out, index=(0,), tile=largest_of_first)


@ct.kernel
def ranked_kernel(scores, ranked):
    keys = ct.load(scores, index=(0,), shape=(TILE_ITEMS,))
    # tile-topk-sorted-begin
    top = coop.topk_max_keys(keys, k=16)
    ordered = coop.merge_sort_keys(
        top, descending=True, valid_items=16, oob_default=-1
    )
    # tile-topk-sorted-end
    first = ct.extract(ordered, index=(0,), shape=(16,))
    ct.store(ranked, index=(0,), tile=first)


def main():
    import torch

    stream = torch.cuda.current_stream()
    ids = torch.arange(TILE_ITEMS, device="cuda", dtype=torch.int32)
    # Every score from 0 to 255 once, in a scattered order. The nine largest
    # are at positions 193 and later.
    scores = (ids * 183) % TILE_ITEMS
    best = torch.empty(32, device="cuda", dtype=torch.int32)
    ct.launch(stream, (1, 1, 1), topk_kernel, (scores, ids, best))
    best_scores, best_ids = best.reshape(2, 16)

    # The 16 results come in no particular order, each with its own id.
    assert sorted(best_scores.tolist()) == list(range(240, 256))
    torch.testing.assert_close(scores[best_ids.long()], best_scores)

    count = 5
    smallest = torch.empty(TILE_ITEMS, device="cuda", dtype=torch.int32)
    largest = torch.empty_like(smallest)
    ct.launch(
        stream, (1, 1, 1), variants_kernel, (scores, count, smallest, largest)
    )
    assert sorted(smallest[:16].tolist()) == list(range(16))
    expected = sorted(scores[:193].tolist())[-count:]
    assert sorted(largest[:count].tolist()) == expected

    ranked = torch.empty(16, device="cuda", dtype=torch.int32)
    ct.launch(stream, (1, 1, 1), ranked_kernel, (scores, ranked))
    assert ranked.tolist() == list(range(255, 239, -1))
    print(sorted(best_scores.tolist())[:4], expected, ranked[:3].tolist())


if __name__ == "__main__":
    main()
