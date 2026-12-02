# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Number the runs of equal values in each tile, with two primitives."""

from __future__ import annotations

import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def run_ids_kernel(labels, ids):
    tile_index = ct.bid(0)
    values = ct.load(labels, index=(tile_index,), shape=(TILE_ITEMS,))
    heads = coop.discontinuity_flag_heads(values)
    run_ids = coop.inclusive_sum(heads)
    ct.store(ids, index=(tile_index,), tile=run_ids)


def main():
    import torch

    # 64 runs of four equal labels: 7, 7, 7, 7, 8, 8, 8, 8, ...
    labels = torch.arange(TILE_ITEMS, device="cuda", dtype=torch.int32) // 4 + 7
    ids = torch.empty_like(labels)
    stream = torch.cuda.current_stream()
    ct.launch(stream, (1, 1, 1), run_ids_kernel, (labels, ids))

    expected = (
        torch.arange(TILE_ITEMS, device="cuda", dtype=torch.int32) // 4 + 1
    )
    torch.testing.assert_close(ids, expected)
    print(ids[:6].tolist(), int(ids[-1]))


if __name__ == "__main__":
    main()
