# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Scan and reduce a tile with an algorithm named in each call, and check
that the results equal those of the default algorithms."""

from __future__ import annotations

import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def algorithms_kernel(source, first, scans, total_out, largest_out):
    values = ct.load(source, index=(0,), shape=(TILE_ITEMS,))
    # tile-compose-algorithms-begin
    sums = coop.exclusive_sum(values, algorithm="warp_scans")
    products = coop.exclusive_scan(
        values, scan_op="*", initial_value=first, algorithm="raking_memoize"
    )
    total = coop.sum(values, algorithm="raking")
    largest = coop.reduce(
        values, binary_op="max", algorithm="raking_commutative_only"
    )
    # tile-compose-algorithms-end
    ct.store(scans, index=(0,), tile=sums)
    ct.store(scans, index=(1,), tile=products)
    ct.store(total_out, index=(0,), tile=total)
    ct.store(largest_out, index=(0,), tile=largest)


@ct.kernel
def defaults_kernel(source, first, scans, total_out, largest_out):
    values = ct.load(source, index=(0,), shape=(TILE_ITEMS,))
    sums = coop.exclusive_sum(values)
    products = coop.exclusive_scan(values, scan_op="*", initial_value=first)
    total = coop.sum(values)
    largest = coop.reduce(values, binary_op="max")
    ct.store(scans, index=(0,), tile=sums)
    ct.store(scans, index=(1,), tile=products)
    ct.store(total_out, index=(0,), tile=total)
    ct.store(largest_out, index=(0,), tile=largest)


def main():
    import torch

    stream = torch.cuda.current_stream()
    position = torch.arange(TILE_ITEMS, device="cuda", dtype=torch.int32)
    # Every value is 1 or -1, so a product that starts at 7 stays at 7 or -7.
    source = 1 - 2 * (position % 3 == 0).to(torch.int32)
    first = 7

    def run(kernel):
        scans = torch.empty(2 * TILE_ITEMS, device="cuda", dtype=torch.int32)
        total = torch.full((2,), -1, device="cuda", dtype=torch.int32)
        largest = torch.full((2,), -1, device="cuda", dtype=torch.int32)
        ct.launch(
            stream, (1, 1, 1), kernel, (source, first, scans, total, largest)
        )
        return scans.reshape(2, TILE_ITEMS), total, largest

    sums = source.cumsum(dim=0, dtype=torch.int32) - source
    products = first * source.cumprod(dim=0, dtype=torch.int32)
    products = torch.cat((torch.full_like(source[:1], first), products[:-1]))
    for kernel in (defaults_kernel, algorithms_kernel):
        scans, total, largest = run(kernel)
        torch.testing.assert_close(scans, torch.stack((sums, products)))
        # Each reduction is one value: its store writes one position.
        assert total.tolist() == [int(source.sum()), -1]
        assert largest.tolist() == [int(source.max()), -1]
    print(
        scans[0, :4].tolist(),
        scans[1, :4].tolist(),
        int(total[0]),
        int(largest[0]),
    )


if __name__ == "__main__":
    main()
