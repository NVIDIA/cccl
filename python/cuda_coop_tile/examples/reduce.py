# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Shift each tile so its smallest value is zero, reduce a tile and the rows
of a matrix four other ways, and repeat the shift with cuTile's own minimum."""

from __future__ import annotations

# tile-reduce-kernel-begin
import cuda.tile as ct

import cuda.coop.tile as coop

TILE_ITEMS = 256


@ct.kernel
def shift_kernel(source, shifted):
    tile_index = ct.bid(0)
    values = ct.load(source, index=(tile_index,), shape=(TILE_ITEMS,))
    minimum = coop.reduce(values, binary_op="min")
    ct.store(shifted, index=(tile_index,), tile=values - minimum)
    # tile-reduce-kernel-end


@ct.kernel
def native_shift_kernel(source, shifted):
    tile_index = ct.bid(0)
    values = ct.load(source, index=(tile_index,), shape=(TILE_ITEMS,))
    # tile-reduce-native-begin
    ct.store(shifted, index=(tile_index,), tile=values - ct.min(values))
    # tile-reduce-native-end


@ct.kernel
def variants_kernel(source, table, totals, repeated_out, sums_out, shifted_out):
    values = ct.load(source, index=(0,), shape=(TILE_ITEMS,))
    matrix = ct.load(table, index=(0, 0), shape=(8, 128))
    # tile-reduce-calls-begin
    total = coop.sum(values)
    repeated = coop.sum(values, broadcast=True)
    row_sums = coop.sum(matrix, axis=1, algorithm="raking")
    row_minimum = coop.reduce(
        matrix, axis=1, keepdims=True, binary_op="min", algorithm="raking"
    )
    # tile-reduce-calls-end
    ct.store(totals, index=(0,), tile=total)
    ct.store(repeated_out, index=(0,), tile=repeated)
    ct.store(sums_out, index=(0,), tile=row_sums)
    ct.store(shifted_out, index=(0, 0), tile=matrix - row_minimum)


def main():
    import torch

    stream = torch.cuda.current_stream()
    source = torch.arange(2 * TILE_ITEMS, device="cuda", dtype=torch.int32) - 19
    shifted = torch.empty_like(source)
    ct.launch(stream, (2, 1, 1), shift_kernel, (source, shifted))

    rows = source.reshape(2, TILE_ITEMS)
    expected = rows - rows.min(dim=1, keepdim=True).values
    torch.testing.assert_close(shifted.reshape(2, TILE_ITEMS), expected)

    native = torch.empty_like(source)
    ct.launch(stream, (2, 1, 1), native_shift_kernel, (source, native))
    torch.testing.assert_close(native, shifted)

    index = torch.arange(8 * 128, device="cuda", dtype=torch.int32)
    # The smallest value of row r is r.
    table = (index % 11 + index // 128).reshape(8, 128)
    totals = torch.full((2,), -1, device="cuda", dtype=torch.int32)
    repeated = torch.empty(TILE_ITEMS, device="cuda", dtype=torch.int32)
    row_sums = torch.empty(8, device="cuda", dtype=torch.int32)
    row_shifted = torch.empty_like(table)
    ct.launch(
        stream,
        (1, 1, 1),
        variants_kernel,
        (source, table, totals, repeated, row_sums, row_shifted),
    )

    total = source[:TILE_ITEMS].sum(dtype=torch.int32)
    # The total is one value: the store writes one position.
    assert totals.tolist() == [int(total), -1]
    torch.testing.assert_close(repeated, total.expand(TILE_ITEMS))
    torch.testing.assert_close(row_sums, table.sum(dim=1, dtype=torch.int32))
    torch.testing.assert_close(
        row_shifted, table - table.min(dim=1, keepdim=True).values
    )
    print(shifted[:4].tolist(), int(total), row_sums[:3].tolist())


if __name__ == "__main__":
    main()
