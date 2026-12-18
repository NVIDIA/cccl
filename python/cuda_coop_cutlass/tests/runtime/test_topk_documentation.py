# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check topk examples against host results."""

import numpy as np
import pytest

from tests.runtime_support import device_array

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@pytest.mark.parametrize("items_per_thread", [1, 4])
def test_topk_keys_example(items_per_thread):
    # cutlass-topk-keys-example-begin
    import cutlass
    from cutlass import cute

    import cuda.coop.cutlass as coop

    @cute.kernel
    def select_extremes(
        source: cute.Pointer,
        smallest: cute.Pointer,
        largest: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        block = coop.this_block()
        keys = coop.load(block, source, items_per_thread=items_per_thread)
        low = coop.topk_min_keys(block, keys, k=7)
        high = coop.topk_max_keys(block, keys, k=7)
        # The seven selected keys fill the first seven positions, unsorted.
        coop.store(block, smallest, low, valid_items=7)
        coop.store(block, largest, high, valid_items=7)

    @cute.jit
    def launch(
        source: cute.Pointer,
        smallest: cute.Pointer,
        largest: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        select_extremes(source, smallest, largest, items_per_thread).launch(
            grid=1, block=64
        )

    # cutlass-topk-keys-example-end
    values = (np.arange(64 * items_per_thread, dtype=np.int32) * 13) % 127 - 63
    smallest, largest = (np.full_like(values, -101) for _ in range(2))
    with (
        device_array(values) as src,
        device_array(smallest) as low,
        device_array(largest) as high,
    ):
        launch(src, low, high, items_per_thread)
    ordered = np.sort(values)
    np.testing.assert_array_equal(np.sort(smallest[:7]), ordered[:7])
    np.testing.assert_array_equal(np.sort(largest[:7]), ordered[-7:])
    np.testing.assert_array_equal(smallest[7:], -101)
    np.testing.assert_array_equal(largest[7:], -101)


@pytest.mark.parametrize("items_per_thread", [1, 4])
def test_topk_pairs_example(items_per_thread):
    # cutlass-topk-pairs-example-begin
    import cutlass
    from cutlass import cute

    import cuda.coop.cutlass as coop

    @cute.kernel
    def select_pairs(
        source: cute.Pointer,
        smallest: cute.Pointer,
        largest: cute.Pointer,
        smallest_indices: cute.Pointer,
        largest_indices: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        block = coop.this_block()
        valid_items = 64 * items_per_thread - 3
        keys = coop.load(block, source, items_per_thread=items_per_thread)
        indices = coop.ThreadData(items_per_thread)
        for item in cutlass.range_constexpr(items_per_thread):
            indices[item] = cutlass.Int32(
                block.rank() * items_per_thread + item
            )
        low, low_indices = coop.topk_min_pairs(
            block, keys, indices, k=7, valid_items=valid_items
        )
        high, high_indices = coop.topk_max_pairs(
            block, keys, indices, k=7, valid_items=valid_items
        )
        coop.store(block, smallest, low, valid_items=7)
        coop.store(block, largest, high, valid_items=7)
        coop.store(block, smallest_indices, low_indices, valid_items=7)
        coop.store(block, largest_indices, high_indices, valid_items=7)

    @cute.jit
    def launch(
        source: cute.Pointer,
        smallest: cute.Pointer,
        largest: cute.Pointer,
        smallest_indices: cute.Pointer,
        largest_indices: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        select_pairs(
            source,
            smallest,
            largest,
            smallest_indices,
            largest_indices,
            items_per_thread,
        ).launch(grid=1, block=64)

    # cutlass-topk-pairs-example-end
    values = (np.arange(64 * items_per_thread, dtype=np.int32) * 13) % 127 - 63
    smallest, largest, small_indices, large_indices = (
        np.full_like(values, -101) for _ in range(4)
    )
    with (
        device_array(values) as src,
        device_array(smallest) as low,
        device_array(largest) as high,
        device_array(small_indices) as low_index,
        device_array(large_indices) as high_index,
    ):
        launch(src, low, high, low_index, high_index, items_per_thread)
    ordered = np.sort(values[:-3])
    np.testing.assert_array_equal(np.sort(smallest[:7]), ordered[:7])
    np.testing.assert_array_equal(np.sort(largest[:7]), ordered[-7:])
    for selected, indices in (
        (smallest, small_indices),
        (largest, large_indices),
    ):
        assert np.all((indices[:7] >= 0) & (indices[:7] < len(values) - 3))
        assert len(np.unique(indices[:7])) == 7
        np.testing.assert_array_equal(values[indices[:7]], selected[:7])
        np.testing.assert_array_equal(selected[7:], -101)
        np.testing.assert_array_equal(indices[7:], -101)


@pytest.mark.parametrize("items_per_thread", [1, 4])
def test_topk_sorted_example(items_per_thread):
    # cutlass-topk-sorted-example-begin
    import cutlass
    from cutlass import cute

    import cuda.coop.cutlass as coop

    @cute.kernel
    def smallest_in_order(
        source: cute.Pointer,
        output: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        block = coop.this_block()
        keys = coop.load(block, source, items_per_thread=items_per_thread)
        ordered = coop.topk_min_keys(block, keys, k=7, sorted=True)
        coop.store(block, output, ordered, valid_items=7)

    @cute.jit
    def launch(
        source: cute.Pointer,
        output: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        smallest_in_order(source, output, items_per_thread).launch(
            grid=1, block=64
        )

    # cutlass-topk-sorted-example-end
    values = (np.arange(64 * items_per_thread, dtype=np.int32) * 13) % 127 - 63
    output = np.full_like(values, -101)
    with device_array(values) as src, device_array(output) as out:
        launch(src, out, items_per_thread)
    np.testing.assert_array_equal(output[:7], np.sort(values)[:7])
    np.testing.assert_array_equal(output[7:], -101)


@pytest.mark.parametrize("items_per_thread", [1, 4])
def test_topk_lowest_index_tie_break(items_per_thread):
    """Select tied keys deterministically by smallest integer index."""
    import cutlass
    from cutlass import cute

    import cuda.coop.cutlass as coop

    @cute.kernel
    def top_scores_lowest_index(
        scores_ptr: cute.Pointer,
        out_scores: cute.Pointer,
        out_indices: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        block = coop.this_block()
        scores = coop.load(block, scores_ptr, items_per_thread=items_per_thread)
        indices = coop.ThreadData(items_per_thread, dtype=cutlass.Int32)
        for item in cutlass.range_constexpr(items_per_thread):
            indices[item] = cutlass.Int32(
                block.rank() * items_per_thread + item
            )
        best_scores, best_indices = coop.topk_max_pairs(
            block,
            scores,
            indices,
            k=5,
            sorted=True,
            tie_break="lowest_index",
        )
        coop.store(block, out_scores, best_scores, valid_items=5)
        coop.store(block, out_indices, best_indices, valid_items=5)

    @cute.jit
    def launch(
        scores_ptr: cute.Pointer,
        out_scores: cute.Pointer,
        out_indices: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        top_scores_lowest_index(
            scores_ptr, out_scores, out_indices, items_per_thread
        ).launch(grid=1, block=64)

    values = (
        (np.arange(64 * items_per_thread, dtype=np.int32) * 5) % 4
    ).astype(np.float32)
    scores_out = np.full_like(values, -99.0)
    indices_out = np.full(len(values), -1, dtype=np.int32)
    with (
        device_array(values) as src,
        device_array(scores_out) as dst_scores,
        device_array(indices_out) as dst_indices,
    ):
        launch(src, dst_scores, dst_indices, items_per_thread)
    ranked = sorted(
        range(len(values)), key=lambda idx: (-float(values[idx]), idx)
    )
    expected_indices = np.array(ranked[:5], dtype=np.int32)
    np.testing.assert_array_equal(indices_out[:5], expected_indices)
    np.testing.assert_array_equal(scores_out[:5], values[expected_indices])
    np.testing.assert_array_equal(scores_out[5:], -99.0)
    np.testing.assert_array_equal(indices_out[5:], -1)


@pytest.mark.parametrize("items_per_thread", [1, 4])
def test_topk_pairs_then_merge_sort_pairs(items_per_thread):
    """Sort selected pairs, as the top-k section of the API reference says."""
    import cutlass
    from cutlass import cute

    import cuda.coop.cutlass as coop

    @cute.kernel
    def largest_in_order(
        source: cute.Pointer,
        largest: cute.Pointer,
        largest_indices: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        block = coop.this_block()
        keys = coop.load(block, source, items_per_thread=items_per_thread)
        indices = coop.ThreadData(items_per_thread)
        for item in cutlass.range_constexpr(items_per_thread):
            indices[item] = cutlass.Int32(
                block.rank() * items_per_thread + item
            )
        chosen, chosen_indices = coop.topk_max_pairs(block, keys, indices, k=7)
        ordered, ordered_indices = coop.merge_sort_pairs(
            block,
            chosen,
            chosen_indices,
            descending=True,
            valid_items=7,
            oob_default=-(1 << 31),
        )
        coop.store(block, largest, ordered, valid_items=7)
        coop.store(block, largest_indices, ordered_indices, valid_items=7)

    @cute.jit
    def launch(
        source: cute.Pointer,
        largest: cute.Pointer,
        largest_indices: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        largest_in_order(
            source, largest, largest_indices, items_per_thread
        ).launch(grid=1, block=64)

    values = (np.arange(64 * items_per_thread, dtype=np.int32) * 13) % 127 - 63
    largest, indices = (np.full_like(values, -101) for _ in range(2))
    with (
        device_array(values) as src,
        device_array(largest) as high,
        device_array(indices) as high_index,
    ):
        launch(src, high, high_index, items_per_thread)
    np.testing.assert_array_equal(largest[:7], np.sort(values)[::-1][:7])
    assert len(np.unique(indices[:7])) == 7
    np.testing.assert_array_equal(values[indices[:7]], largest[:7])
    np.testing.assert_array_equal(largest[7:], -101)
    np.testing.assert_array_equal(indices[7:], -101)
