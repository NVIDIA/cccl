# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run the striped bitonic pair sort from the API reference."""

import numpy as np
import pytest

from tests.runtime_support import device_array

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


def test_striped_pair_sort_example():
    # cutlass-bitonic-sort-example-begin
    from cutlass import cute

    import cuda.coop.cutlass as coop

    @cute.kernel
    def sort_rows(
        scores: cute.Pointer,
        ids: cute.Pointer,
        sorted_scores: cute.Pointer,
        sorted_ids: cute.Pointer,
    ):
        lanes = coop.this_warp().group_by(16)
        keys = coop.load(lanes, scores, items_per_thread=2, algorithm="striped")
        values = coop.load(lanes, ids, items_per_thread=2, algorithm="striped")
        ordered, winners = coop.bitonic_sort_pairs(
            lanes, keys, values, descending=True
        )
        coop.store(lanes, sorted_scores, ordered, algorithm="striped")
        coop.store(lanes, sorted_ids, winners, algorithm="striped")

    @cute.jit
    def launch(
        scores: cute.Pointer,
        ids: cute.Pointer,
        sorted_scores: cute.Pointer,
        sorted_ids: cute.Pointer,
    ):
        sort_rows(scores, ids, sorted_scores, sorted_ids).launch(
            grid=1, block=32
        )

    # cutlass-bitonic-sort-example-end
    ids = np.arange(64, dtype=np.int32)
    scores = (ids * 13) % 37
    ordered = np.full_like(scores, -1)
    sorted_ids = np.full_like(ids, -1)
    with (
        device_array(scores) as src,
        device_array(ids) as payload,
        device_array(ordered) as dst,
        device_array(sorted_ids) as assoc,
    ):
        launch(src, payload, dst, assoc)
    expected = np.argsort(-scores.reshape(2, 32), axis=1)
    expected += np.arange(2)[:, None] * 32
    np.testing.assert_array_equal(sorted_ids, expected.ravel())
    np.testing.assert_array_equal(ordered, scores[sorted_ids])
