# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check one temp_storage rejection message across block collectives."""

import cutlass
import pytest

import cuda.coop.cutlass as coop

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]


def _data():
    return coop.ThreadData(2, dtype=cutlass.Int32, values=[1, 2])


_CASES = [
    (
        "topk_max_keys",
        lambda bad: coop.topk_max_keys(
            coop.this_block(), _data(), k=1, temp_storage=bad
        ),
    ),
    (
        "topk_min_pairs",
        lambda bad: coop.topk_min_pairs(
            coop.this_block(), _data(), _data(), k=1, temp_storage=bad
        ),
    ),
    (
        "histogram",
        lambda bad: coop.histogram(
            coop.this_block(),
            coop.ThreadData(2, dtype=cutlass.Uint8, values=[1, 2]),
            bins=4,
            bins_per_thread=1,
            temp_storage=bad,
        ),
    ),
    (
        "run_length_decode",
        lambda bad: coop.run_length_decode(
            coop.this_block(),
            _data(),
            _data(),
            decoded_items_per_thread=2,
            temp_storage=bad,
        ),
    ),
    (
        "radix_sort_keys",
        lambda bad: coop.radix_sort_keys(
            coop.this_block(), _data(), temp_storage=bad
        ),
    ),
    (
        "adjacent_difference",
        lambda bad: coop.adjacent_difference(
            coop.this_block(), _data(), temp_storage=bad
        ),
    ),
]


@pytest.mark.parametrize("operation,call", _CASES, ids=[c[0] for c in _CASES])
@pytest.mark.parametrize("bad", [object(), 1, "storage"])
def test_temp_storage_message(operation, call, bad):
    with pytest.raises(
        TypeError,
        match=rf"cuda\.coop\.cutlass\.{operation} temp_storage must be "
        r"TempStorage$",
    ):
        call(bad)
