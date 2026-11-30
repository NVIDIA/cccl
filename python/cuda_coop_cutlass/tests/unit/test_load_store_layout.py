# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check which static layouts CUB can index from the base pointer."""

from types import SimpleNamespace

import pytest

from cuda.coop.cutlass._lowering._load_store_layout import (
    contiguous_layout_extent,
)

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]


@pytest.mark.parametrize(
    "shape,stride,extent",
    (
        (64, 1, 64),
        ((64,), (1,), 64),
        ((32, 4), (1, 32), 128),
        (((2, 2), 4), ((1, 2), 4), 16),
        ((2, (2, 4)), (1, (2, 4)), 16),
        ((8, 1), (1, 0), 8),
        ((1, 8), (5, 1), 8),
        ((1, 1), (3, 7), 1),
    ),
)
def test_accepts_compact_column_major_layouts(shape, stride, extent):
    """Element k of an accepted layout is k elements past the pointer."""

    value = SimpleNamespace(shape=shape, stride=stride)
    assert contiguous_layout_extent(value) == (extent, None)


@pytest.mark.parametrize(
    "shape,stride",
    (
        ((4, 8), (8, 1)),
        ((2, 2, 2), (4, 2, 1)),
        (((2, 2), 4), ((2, 1), 4)),
        ((2, (2, 4)), (8, (1, 2))),
    ),
)
def test_rejects_permuted_compact_layouts(shape, stride):
    """A permuted layout covers its memory densely in another element order."""

    value = SimpleNamespace(shape=shape, stride=stride)
    extent, reason = contiguous_layout_extent(value)
    assert extent is None
    assert "order other than column-major" in reason
    assert "cute.size(tensor)" in reason
    assert "dtype=tensor.element_type" in reason


@pytest.mark.parametrize(
    "shape,stride,reason",
    (
        ((4, 8), (1, 8), "is not a compact layout"),
        ((4, 8), (2, 8), "is not a compact layout"),
        ((2, 2), (1, 1), "is not a compact layout"),
        ((4,), (0,), "non-positive static stride"),
        ((4,), (-1,), "non-positive static stride"),
        ((4,), (True,), "not statically provable"),
        ((4,), (object(),), "not statically provable"),
        ((0,), (1,), "non-positive static extent"),
        ((4, 4), (1,), "incongruent"),
    ),
)
def test_rejects_other_layouts(shape, stride, reason):
    """Gaps, overlaps and broadcasts get no address-order hint."""

    value = SimpleNamespace(shape=shape, stride=stride)
    extent, message = contiguous_layout_extent(value)
    assert extent is None
    assert reason in message
    assert "column-major" not in message


def test_strides_attribute_takes_precedence():
    """Prefer ``strides`` when an operand exposes both spellings."""

    value = SimpleNamespace(shape=(4, 8), strides=(1, 4), stride=(8, 1))
    assert contiguous_layout_extent(value) == (32, None)


def test_list_trees_match_tuple_trees():
    """Accept list-valued shape and stride trees like tuples."""

    value = SimpleNamespace(shape=[[2, 2], 4], stride=[[1, 2], 4])
    assert contiguous_layout_extent(value) == (16, None)


def test_missing_layout_leaves_extent_unknown():
    """A bare pointer has no layout to check."""

    assert contiguous_layout_extent(SimpleNamespace()) == (None, None)
