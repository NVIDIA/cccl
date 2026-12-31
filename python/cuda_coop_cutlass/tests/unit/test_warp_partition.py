# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check static whole-warp partitions before device code generation."""

from dataclasses import replace

import cutlass
import pytest

import cuda.coop.cutlass as coop
from cuda.coop.cutlass._lowering import _thread_group as lowering
from cuda.coop.cutlass._planning import LaunchFacts

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]


@pytest.mark.parametrize("counts", [(), (1, 0, 3), (-1, 2)])
def test_empty_or_nonpositive(counts):
    with pytest.raises(ValueError, match="group_as"):
        coop.this_block().group_as(*counts)


@pytest.mark.parametrize("count", [True, 1.0, "3", cutlass.Int32(3)])
def test_nonstatic_integer(count):
    with pytest.raises(TypeError, match="static integer"):
        coop.this_block().group_as(1, count)


@pytest.mark.parametrize(
    "parent", [coop.this_warp(), coop.this_block().group_by(1)]
)
def test_requires_physical_block(parent):
    with pytest.raises(NotImplementedError, match="physical block"):
        parent.group_as(1, 1, 3)


def test_partition_requires_group_as():
    block = coop.this_block()
    with pytest.raises(TypeError, match="group_as"):
        coop.WarpPartition()
    with pytest.raises(TypeError, match="group_as"):
        coop.WarpPartition(block, (1, -1, 5))
    with pytest.raises(TypeError, match="group_as"):
        coop.WarpPartition(block, (1, 1, 3), 2, 3)
    with pytest.raises(TypeError, match="group_as"):
        replace(block.group_as(1, 1, 3), static_group_rank=2)


def test_query_and_dispatch_only():
    groups = coop.this_block().group_as(1, 1, 3)
    assert groups.warp_counts == (1, 1, 3)
    assert groups.static_group_rank is None
    assert groups.static_unit_count is None
    assert not hasattr(groups, "sync")
    assert not hasattr(groups, "sync_aligned")
    with pytest.raises(TypeError, match="must be a ThreadGroup"):
        coop.sum(groups, cutlass.Int32(1))
    with pytest.raises(NotImplementedError, match="stop at the block"):
        groups.rank("grid")
    with pytest.raises(ValueError, match="policy"):
        groups.dispatch("thread", lambda view: None)


@pytest.mark.parametrize("threads", [128, 159, 161, 192])
def test_exact_coverage(monkeypatch, threads):
    facts = LaunchFacts(exact_block_dim=(threads, 1, 1))
    monkeypatch.setattr(lowering, "current_kernel_launch_facts", lambda: facts)
    groups = coop.this_block().group_as(1, 1, 3)
    with pytest.raises(ValueError, match="exactly 160 block threads"):
        groups.count("block")
    with pytest.raises(ValueError, match="exactly 160 block threads"):
        groups.dispatch("unit_count", lambda view: None)


def test_single_group_coverage_error(monkeypatch):
    facts = LaunchFacts(exact_block_dim=(64, 1, 1))
    monkeypatch.setattr(lowering, "current_kernel_launch_facts", lambda: facts)
    with pytest.raises(ValueError, match=r"group_as\(1\) requires exactly 32"):
        coop.this_block().group_as(1).count()


def test_launch_bound_is_insufficient(monkeypatch):
    facts = LaunchFacts(max_block_dim=(160, 1, 1))
    monkeypatch.setattr(lowering, "current_kernel_launch_facts", lambda: facts)
    with pytest.raises(NotImplementedError, match="exact block dimensions"):
        coop.this_block().group_as(1, 1, 3).rank()
