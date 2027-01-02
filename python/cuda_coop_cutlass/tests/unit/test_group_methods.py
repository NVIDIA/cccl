# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Resolve group queries from launch evidence and check emission rollback.

Injected launch facts separate hierarchy rules from kernel tracing. The
cases distinguish dimensions from verified cluster-launch mode and keep
metadata-only queries free of storage or synchronization. A failed FFI
emission must restore the active provider session.
"""

from types import SimpleNamespace

import cutlass
import numpy as np
import pytest

import cuda.coop.cutlass as coop
from cuda.coop.cutlass import (
    this_block,
    this_cluster,
    this_grid,
    this_thread,
    this_warp,
)
from cuda.coop.cutlass._compiler import _rendering
from cuda.coop.cutlass._compiler._launch import launch_facts_from_cutlass_api
from cuda.coop.cutlass._lowering import _thread_group as lowering
from cuda.coop.cutlass._planning import LaunchFacts, ThreadHierarchy

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]


def _facts(monkeypatch, **values):
    """Convert a small compiler-API stand-in into the current launch facts.

    The real CUTLASS conversion validates each supplied shape, leaves missing
    fields unknown, and marks supplied fields as verified compiler evidence.
    No active CUTLASS trace is needed.
    """

    facts = launch_facts_from_cutlass_api(SimpleNamespace(**values))
    monkeypatch.setattr(lowering, "current_kernel_launch_facts", lambda: facts)
    return facts


@pytest.mark.parametrize("op", ("rank", "count", "is_member"))
def test_mapped_metadata_has_no_storage(monkeypatch, op):
    _facts(monkeypatch, exact_block_dim=(8, 4, 3))
    group = lowering._resolve_method_group(
        this_block().group_by(2, exhaustive=False), op
    )
    request = lowering._NativeGroupRequest(
        group, op, result_type=cutlass.Uint32
    )
    source = _rendering.render_bundle_source([request])
    assert "__shared__" not in source
    assert "barriers_storage" not in source
    assert "__syncthreads" not in source
    assert "group.sync" not in source
    assert not _rendering.bundle_scratch_layout_probes([request])


@pytest.mark.parametrize("op", ("rank", "count", "is_member", "sync"))
def test_thread_needs_no_block(monkeypatch, op):
    _facts(monkeypatch)
    assert lowering._resolve_method_group(this_thread(), op).kind == "thread"


@pytest.mark.parametrize("block", ((16, 1, 1), (24, 1, 1), (48, 1, 1)))
def test_warp_needs_complete_partition(monkeypatch, block):
    _facts(monkeypatch, exact_block_dim=block)
    with pytest.raises(NotImplementedError, match="complete"):
        lowering._resolve_method_group(this_warp(), "rank")


def test_block_query_allows_partial_warp(monkeypatch):
    _facts(monkeypatch, exact_block_dim=(48, 1, 1))
    group = lowering._resolve_method_group(this_block(), "count", "warp")
    assert group.hierarchy.block_thread_count == 48


@pytest.mark.parametrize("constructor", (this_cluster, this_grid))
def test_cluster_mode_must_be_verified(monkeypatch, constructor):
    """Require verified launch mode before resolving cluster or grid metadata.

    Exact dimensions alone do not establish how blocks were launched. These
    facts deliberately omit verified provenance, so hierarchy resolution must
    reject them even though their dimensions look complete.
    """

    facts = LaunchFacts(
        exact_block_dim=(64, 1, 1),
        exact_grid_dim=(2, 1, 1),
        exact_cluster_dim=(1, 1, 1),
        cluster_launch=False,
    )
    monkeypatch.setattr(lowering, "current_kernel_launch_facts", lambda: facts)
    with pytest.raises(NotImplementedError, match="verified"):
        lowering._resolve_method_group(constructor(), "count")


def test_grid_counts_clusters(monkeypatch):
    """Convert a compiler grid of blocks into a hierarchy grid of clusters.

    Dividing each grid dimension by the matching cluster dimension yields the
    cluster count. The hierarchy must keep the cluster shape, counted in
    blocks, as a separate value.
    """

    _facts(
        monkeypatch,
        exact_block_dim=(8, 4, 2),
        exact_grid_dim=(4, 6, 2),
        exact_cluster_dim=(2, 3, 1),
        cluster_launch=True,
    )
    group = lowering._resolve_method_group(this_grid(), "count")
    assert group.hierarchy.grid_dim == (2, 2, 2)
    assert group.hierarchy.cluster_dim == (2, 3, 1)


def test_noncluster_unit_inference(monkeypatch):
    _facts(
        monkeypatch,
        exact_block_dim=(32, 1, 1),
        exact_grid_dim=(2, 1, 1),
        cluster_launch=False,
    )
    group = lowering._resolve_method_group(this_cluster(), "count")
    assert group.hierarchy.cluster_dim == (1, 1, 1)


def test_grid_requires_divisibility(monkeypatch):
    _facts(
        monkeypatch,
        exact_block_dim=(32, 1, 1),
        exact_grid_dim=(3, 1, 1),
        exact_cluster_dim=(2, 1, 1),
        cluster_launch=True,
    )
    with pytest.raises(NotImplementedError, match="divisible"):
        lowering._resolve_method_group(this_grid(), "count")


def test_query_defaults():
    assert (
        lowering._result_type(this_thread(), "thread", None) is cutlass.Uint32
    )
    assert lowering._result_type(this_block(), "thread", None) is cutlass.Uint32
    assert lowering._result_type(this_block(), "grid", None) is cutlass.Uint64
    assert lowering._result_type(this_grid(), "thread", None) is cutlass.Uint64


@pytest.mark.parametrize("op", ("rank", "count"))
@pytest.mark.parametrize("dtype", (None, int, np.uint16, cutlass.Int64))
def test_explicit_queries_reuse_requests(monkeypatch, op, dtype):
    """Compare the actual requests, including the resolved group and dtype."""
    _facts(
        monkeypatch,
        exact_block_dim=(128, 1, 1),
        exact_grid_dim=(2, 1, 1),
        cluster_launch=False,
    )
    monkeypatch.setattr(lowering, "_emit", lambda request, dtype: request)
    block = this_block()
    warp = this_warp()
    lanes = warp.group_by(8)
    pairs = block.group_by(2)

    def query(unit, scope):
        if dtype is None:
            return getattr(unit, op)(scope)
        return getattr(unit, op + "_as")(dtype, scope)

    assert query(coop.gpu_thread, lanes) == query(lanes, "thread")
    assert query(coop.warp, block) == query(block, "warp")
    assert query(coop.warp, coop.block) == query(block, "warp")
    assert query(lanes, warp) == query(lanes, "warp")
    assert query(lanes, coop.warp) == query(lanes, "warp")
    assert query(coop.warp, pairs) == query(pairs, "warp")
    assert query(pairs, block) == query(pairs, "block")
    assert query(block, coop.grid) == query(block, "grid")
    assert query(coop.block, coop.grid) == query(this_grid(), "block")
    assert query(coop.cluster, this_grid()) == query(this_grid(), "cluster")
    assert query(coop.grid, this_grid()) == query(this_grid(), "grid")


@pytest.mark.parametrize("op", ("rank", "count"))
def test_explicit_queries_reject_reversed_scopes(op):
    block = this_block()
    lanes = this_warp().group_by(8)
    pairs = block.group_by(2)
    for unit, scope in (
        (coop.block, coop.warp),
        (coop.block, this_warp()),
        (block, coop.warp),
        (coop.warp, lanes),
        (coop.block, pairs),
    ):
        with pytest.raises(ValueError, match="cannot query"):
            getattr(unit, op)(scope)
    for scope in (this_warp(), block):
        with pytest.raises(ValueError, match="physical group requires"):
            getattr(this_warp(), op)(scope)
    for scope in (block, coop.block, coop.gpu_thread, lanes):
        with pytest.raises(ValueError, match="immediate parent"):
            getattr(lanes, op + "_as")(int, scope)
    with pytest.raises(TypeError, match="hierarchy level or ThreadGroup"):
        getattr(coop.warp, op)("block")


def test_query_registration_rolls_back(monkeypatch):
    """Remove a registered query if its FFI call cannot be emitted.

    The snapshot precedes registration. The failure stub then forces rollback,
    so a later compilation cannot inherit a request from an abandoned trace.
    """

    events = []
    sentinel = object()
    monkeypatch.setattr(
        lowering._state, "snapshot_active_session_state", lambda: sentinel
    )
    monkeypatch.setattr(lowering._state, "register_request", events.append)

    def restore(snapshot):
        assert snapshot is sentinel
        events.clear()

    monkeypatch.setattr(
        lowering._state, "restore_active_session_state", restore
    )

    def failure(**kwargs):
        raise ValueError("bad ffi")

    monkeypatch.setattr(lowering, "provider_ffi", failure)
    request = lowering._NativeGroupRequest(
        this_thread(), "rank", result_type=cutlass.Uint32
    )
    with pytest.raises(ValueError, match="bad ffi"):
        lowering._emit(request, cutlass.Uint32)
    assert not events


@pytest.mark.parametrize("selector", [1, np.uint32(5), "uint32"])
def test_query_dtype_rejects_values(selector):
    """rank_as and count_as accept a dtype selector, never a numeric value."""

    with pytest.raises(TypeError, match="query dtype must be"):
        lowering._result_type(this_block(), "thread", selector)


def test_hierarchy_dimension_must_fit_cuda_index_type():
    hierarchy = ThreadHierarchy._resolved(block_dim=1, grid_dim=(1 << 32) - 1)
    assert hierarchy.grid_dim == ((1 << 32) - 1, 1, 1)
    with pytest.raises(
        ValueError, match="grid dimensions must fit an unsigned 32-bit integer"
    ):
        ThreadHierarchy._resolved(block_dim=1, grid_dim=1 << 32)
