# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check TopK specialization, scratch contracts, and failed-call cleanup.

Plan tests run on the host without tracing a kernel. They distinguish
full-tile and explicit-prefix wrappers, validate static count ranges, and
check that scratch registration failure restores queued session state
without changing input keys.
"""

from dataclasses import replace
from types import SimpleNamespace

import cutlass
import pytest

import cuda.coop.cutlass as cutlass_coop
from cuda.coop.cutlass._compiler import _rendering, _state, _storage, _types
from cuda.coop.cutlass._lowering import _topk
from cuda.coop.cutlass._planning import (
    LaunchFacts,
    StorageOwnership,
    SynchronizationScope,
    this_block,
    this_warp,
)

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]


def _request(**kwargs):
    options = {
        "group": this_block(),
        "launch": LaunchFacts(exact_block_dim=(64, 1, 1)),
        "key_type": cutlass.Int32,
        "value_type": None,
        "items": 2,
        "selection": "min",
        "k": 17,
        "valid_items": None,
    }
    options.update(kwargs)
    return _topk._CubTopKRequest(_topk._make_topk_plan(**options))


@pytest.mark.parametrize("dtype", tuple(_types.ALL_PROVIDER_TYPES))
@pytest.mark.parametrize("selection", ("min", "max"))
def test_numeric_plans(dtype, selection):
    request = _request(
        key_type=dtype, value_type=cutlass.Float64, selection=selection
    )
    assert request.implementation.struct_name == "BlockTopKCoop"
    assert request.implementation.method_name == f"{selection}_pairs_full"
    assert tuple(result.dtype for result in request.plan.result.values) == (
        dtype,
        cutlass.Float64,
    )


@pytest.mark.parametrize("name", ("k", "valid_items"))
@pytest.mark.parametrize("value", (-1, 129, 1 << 32))
def test_static_count_bounds(name, value):
    with pytest.raises(ValueError, match=r"in \[0, 128\]"):
        _request(**{name: value})


@pytest.mark.parametrize("name", ("k", "valid_items"))
@pytest.mark.parametrize("value", (True, 1.5))
def test_noninteger_counts(name, value):
    with pytest.raises(TypeError, match="integer"):
        _request(**{name: value})


def test_required_k_cannot_be_omitted():
    with pytest.raises(TypeError, match="integer"):
        _request(k=None)


def test_full_prefix_identity():
    """Keep the explicit-prefix wrapper distinct from the full-tile wrapper.

    An explicit prefix selects CUB's partial-tile path even when it equals the
    tile size, so it needs its own method and wrapper symbol. Both requests
    share one BlockTopKCoop helper definition, emitted before the wrappers.
    """

    full, explicit = _request(), _request(valid_items=128)
    assert full.symbol_name != explicit.symbol_name
    assert full.implementation.method_name == "min_keys_full"
    assert explicit.implementation.method_name == "min_keys_partial"
    source = _rendering.render_bundle_source([full, explicit])
    assert source.count("class BlockTopKCoop") == 1
    assert source.index("class BlockTopKCoop") < source.index('extern "C"')
    assert "static_cast<int>(k)" in source


@pytest.mark.parametrize("sharing", ("shared", "exclusive"))
@pytest.mark.parametrize("auto_sync", (False, True))
def test_storage_controls(sharing, auto_sync):
    request = _request(
        temp_storage=cutlass_coop.TempStorage(
            alignment=128, sharing=sharing, auto_sync=auto_sync
        )
    )
    assert request.plan.temp_storage.ownership is StorageOwnership.CALLER
    assert request.plan.temp_storage.requested_alignment == 128
    assert request.plan.synchronization.storage_reuse_barrier is (
        SynchronizationScope.BLOCK if auto_sync else SynchronizationScope.NONE
    )


def test_block_dimensions():
    with pytest.raises(ValueError, match="one-dimensional"):
        _request(launch=LaunchFacts(exact_block_dim=(8, 4, 2)))


def test_warp_specialization_identity():
    group = this_warp().group_by(8)
    base = _request(group=group, items=4, k=7, max_k=8)
    wider = _request(group=group, items=4, k=7, max_k=16)
    other_group = _request(
        group=this_warp().group_by(16), items=4, k=7, max_k=16
    )
    assert (
        len({base.symbol_name, wider.symbol_name, other_group.symbol_name}) == 3
    )
    source = _rendering.render_bundle_source([base, wider, other_group])
    assert "WarpBitonicTopK" in source
    assert "__syncthreads()" not in source


@pytest.mark.parametrize("maximum", (0, 7, 24, True, 16.0))
def test_invalid_warp_max_k(maximum):
    with pytest.raises((TypeError, ValueError), match="max_k"):
        _request(group=this_warp().group_by(8), items=2, k=1, max_k=maximum)


def test_warp_k_must_fit_maximum():
    with pytest.raises(ValueError, match="k"):
        _request(group=this_warp().group_by(8), items=2, k=9, max_k=8)


def test_block_rejects_max_k():
    with pytest.raises((TypeError, ValueError), match="max_k"):
        _request(max_k=32)


def test_result_mismatch():
    request = _request()
    result = replace(
        request.plan.result,
        values=(replace(request.plan.result.values[0], dtype=cutlass.Float64),),
    )
    with pytest.raises(ValueError, match="result dtypes"):
        _topk._CubTopKRequest(replace(request.plan, result=result))


def test_failed_storage_restores_session(monkeypatch):
    """Restore saved session state if deferred scratch registration fails.

    Stubs replace request registration and register-tensor creation, so the
    call reaches scratch registration without tracing a CuTe kernel. The fault
    must restore the exact saved snapshot and leave the input keys unchanged.
    """

    saved, restored = object(), []
    monkeypatch.setattr(_state, "snapshot_active_session_state", lambda: saved)
    monkeypatch.setattr(_state, "restore_active_session_state", restored.append)
    monkeypatch.setattr(_state, "register_request", lambda request: None)
    monkeypatch.setattr(
        _topk, "_make_rmem_tensor", lambda *args: SimpleNamespace()
    )

    def fail(*args, **kwargs):
        raise RuntimeError("TopK scratch emission failed")

    monkeypatch.setattr(_storage, "register_deferred_temp_storage_event", fail)
    keys = cutlass_coop.ThreadData(
        items_per_thread=2, dtype=cutlass.Int32, values=[3, 1]
    )
    with pytest.raises(RuntimeError, match="scratch emission failed"):
        _topk.provider_topk(
            group=this_block(),
            launch=LaunchFacts(exact_block_dim=(64, 1, 1)),
            keys=keys,
            values=None,
            selection="min",
            k=17,
            valid_items=None,
            temp_storage=None,
        )
    assert restored == [saved]
    assert keys.values("topk") == (3, 1)


def test_bundle_requires_only_the_selected_topk_headers():
    block = _request()
    warp = _request(group=this_warp())
    block_headers = {"cub/block/block_topk.cuh"}
    warp_headers = {"cub/warp/warp_bitonic_topk.cuh", "cuda/std/functional"}
    assert set(_rendering.bundle_headers([block])) == block_headers
    assert set(_rendering.bundle_headers([warp])) == warp_headers
    assert (
        set(_rendering.bundle_headers([block, warp]))
        == block_headers | warp_headers
    )
