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
    assert "BlockTopKOrderedCoop" not in source
    assert "#include <cub/block/block_radix_sort.cuh>" not in source
    assert source.index("class BlockTopKCoop") < source.index('extern "C"')
    assert "static_cast<int>(k)" in source


@pytest.mark.parametrize(
    "sorted_flag,tie_break",
    (
        (True, "any"),
        (False, "lowest_index"),
        (True, "lowest_index"),
    ),
)
@pytest.mark.parametrize("selection", ("min", "max"))
def test_ordered_and_tie_break_plans(sorted_flag, tie_break, selection):
    default_req = _request(value_type=cutlass.Int32, selection=selection)
    ordered_req = _request(
        value_type=cutlass.Int32,
        selection=selection,
        sorted=sorted_flag,
        tie_break=tie_break,
    )
    assert ordered_req.implementation.struct_name == "BlockTopKOrderedCoop"
    assert ordered_req.implementation.method_name == f"{selection}_pairs_full"
    assert ordered_req.symbol_name != default_req.symbol_name
    assert (
        ordered_req.scratch_requirement_key
        != default_req.scratch_requirement_key
    )
    source = _rendering.render_bundle_source([default_req, ordered_req])
    assert source.count("class BlockTopKCoop") == 1
    assert source.count("class BlockTopKOrderedCoop") == 1
    assert "#include <cub/block/block_radix_sort.cuh>" in source
    assert "#include <cub/block/block_scan.cuh>" in source
    assert source.index("class BlockTopKOrderedCoop") < source.index(
        'extern "C"'
    )


def test_ordered_variants_have_distinct_identities():
    variants = [
        _request(
            value_type=cutlass.Int32,
            sorted=sorted_flag,
            tie_break=tie_break,
        )
        for sorted_flag in (False, True)
        for tie_break in ("any", "lowest_index")
    ]
    assert len({req.symbol_name for req in variants}) == 4
    assert len({req.scratch_requirement_key for req in variants}) == 4


def test_sorted_tile_size_limit():
    large_launch = LaunchFacts(exact_block_dim=(1024, 1, 1))
    unsorted = _request(launch=large_launch, items=65, sorted=False)
    assert unsorted.implementation.struct_name == "BlockTopKCoop"
    at_limit = _request(
        launch=LaunchFacts(exact_block_dim=(255, 1, 1)),
        items=257,
        sorted=True,
    )
    assert at_limit.implementation.struct_name == "BlockTopKOrderedCoop"
    with pytest.raises(ValueError, match="65535"):
        _request(launch=large_launch, items=65, sorted=True)


@pytest.mark.parametrize(
    "value_type",
    (
        cutlass.Float16,
        cutlass.BFloat16,
        cutlass.Float32,
        cutlass.Float64,
    ),
)
def test_lowest_index_rejects_noninteger_or_missing_values(value_type):
    with pytest.raises(TypeError, match="integer values"):
        _request(value_type=value_type, tie_break="lowest_index")
    with pytest.raises(ValueError, match="requires pairs"):
        _request(value_type=None, tie_break="lowest_index")


def test_invalid_ordering_controls():
    with pytest.raises(TypeError, match="bool"):
        _request(sorted=1)
    with pytest.raises(ValueError, match="tie_break"):
        _request(value_type=cutlass.Int32, tie_break="first")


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


def test_group_and_dimensions():
    with pytest.raises((ValueError, NotImplementedError), match="this_block"):
        _request(group=this_warp())
    with pytest.raises(ValueError, match="one-dimensional"):
        _request(launch=LaunchFacts(exact_block_dim=(8, 4, 2)))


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
