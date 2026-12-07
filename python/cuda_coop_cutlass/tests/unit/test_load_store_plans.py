# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check how storage policy reaches Load and Store provider requests.

Storage-free algorithms must ignore descriptor options when constructing
their provider. Scratch-using algorithms must pass the selected reuse
barrier policy from the group plan to deferred storage registration.
"""

import pytest
from cutlass import Int32, Int64, Uint64

from cuda.coop.cutlass._compiler import _rendering
from cuda.coop.cutlass._lowering._load_store import _CubLoadStoreRequest
from cuda.coop.cutlass._planning import (
    ArgumentBinding,
    GroupLoadStoreSemantics,
    StorageOwnership,
    SynchronizationScope,
    this_block,
    this_warp,
)
from tests._group_planning import _load_store, _plan

pytestmark = [pytest.mark.unit, pytest.mark.backend_cutlass]


def _request(kind, algorithm, dtype=Int32, group=None, **kwargs):
    return _CubLoadStoreRequest(
        _plan(
            this_block() if group is None else group,
            _load_store(kind, dtype=dtype, algorithm=algorithm, **kwargs),
        ),
        dtype,
    )


@pytest.mark.parametrize(
    "group, width", [(this_block(), 64), (this_warp(), 32)]
)
def test_tile_size_must_fit_cub_indices(group, width):
    with pytest.raises(
        ValueError, match="tile size must fit a signed 32-bit integer"
    ):
        _plan(group, _load_store(items_per_thread=(1 << 31) // width))


@pytest.mark.parametrize("algorithm", ("direct", "striped", "vectorize"))
@pytest.mark.parametrize("kind", ("load", "store"))
def test_storage_free_provider_ignores_descriptor_controls(kind, algorithm):
    implicit = _request(kind, algorithm)
    explicit = _request(
        kind,
        algorithm,
        storage_ownership=StorageOwnership.CALLER,
        storage_sharing="exclusive",
        storage_size_in_bytes=1,
        storage_alignment=64,
        storage_auto_sync=False,
    )
    assert implicit == explicit
    assert implicit.symbol_name == explicit.symbol_name
    source = _rendering.render_bundle_source([implicit])
    assert source == _rendering.render_bundle_source([explicit])
    assert not _rendering.bundle_scratch_layout_probes([explicit])
    for token in ("temp_storage", "TempStorage", "__shared__", "__syncthreads"):
        assert token not in source


@pytest.mark.parametrize(
    "algorithm",
    ("transpose", "warp_transpose", "warp_transpose_timesliced"),
)
@pytest.mark.parametrize("kind", ("load", "store"))
def test_single_item_block_transpose_is_storage_free(kind, algorithm):
    implicit = _request(kind, algorithm, items_per_thread=1)
    explicit = _request(
        kind,
        algorithm,
        items_per_thread=1,
        storage_ownership=StorageOwnership.CALLER,
        storage_sharing="exclusive",
        storage_size_in_bytes=1,
        storage_alignment=64,
        storage_auto_sync=False,
    )
    none_owned = _request(
        kind,
        algorithm,
        items_per_thread=1,
        storage_ownership=StorageOwnership.NONE,
        storage_auto_sync=False,
    )
    assert implicit.plan.temp_storage.ownership is StorageOwnership.NONE
    assert (
        implicit.plan.synchronization.storage_reuse_barrier
        is SynchronizationScope.NONE
    )
    assert implicit == explicit == none_owned
    assert implicit.symbol_name == explicit.symbol_name
    assert implicit.symbol_name == none_owned.symbol_name
    source = _rendering.render_bundle_source([implicit])
    assert source == _rendering.render_bundle_source([explicit])
    assert not _rendering.bundle_scratch_layout_probes([explicit])
    for token in ("temp_storage", "TempStorage", "__shared__", "__syncthreads"):
        assert token not in source


@pytest.mark.parametrize(
    "algorithm",
    ("transpose", "warp_transpose", "warp_transpose_timesliced"),
)
@pytest.mark.parametrize("kind", ("load", "store"))
def test_multi_item_block_transpose_retains_storage(kind, algorithm):
    request = _request(kind, algorithm, items_per_thread=2)
    assert (
        request.plan.temp_storage.ownership is StorageOwnership.IMPLEMENTATION
    )
    assert (
        request.plan.synchronization.storage_reuse_barrier
        is SynchronizationScope.BLOCK
    )
    assert _rendering.bundle_scratch_layout_probes([request])
    with pytest.raises(ValueError, match="storage-free"):
        GroupLoadStoreSemantics(
            kind=kind,
            dtype=Int32,
            items_per_thread=2,
            algorithm=algorithm,
            storage_ownership=StorageOwnership.NONE,
            storage_auto_sync=False,
        )


@pytest.mark.parametrize("group", (this_warp(), this_warp().group_by(8)))
@pytest.mark.parametrize("kind", ("load", "store"))
def test_single_item_warp_transpose_retains_scratch_and_barrier(group, kind):
    request = _request(kind, "transpose", group=group, items_per_thread=1)
    assert (
        request.plan.temp_storage.ownership is StorageOwnership.IMPLEMENTATION
    )
    assert (
        request.plan.synchronization.storage_reuse_barrier
        is SynchronizationScope.WARP
    )
    assert request.uses_scratch
    assert _rendering.bundle_scratch_layout_probes([request])
    unsupported = _plan(
        group,
        _load_store(
            kind,
            dtype=Int32,
            items_per_thread=1,
            algorithm="transpose",
            storage_ownership=StorageOwnership.NONE,
            storage_auto_sync=False,
        ),
    )
    assert unsupported.unsupported is not None


@pytest.mark.parametrize("kind", ("load", "store"))
@pytest.mark.parametrize("sharing", ("shared", "exclusive"))
@pytest.mark.parametrize(
    "options, expected_sync",
    [
        (None, True),
        ({}, False),
        ({"auto_sync": None}, False),
        ({"auto_sync": False}, False),
        ({"auto_sync": True}, True),
    ],
    ids=("implicit", "default", "none", "manual", "automatic"),
)
def test_reuse_barrier_requires_explicit_opt_in(
    monkeypatch, kind, sharing, options, expected_sync
):
    """Pass explicit synchronization policy to storage registration.

    Implicit storage retains automatic reuse barriers. An explicit descriptor
    uses manual synchronization unless ``auto_sync=True``. Check both the
    group plan and the registered descriptor so a correct plan cannot hide
    a lost option at the backend boundary.
    """

    from cuda.coop.cutlass import TempStorage
    from cuda.coop.cutlass._compiler import _storage
    from cuda.coop.cutlass._lowering._load_store import (
        _make_group_load_store_plan,
        _scratch_arguments,
    )
    from cuda.coop.cutlass._planning import (
        GroupLoadStoreKind,
        LaunchFacts,
        SynchronizationScope,
    )

    storage = (
        None if options is None else TempStorage(sharing=sharing, **options)
    )
    plan = _make_group_load_store_plan(
        group=this_block(),
        launch=LaunchFacts((64, 1, 1)),
        kind=GroupLoadStoreKind(kind),
        dtype=Int32,
        items_per_thread=2,
        algorithm="transpose",
        valid_items=ArgumentBinding.omitted(),
        oob_default=ArgumentBinding.omitted(),
        offset=ArgumentBinding.omitted(),
        temp_storage=storage,
    )
    expected = (
        SynchronizationScope.BLOCK
        if expected_sync
        else SynchronizationScope.NONE
    )
    assert plan.temp_storage.auto_sync is expected_sync
    assert plan.synchronization.storage_reuse_barrier is expected
    observed = []

    def register(descriptor, **kwargs):
        observed.append(descriptor.auto_sync)
        return (object(), object(), object())

    monkeypatch.setattr(
        _storage, "register_deferred_temp_storage_event", register
    )
    _scratch_arguments(_CubLoadStoreRequest(plan, Int32), storage)
    assert observed == [expected_sync]


@pytest.mark.parametrize(
    "dtype,value,literal",
    (
        (Int64, -(2**63), "(-9223372036854775807LL - 1LL)"),
        (Uint64, 2**64 - 1, "18446744073709551615ULL"),
    ),
)
def test_64_bit_default_uses_representable_cpp_literal(dtype, value, literal):
    request = _request(
        "load",
        "direct",
        dtype=dtype,
        valid_items=ArgumentBinding.static(1),
        oob_default=ArgumentBinding.static(value),
    )
    assert literal in _rendering.render_bundle_source([request])
