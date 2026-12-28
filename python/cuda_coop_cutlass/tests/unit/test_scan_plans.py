# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check Scan plans, typed seeds, aggregate outputs, and emission rollback.

Block plans use deferred scratch with an exact CUB layout. Warp plans have
their own prefix and synchronization requirements. These tests inspect
those contracts before compilation. They also cover scalar conversion and
the request and scratch records restored after a failed call through
CuTe's foreign-function interface (FFI).
"""

from dataclasses import replace

import cutlass
import numpy as np
import pytest

from cuda.coop.cutlass import TempStorage, ThreadData
from cuda.coop.cutlass._compiler import _rendering, _state, _storage
from cuda.coop.cutlass._compiler._types import ALL_PROVIDER_TYPES
from cuda.coop.cutlass._lowering import _scan
from cuda.coop.cutlass._planning import (
    CxxFunction,
    GroupLoweringTarget,
    LaunchFacts,
    ResultVisibility,
    ScanValueKind,
    StorageOwnership,
    SynchronizationScope,
    this_block,
    this_warp,
)

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]


def _plan(group=None, **options):
    kwargs = {
        "group": this_block() if group is None else group,
        "launch": LaunchFacts(exact_block_dim=(8, 4, 2)),
        "dtype": cutlass.Int32,
        "value_kind": ScanValueKind.SCALAR,
        "items_per_thread": 1,
        "mode": "exclusive",
        "op": "sum",
    }
    kwargs.update(options)
    return _scan._make_group_scan_plan(**kwargs).require_supported()


@pytest.mark.parametrize(
    "algorithm", ("raking", "raking_memoize", "warp_scans")
)
@pytest.mark.parametrize("array", (False, True))
@pytest.mark.parametrize("mode", ("inclusive", "exclusive"))
def test_block_contracts(algorithm, array, mode):
    plan = _plan(
        algorithm=algorithm,
        mode=mode,
        value_kind=ScanValueKind.ARRAY if array else ScanValueKind.SCALAR,
        items_per_thread=3 if array else 1,
        aggregate=True,
    )
    request = _scan._CubScanRequest(
        _scan._with_block_storage(plan, None), "sum", cutlass.Int32, True
    )
    assert plan.target is GroupLoweringTarget.CUB_BLOCK
    assert plan.result.visibility is ResultVisibility.PER_MEMBER
    assert plan.result.has_aggregate
    assert plan.result.primary.items_per_member == (3 if array else 1)
    assert (
        request.plan.temp_storage.ownership is StorageOwnership.IMPLEMENTATION
    )
    assert request.plan.temp_storage.exact_layout_required
    assert request.plan.temp_storage.sharing is None
    assert (
        request.plan.synchronization.storage_reuse_barrier
        is SynchronizationScope.BLOCK
    )
    assert len(_rendering.bundle_scratch_layout_probes([request])) == 1


@pytest.mark.parametrize("width", (1, 2, 4, 8, 16, 32))
@pytest.mark.parametrize("mode", ("inclusive", "exclusive"))
def test_warp_prefix_contracts(width, mode):
    """Check logical-warp prefix bounds and the typed zero for partial sums.

    Every group accepts a prefix count from one through its width. CUB's
    partial exclusive scan needs an explicit seed. Shared planning embeds a
    typed C++ zero, which needs no runtime operand. Warp requests also skip
    deferred block-layout probes.
    """

    plan = _plan(
        this_warp().group_by(width),
        mode=mode,
        valid_items=cutlass.Int32(1),
        aggregate=True,
    )
    request = _scan._CubScanRequest(plan, "sum", cutlass.Int32)
    assert plan.target is GroupLoweringTarget.CUB_WARP
    assert plan.topology.instances == 64 // width
    assert plan.temp_storage.ownership is StorageOwnership.NONE
    assert plan.participation.argument_preconditions[0].minimum == 1
    assert plan.participation.argument_preconditions[0].maximum == width
    assert plan.result.has_aggregate
    assert (
        plan.synchronization.storage_reuse_barrier is SynchronizationScope.NONE
    )
    source = "\n".join(_scan._render_cub_scan(request))
    assert "__shared__" not in source
    assert "__syncwarp" not in source
    assert not _rendering.bundle_scratch_layout_probes([request])
    if mode == "exclusive":
        assert isinstance(request.operation.initial_value, CxxFunction)
        assert request.has_initial_value
        assert not request.has_runtime_initial


@pytest.mark.parametrize("dtype", tuple(ALL_PROVIDER_TYPES))
@pytest.mark.parametrize("op", ("sum", "multiplies", "min", "max"))
def test_request_dtype_profile(dtype, op):
    request = _scan._CubScanRequest(
        _plan(dtype=dtype, op=op, initial_value=1), op, dtype
    )
    assert request.value_type is dtype
    assert request.has_runtime_initial


@pytest.mark.parametrize("sharing", ("shared", "exclusive"))
@pytest.mark.parametrize("auto_sync", (True, False))
def test_descriptor_contract(sharing, auto_sync):
    """Separate caller storage policy from the native CUB scratch layout.

    The descriptor sets capacity, alignment, sharing, and synchronization.
    Different options can change the wrapper symbol while retaining the same
    scratch requirement key, because the CUB storage type is unchanged.
    """

    descriptor = TempStorage(
        8192, alignment=128, sharing=sharing, auto_sync=auto_sync
    )
    plan = _scan._with_block_storage(_plan(), descriptor)
    request = _scan._CubScanRequest(plan, "sum", cutlass.Int32, True)
    assert plan.temp_storage.ownership is StorageOwnership.CALLER
    assert plan.temp_storage.sharing == sharing
    assert plan.temp_storage.requested_size_in_bytes == 8192
    assert plan.temp_storage.requested_alignment == 128
    assert plan.temp_storage.auto_sync is auto_sync
    expected = (
        SynchronizationScope.BLOCK if auto_sync else SynchronizationScope.NONE
    )
    assert plan.synchronization.storage_reuse_barrier is expected
    other = _scan._CubScanRequest(
        _scan._with_block_storage(
            _plan(), TempStorage(auto_sync=not auto_sync)
        ),
        "sum",
        cutlass.Int32,
        True,
    )
    assert request.symbol_name != other.symbol_name
    assert request.scratch_requirement_key == other.scratch_requirement_key


@pytest.mark.parametrize("valid", (0, -1, 9))
def test_prefix_bounds(valid):
    with pytest.raises((ValueError, NotImplementedError), match="valid_items"):
        _plan(this_warp().group_by(8), valid_items=valid)


def test_request_plan_mismatch():
    """Reject inconsistent request or plan data before rendering Scan.

    The request dtype and operator must match the plan. The plan's CUB method
    must also match its own inclusive or exclusive mode. Any mismatch fails
    before a wrapper is rendered for a different operation.
    """

    plan = _plan()
    with pytest.raises(ValueError, match="dtype"):
        _scan._CubScanRequest(plan, "sum", cutlass.Uint32)
    with pytest.raises(ValueError, match="operator"):
        _scan._CubScanRequest(plan, "min", cutlass.Int32)
    with pytest.raises(ValueError, match="method"):
        _scan._CubScanRequest(
            replace(
                plan,
                implementation=replace(
                    plan.implementation, method_name="InclusiveSum"
                ),
            ),
            "sum",
            cutlass.Int32,
        )


@pytest.mark.parametrize("initial", (float("inf"), float("-inf"), float("nan")))
def test_nonfinite_python_seed(initial):
    with pytest.raises(ValueError, match="finite"):
        _scan._typed_value(
            initial, cutlass.Float32, name="initial_value", initial=True
        )


def test_seed_dtype_and_range():
    assert isinstance(
        _scan._typed_value(2, cutlass.Float32, initial=True), cutlass.Float32
    )
    with pytest.raises(TypeError, match="dtype must match"):
        _scan._typed_value(np.float64(2), cutlass.Float32, initial=True)
    with pytest.raises(ValueError, match="not representable"):
        _scan._typed_value(1 << 200, cutlass.Float32, initial=True)


@pytest.mark.parametrize(
    "dtype", tuple(t for t in ALL_PROVIDER_TYPES if t.numpy_dtype is not None)
)
def test_numpy_input_scalar(dtype):
    value = dtype.numpy_dtype(3)
    result = _scan._typed_value(value, dtype)
    assert isinstance(result, dtype)
    assert result.value == 3


def test_ml_dtypes_bfloat16_input_scalar():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    result = _scan._typed_value(ml_dtypes.bfloat16(3), cutlass.BFloat16)
    assert isinstance(result, cutlass.BFloat16)
    assert result.value == 3
    with pytest.raises(TypeError, match="dtype must match"):
        _scan._typed_value(ml_dtypes.bfloat16(3), cutlass.Float16, initial=True)


def test_numpy_payload_dtype_mismatch():
    values = ThreadData(
        items_per_thread=1, dtype=np.int32, values=[np.float32(3)]
    )
    with pytest.raises(TypeError, match="dtype does not match"):
        _scan.provider_scan(
            group=this_block(),
            launch=LaunchFacts(exact_block_dim=(64, 1, 1)),
            value=values,
        )


@pytest.mark.parametrize("block", (False, True))
def test_failed_ffi_rolls_back(block, monkeypatch):
    """Restore request and scratch records after a failed foreign call.

    Both routes register a provider request; only blocks record a deferred
    scratch event. When the CuTe foreign-function (FFI) call fails, the spies
    check that the saved request and scratch snapshot is restored.
    """

    snapshot = object()
    registered, restored, events = [], [], []
    monkeypatch.setattr(
        _state, "snapshot_active_session_state", lambda: snapshot
    )
    monkeypatch.setattr(_state, "register_request", registered.append)
    monkeypatch.setattr(_state, "restore_active_session_state", restored.append)

    def record_storage(descriptor, **kwargs):
        events.append(descriptor)
        return ()

    def fail_ffi(**kwargs):
        raise RuntimeError("scan FFI failed")

    monkeypatch.setattr(
        _storage, "register_deferred_temp_storage_event", record_storage
    )
    monkeypatch.setattr(_scan, "provider_ffi", fail_ffi)
    with pytest.raises(RuntimeError, match="scan FFI failed"):
        _scan.provider_scan(
            group=this_block() if block else this_warp(),
            launch=LaunchFacts(exact_block_dim=(64, 1, 1)),
            value=3,
        )
    assert len(registered) == 1
    assert len(events) == int(block)
    assert restored == [snapshot]


@pytest.mark.parametrize(
    "output",
    (
        object(),
        ThreadData(items_per_thread=2),
        ThreadData(items_per_thread=1, dtype=cutlass.Float32),
    ),
)
def test_aggregate_shape_and_dtype(output):
    with pytest.raises((TypeError, ValueError), match="aggregate_output"):
        _scan._validate_aggregate_output(output, value_type=cutlass.Int32)


@pytest.mark.parametrize("value", (True, np.bool_(True), 1.5))
def test_prefix_type_error(value):
    with pytest.raises(
        TypeError, match=r"cutlass\.scan valid_items must be an integer"
    ):
        _plan(this_warp(), valid_items=value)


def test_host_created_output_in_function_and_scf_region():
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import func, scf
    from cutlass.base_dsl.common import DSLUserCodeError

    from cuda.coop.cutlass._validation import _validate_output_region

    output = ThreadData(1)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            function = func.FuncOp("test", ([], []))
            with ir.InsertionPoint(function.add_entry_block()):
                _validate_output_region(output, name="aggregate_output")
                region = scf.ExecuteRegionOp([]).regions[0]
                with ir.InsertionPoint(region.blocks.append()):
                    with pytest.raises(
                        DSLUserCodeError, match="must be created"
                    ):
                        _validate_output_region(output, name="aggregate_output")
                    scf.YieldOp([])
                func.ReturnOp([])
        assert module.operation.verify()
