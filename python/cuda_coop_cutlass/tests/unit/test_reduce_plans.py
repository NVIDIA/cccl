# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check Reduce provider selection, result ownership, and failure recovery.

Check ownership, scratch, rendered guards and session rollback without a GPU.
"""

import operator

import cutlass
import numpy as np
import pytest

from cuda.coop.cutlass._compiler import _rendering, _state
from cuda.coop.cutlass._compiler._types import (
    ALL_PROVIDER_TYPES,
    INTEGER_VALUE_TYPES,
)
from cuda.coop.cutlass._lowering import _reduce
from cuda.coop.cutlass._operators import (
    normalize_operator,
    validate_operator_dtype,
)
from cuda.coop.cutlass._planning import (
    ArgumentBinding,
    GroupLoweringTarget,
    LaunchFactOrigin,
    LaunchFacts,
    ResultOwnership,
    ResultVisibility,
    StorageOwnership,
    SynchronizationScope,
    this_block,
    this_cluster,
    this_grid,
    this_thread,
    this_warp,
)

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]


def _plan(group=None, **options):
    kwargs = {
        "group": this_block() if group is None else group,
        "launch": LaunchFacts(
            exact_block_dim=(8, 4, 2),
            exact_cluster_dim=(1, 1, 1),
            cluster_launch=False,
            provenance=LaunchFactOrigin(
                "cluster_launch", "test", verified=True
            ),
        ),
        "dtype": cutlass.Int32,
        "value_kind": "scalar",
        "items_per_thread": 1,
        "op": "sum",
    }
    kwargs.update(options)
    return _reduce._make_group_reduce_plan(**kwargs).require_supported()


@pytest.mark.parametrize(
    "group",
    (this_warp(), this_warp().group_by(8), this_block()),
    ids=("warp", "logical", "block"),
)
@pytest.mark.parametrize(
    "op", ("sum", "multiplies", "min", "max", "bit_and", "bit_or", "bit_xor")
)
def test_full_reduce_uses_cub_and_root_owned_results(group, op):
    plan = _plan(group, op=op)
    _reduce._CubReduceRequest(plan, op, cutlass.Int32)
    expected = (
        GroupLoweringTarget.CUB_BLOCK
        if group.kind == "block"
        else GroupLoweringTarget.CUB_WARP
    )
    assert plan.target is expected
    assert plan.temp_storage.ownership is (
        StorageOwnership.IMPLEMENTATION
        if group.kind == "block"
        else StorageOwnership.NONE
    )
    assert plan.result.visibility is ResultVisibility.GROUP_ROOT


@pytest.mark.parametrize(
    "width,count,native",
    (
        (32, ArgumentBinding.omitted(), True),
        (8, ArgumentBinding.omitted(), True),
        (8, ArgumentBinding.runtime(), False),
        (32, ArgumentBinding.static(24), False),
        (24, ArgumentBinding.omitted(), False),
    ),
)
def test_broadcast_plan(width, count, native):
    group = this_warp().group_by(width, exhaustive=False)
    default = _plan(group, valid_items=count)
    plan = _plan(group, valid_items=count, broadcast=True)
    assert default == _plan(group, valid_items=count, broadcast=False)
    assert plan.participation == default.participation
    assert plan.synchronization == default.synchronization
    assert plan.temp_storage == default.temp_storage
    result = plan.result.primary
    assert result.visibility is ResultVisibility.ALL_MEMBERS
    assert result.ownership is ResultOwnership.EACH_MEMBER
    assert result.root_rank is None
    assert result.dtype is cutlass.Int32
    assert result.items_per_member == 1

    root = _reduce._CubReduceRequest(default, "sum", cutlass.Int32)
    all_lanes = _reduce._CubReduceRequest(plan, "sum", cutlass.Int32)
    assert root.symbol_name != all_lanes.symbol_name
    common = {"cuda/functional", "cuda/std/functional"}
    assert set(_rendering.bundle_headers([root])) == common | {
        "cub/warp/warp_reduce.cuh"
    }
    assert set(_rendering.bundle_headers([all_lanes])) == common | set(
        plan.implementation.includes
    )
    assert "warp_reduce_broadcast.cuh" not in _rendering.render_bundle_source(
        [root]
    )
    source = _rendering.render_bundle_source([root, all_lanes])
    assert ("::cub::WarpReduceBroadcast<" in source) is native
    assert ("warp_shuffle_idx" in source) is not native
    assert ("warp_reduce_broadcast.cuh" in source) is native


def test_block_broadcast_unsupported():
    with pytest.raises(NotImplementedError, match="broadcast=True"):
        _plan(this_block(), broadcast=True)


@pytest.mark.parametrize(
    "algorithm", ("raking_commutative_only", "raking", "warp_reductions")
)
def test_block_algorithm_selects_cub(algorithm):
    plan = _plan(
        algorithm=algorithm,
        value_kind="array",
        items_per_thread=2,
    )
    request = _reduce._CubReduceRequest(plan, "sum", cutlass.Int32)
    assert plan.target is GroupLoweringTarget.CUB_BLOCK
    assert plan.result.visibility is ResultVisibility.GROUP_ROOT
    assert (
        plan.synchronization.storage_reuse_barrier is SynchronizationScope.BLOCK
    )
    assert request.items_per_thread == 2
    assert "temp_storage_bytes <= 0" in "\n".join(
        _reduce._render_cub_reduce(request)
    )


@pytest.mark.parametrize("width", (1, 2, 4, 8, 16, 17, 31, 32))
def test_partial_warp_plan(width):
    plan = _plan(
        this_warp().group_by(width, exhaustive=False),
        valid_items=ArgumentBinding.runtime(),
    )
    assert plan.target is GroupLoweringTarget.CUB_WARP
    request = _reduce._CubReduceRequest(plan, "sum", cutlass.Int32)
    assert plan.topology.instances == (64 // 32) * (32 // width)
    source = "\n".join(_reduce._render_cub_reduce(request))
    if width in (17, 31):
        assert _reduce._scratch_layout_probe(request) is not None
        assert f"thread_rank % 32u >= {width}u" in source
        assert "[thread_rank / 32u]" in source
        assert f"__syncwarp({(1 << width) - 1}u)" in source
    else:
        assert _reduce._scratch_layout_probe(request) is None
        assert _reduce._scratch_arguments(request, None) == ((), ())
        assert "temp_storage_smem_addr" not in source
        assert "__syncwarp" not in source
    assert plan.result.visibility is ResultVisibility.GROUP_ROOT
    assert plan.participation.argument_preconditions[0].minimum == 1
    assert plan.participation.argument_preconditions[0].maximum == width


@pytest.mark.parametrize("dtype", tuple(ALL_PROVIDER_TYPES))
def test_builtin_dtype_profile(dtype):
    validate_operator_dtype("sum", dtype)
    if dtype in INTEGER_VALUE_TYPES:
        validate_operator_dtype("bit_xor", dtype)
    else:
        with pytest.raises(TypeError, match="integer dtype"):
            validate_operator_dtype("bit_xor", dtype)
    _reduce._CubReduceRequest(_plan(dtype=dtype), "sum", dtype)


@pytest.mark.parametrize(
    "value, expected",
    (
        (None, "sum"),
        (" PLUS ", "sum"),
        ("BIT-XOR", "bit_xor"),
        (operator.mul, "multiplies"),
    ),
)
def test_operator_aliases(value, expected):
    assert normalize_operator(value) == expected


def test_callback_rejected():
    """Accept operator aliases by identity, not user-defined equality.

    The callable below hashes and compares like ``operator.add`` but subtracts
    its inputs. Treating it as the built-in alias would silently change its
    meaning, so it must be rejected with other unsupported callbacks.
    """

    with pytest.raises(NotImplementedError, match="custom callbacks"):
        normalize_operator(lambda a, b: a + b)

    class OperatorAlias:
        def __hash__(self):
            return hash(operator.add)

        def __eq__(self, other):
            return other is operator.add

        def __call__(self, a, b):
            return a - b

    with pytest.raises(NotImplementedError, match="custom callbacks"):
        normalize_operator(OperatorAlias())


@pytest.mark.parametrize("valid", (0, -1, 65))
def test_static_prefix_range(valid):
    with pytest.raises(ValueError, match="valid_items"):
        _plan(valid_items=ArgumentBinding.static(valid))


def test_request_rejects_mismatched_plan():
    """Reject a provider request that disagrees with its resolved plan.

    The request and plan must agree on scalar type and operator.
    The test changes each field separately and expects rejection before the
    provider renders source or starts compilation.
    """

    plan = _plan()
    with pytest.raises(ValueError, match="dtype"):
        _reduce._CubReduceRequest(plan, "sum", cutlass.Uint32)
    with pytest.raises(ValueError, match="operator"):
        _reduce._CubReduceRequest(plan, "max", cutlass.Int32)


@pytest.mark.parametrize(
    "group",
    (this_thread(), this_block().group_by(2), this_cluster(), this_grid()),
)
def test_unsupported_reduction_group_rejected(group):
    with pytest.raises(NotImplementedError, match="Reduce supports"):
        _plan(
            group,
            launch=LaunchFacts(
                exact_block_dim=(64, 1, 1),
                exact_grid_dim=(2, 1, 1),
                exact_cluster_dim=(1, 1, 1),
                cluster_launch=False,
            ),
        )


def test_runtime_count_guard():
    """Place the runtime range check before the CUB reduction call.

    A dynamic prefix cannot be fully validated on the host. The rendered trap
    must precede the collective so invalid values never enter its overload.
    """

    plan = _plan(valid_items=ArgumentBinding.runtime())
    request = _reduce._CubReduceRequest(plan, "sum", cutlass.Int32)
    source = _rendering.render_bundle_source([request])
    assert 'asm volatile("trap;"' in source
    assert source.index('asm volatile("trap;"') < source.index(
        "implementation_type(storage).Sum"
    )


@pytest.mark.parametrize(
    "value, seed, expected_type",
    [(1.5, 2, cutlass.Float32), (1, np.int32(-3), cutlass.Int32)],
)
def test_thread_sum_seed_operand(monkeypatch, value, seed, expected_type):
    """Different scalar seeds reuse the same CUB wrapper."""
    monkeypatch.setattr(_reduce, "current_kernel_launch_facts", lambda: None)
    monkeypatch.setattr(_state, "snapshot_active_session_state", lambda: None)
    requests = []
    monkeypatch.setattr(_state, "register_request", requests.append)
    monkeypatch.setattr(
        _reduce, "provider_ffi", lambda **kwargs: lambda *args: args[-1]
    )

    for prefix in (seed, -seed):
        result = _reduce.provider_thread_sum(value, initial_value=prefix)
        assert type(result) is expected_type
        assert result.value == prefix

    assert requests[0] == requests[1]
    source = _rendering.render_bundle_source([requests[0]])
    assert (
        "::cub::ThreadReduce(items, ::cuda::std::plus<>{}, initial_value)"
        in source
    )


@pytest.mark.parametrize("thread_sum", (False, True))
def test_failed_ffi_restores_session(monkeypatch, thread_sum):
    """Restore the saved session when reduction FFI emission fails.

    The provider request is already registered when FFI raises. Restoring the
    earlier snapshot keeps the next provider bundle free of failed requests.
    """

    snapshot = object()
    registered, restored = [], []
    monkeypatch.setattr(
        _state, "snapshot_active_session_state", lambda: snapshot
    )
    monkeypatch.setattr(_state, "register_request", registered.append)
    monkeypatch.setattr(_state, "restore_active_session_state", restored.append)

    def fail_ffi(**kwargs):
        raise RuntimeError("reduction FFI failed")

    from cuda.coop.cutlass._compiler import _storage

    monkeypatch.setattr(
        _storage,
        "register_deferred_temp_storage_event",
        lambda *args, **kwargs: (0, 128, 1),
    )
    monkeypatch.setattr(_reduce, "provider_ffi", fail_ffi)
    with pytest.raises(RuntimeError, match="reduction FFI failed"):
        if thread_sum:
            monkeypatch.setattr(
                _reduce, "current_kernel_launch_facts", lambda: None
            )
            _reduce.provider_thread_sum(3, initial_value=2)
        else:
            _reduce.provider_reduce(
                group=this_block(),
                launch=LaunchFacts(exact_block_dim=(64, 1, 1)),
                value=3,
            )
    assert len(registered) == 1
    assert restored == [snapshot]
