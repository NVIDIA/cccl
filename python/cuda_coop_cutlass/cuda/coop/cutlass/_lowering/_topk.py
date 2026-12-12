# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Lower TopK plans to calls into a generated C++ wrapper.

WarpBitonicTopK selects a sorted, striped prefix in registers.
CUB has no public BlockTopK class. A shared ``cub::BlockTopKCoop`` shim wraps
``cub::detail::block_topk``. It has one method for each min/max, keys/pairs,
and full/partial-tile form, and it checks counts before CUB narrows them to
``int``. The wrapper copies input items into local arrays, so CUB can select
in place without changing the caller's payloads. Scratch is deferred: its
shared-memory address and size are filled in later, after a probe measures
the exact C++ ``TempStorage`` size and alignment.
"""

import hashlib
from dataclasses import dataclass, replace
from enum import Enum
from numbers import Integral

import numpy as np

from cuda.coop.cutlass._planning import (
    Algorithm,
    ArgumentBinding,
    BindingKind,
    GroupLoweringPlan,
    GroupLoweringTarget,
    StorageOwnership,
    SynchronizationScope,
    make_group_primitive_call,
    plan_group_primitive,
)
from cuda.coop.cutlass._planning.group.topk import GroupTopKSemantics
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl.typing import Int32, Int64, Uint32
from cutlass.cute.ffi import ffi

from .._compiler import _rendering, _state, _storage, _types
from .._temp_storage import TempStorage
from .._thread_data import ThreadData, _make_rmem_tensor

_SCOPE = "cuda.coop.cutlass"
_HEADERS = (
    "cub/block/block_topk.cuh",
    "cub/warp/warp_bitonic_topk.cuh",
    "cuda/std/functional",
)
_resolve_type = _types.make_provider_type_resolver(
    scope=_SCOPE, root_scope=_SCOPE, namespace="thread_group"
)


def _count_binding(value, name, *, optional=False):
    """Classify a required or optional TopK count.

    Python and NumPy integers are static and stay in the plan. CuTe DSL
    integers are runtime values. Omit only an optional count. Reject Boolean
    and Enum values. Runtime types exclude unsigned 64-bit values so Int64
    carries every accepted count without loss.
    """

    if optional and value is None:
        return ArgumentBinding.omitted()
    if isinstance(value, (bool, np.bool_, Enum)):
        raise TypeError(f"TopK {name} must be an integer, not bool or Enum")
    if isinstance(value, Integral):
        return ArgumentBinding.static(int(value))
    type_specification = _types.TYPE_SPECIFICATIONS.get(
        _types.canonical_dsl_type(value)
    )
    if (
        type_specification is None
        or type_specification.token[0] not in {"i", "u"}
        or type_specification.token == "u64"
    ):
        raise TypeError(
            f"TopK {name} requires a signed integer up to 64 bits "
            "or an unsigned integer up to 32 bits"
        )
    return ArgumentBinding.runtime()


def _make_topk_plan(
    *,
    group,
    launch,
    key_type,
    value_type,
    items,
    selection,
    k,
    valid_items,
    max_k=None,
    temp_storage=None,
):
    """Plan selection and attach scratch controls to block calls.

    Shared planning checks group geometry, tile size, and static
    count bounds. Each count stays static or runtime: static values are
    embedded in the wrapper, runtime values become 64-bit parameters, and an
    omitted ``valid_items`` selects the full-tile method. Scratch must match
    CUB's exact ``TempStorage`` layout. A caller descriptor supplies capacity,
    minimum alignment, sharing, and ``auto_sync``. Without it, the compiler
    allocates scratch and adds a block barrier before reuse.
    """

    operation = GroupTopKSemantics(
        key_dtype=key_type,
        value_dtype=value_type,
        items_per_thread=items,
        selection=selection,
        max_k=max_k,
        k=_count_binding(k, "k"),
        valid_items=_count_binding(valid_items, "valid_items", optional=True),
    )
    plan = plan_group_primitive(
        make_group_primitive_call(
            group,
            operation,
        ),
        launch,
    ).require_supported()
    if plan.target is GroupLoweringTarget.CUB_WARP:
        if temp_storage is not None:
            raise ValueError("TopK temp_storage applies only to block groups")
        return plan
    return replace(
        plan,
        temp_storage=replace(
            plan.temp_storage,
            ownership=StorageOwnership.IMPLEMENTATION
            if temp_storage is None
            else StorageOwnership.CALLER,
            exact_layout_required=True,
            sharing=None if temp_storage is None else temp_storage.sharing,
            requested_size_in_bytes=None
            if temp_storage is None
            else temp_storage.size_in_bytes,
            requested_alignment=None
            if temp_storage is None
            else temp_storage.alignment,
            auto_sync=True if temp_storage is None else temp_storage.auto_sync,
        ),
        synchronization=replace(
            plan.synchronization,
            storage_reuse_barrier=SynchronizationScope.BLOCK
            if temp_storage is None or temp_storage.auto_sync
            else SynchronizationScope.NONE,
        ),
    )


@dataclass(frozen=True, eq=False)
class _CubTopKRequest:
    """Identify a checked TopK wrapper and its scratch requirement.

    The artifact key controls deduplication and symbol identity. Key/value
    types and per-thread result extents must match the planned selection; the
    full-size result allocation does not make its unselected tail valid.
    """

    plan: GroupLoweringPlan
    kind: str = "cub_group_topk"

    def __post_init__(self):
        """Check the selected C++ method, payload types, and scratch policy.

        Match min/max, keys/pairs, and full/partial variants to the plan.
        Check block dimensions or logical warp width, result types and
        extents, and the storage contract for the chosen primitive.
        """

        self.plan.require_supported()
        if (
            self.plan.target
            not in (GroupLoweringTarget.CUB_BLOCK, GroupLoweringTarget.CUB_WARP)
            or not isinstance(self.plan.call.operation, GroupTopKSemantics)
            or not isinstance(self.plan.implementation, Algorithm)
        ):
            raise ValueError("TopK requires a CUB block or warp plan")
        p, specialization = self.operation, self.implementation
        if p.key_dtype not in _types.ALL_PROVIDER_TYPES or (
            p.value_dtype is not None
            and p.value_dtype not in _types.ALL_PROVIDER_TYPES
        ):
            raise TypeError("TopK requires supported numeric dtypes")
        payload = "keys" if p.value_dtype is None else "pairs"
        tile = (
            "full" if p.valid_items.kind is BindingKind.OMITTED else "partial"
        )
        expected_class, expected_method = (
            ("BlockTopKCoop", f"{p.selection}_{payload}_{tile}")
            if self.is_block
            else ("detail::WarpBitonicTopK", "TopK")
        )
        if (specialization.struct_name, specialization.method_name) != (
            expected_class,
            expected_method,
        ):
            raise ValueError("TopK implementation does not match its plan")
        args = specialization.template_arguments
        if (
            args.get("KeyT") is not p.key_dtype
            or args.get("ITEMS_PER_THREAD") != p.items_per_thread
            or args.get("ValueT")
            != (
                p.value_dtype
                if p.value_dtype is not None
                else "::cub::NullType"
            )
        ):
            raise ValueError("TopK template payload does not match its plan")
        expected = (
            (p.key_dtype,)
            if p.value_dtype is None
            else (p.key_dtype, p.value_dtype)
        )
        if (
            self.plan.result is None
            or tuple(item.dtype for item in self.plan.result.values) != expected
        ):
            raise ValueError("TopK result dtypes do not match its plan")
        if any(
            item.items_per_member != p.items_per_thread
            for item in self.plan.result.values
        ):
            raise ValueError("TopK result extent does not match its plan")
        storage, sync = self.plan.temp_storage, self.plan.synchronization
        if not self.is_block:
            if (
                args.get("LOGICAL_WARP_THREADS")
                != self.plan.topology.logical_width
            ):
                raise ValueError("TopK warp width does not match its plan")
            if (
                storage.ownership is not StorageOwnership.NONE
                or sync.storage_reuse_barrier is not SynchronizationScope.NONE
            ):
                raise ValueError("warp TopK requires no shared scratch")
            return
        dimensions = self.plan.participation.exact_block_dim
        if (
            dimensions is None
            or dimensions[1:] != (1, 1)
            or args.get("BLOCK_DIM_X") != dimensions[0]
        ):
            raise ValueError(
                "TopK requires matching one-dimensional block dimensions"
            )
        if (
            storage is None
            or not storage.exact_layout_required
            or storage.instances != 1
            or sync is None
        ):
            raise ValueError("TopK requires one exact block scratch layout")
        if sync.storage_reuse_barrier is not (
            SynchronizationScope.BLOCK
            if storage.auto_sync
            else SynchronizationScope.NONE
        ):
            raise ValueError(
                "TopK scratch synchronization does not match its plan"
            )

    @property
    def operation(self):
        return self.plan.call.operation

    @property
    def implementation(self):
        return self.plan.implementation

    @property
    def is_block(self):
        return self.plan.target is GroupLoweringTarget.CUB_BLOCK

    @property
    def cpp_type(self):
        """Spell the C++ type used by calls and layout probes."""

        values = []
        for name, value in self.implementation.ordered_template_arguments:
            if (
                name in {"KeyT", "ValueT"}
                and value in _types.TYPE_SPECIFICATIONS
            ):
                values.append(_types.TYPE_SPECIFICATIONS[value].cpp_type)
            elif isinstance(value, (int, str)) and not isinstance(value, bool):
                values.append(str(value))
            else:
                raise TypeError(f"Unsupported TopK template argument {name}")
        return f"::cub::{self.implementation.struct_name}<{', '.join(values)}>"

    @property
    def scratch_requirement_key(self):
        """Key layout probes by their CUB storage type."""

        return "cub_topk_storage", self.cpp_type

    @property
    def symbol_name(self):
        """Hash the complete plan identity into a wrapper symbol."""

        digest = hashlib.sha256(
            repr(self.plan.artifact_key).encode()
        ).hexdigest()[:16]
        return f"cuda_coop_cutlass_topk_{digest}"

    def __eq__(self, other):
        return (
            isinstance(other, _CubTopKRequest)
            and self.plan.artifact_key == other.plan.artifact_key
        )

    def __hash__(self):
        return hash(self.plan.artifact_key)


def _warp_call(request, payload_args, k, valid):
    """Check wide counts before converting them to CUB's positive int counts."""

    maximum = request.implementation.template_arguments["MAX_K"]
    tile_size = (
        request.plan.topology.logical_width * request.operation.items_per_thread
    )
    comparator = next(
        p.cpp
        for p in request.implementation.parameters[0]
        if p.name == "compare_op"
    )
    args = [*payload_args, f"{comparator}{{}}", "static_cast<int>(selected)"]
    if request.operation.valid_items.kind is not BindingKind.OMITTED:
        args.append(f"static_cast<int>({valid})")
    return [
        f"  if ({k} < 0 || {k} > {maximum}ll || "
        f"{valid} < 0 || {valid} > {tile_size}ll) {{",
        '    asm volatile("trap;");',
        "  }",
        f"  const long long selected = {k} < {valid} ? {k} : {valid};",
        "  if (selected != 0) {",
        # CUB requires the constructor argument but does not use shared memory.
        "    typename implementation_type::TempStorage storage;",
        f"    implementation_type(storage).TopK({', '.join(args)});",
        "  }",
    ]


def _render_topk(request):
    """Render copied inputs, wide count arguments, and output pointers.

    Embed static counts in the call and pass runtime counts as signed 64-bit
    values. An omitted valid count becomes the tile size. The shared C++ class
    checks bounds before narrowing and skips selection for zero counts.

    Block calls check shared scratch and apply its reuse barrier. Warp calls
    use the CUB register network. Copy each result to its output payload.
    """

    request.__post_init__()
    p = request.operation
    params, inputs, outputs = [], [], []
    payloads = [("keys", p.key_dtype)]
    if p.value_dtype is not None:
        payloads.append(("values", p.value_dtype))
    for name, dtype in payloads:
        cpp = _types.TYPE_SPECIFICATIONS[dtype].cpp_type
        params.extend(f"{cpp} {name}{i}" for i in range(p.items_per_thread))
        inputs.append(
            f"  {cpp} {name}[{p.items_per_thread}] = {{"
            f"{', '.join(f'{name}{i}' for i in range(p.items_per_thread))}"
            "};"
        )
        outputs.extend(
            f"  result_{name}[{i}] = {name}[{i}];"
            for i in range(p.items_per_thread)
        )
    payload_args = [name for name, _ in payloads]
    counts = []
    for name, binding in (("k", p.k), ("valid_items", p.valid_items)):
        if binding.kind is BindingKind.RUNTIME:
            params.append(f"long long {name}")
            counts.append(name)
        else:
            value = (
                p.items_per_thread * request.plan.topology.logical_width
                if binding.kind is BindingKind.OMITTED
                else binding.value
            )
            counts.append(f"{value}ll")
    if request.is_block:
        params.extend(
            (
                "unsigned int storage_address",
                "int storage_bytes",
                "int storage_auto_sync",
            )
        )
    params.extend(
        f"{_types.TYPE_SPECIFICATIONS[dtype].cpp_type}* result_{name}"
        for name, dtype in payloads
    )
    if request.is_block:
        args = ", ".join((*payload_args, *counts))
        call_lines = [
            "  using storage_type = typename implementation_type::TempStorage;",
            (
                "  if (storage_bytes <= 0 || (unsigned long long)storage_bytes "
                "< sizeof(storage_type) ||"
            ),
            "      (storage_address & (alignof(storage_type) - 1u)) != 0u) {",
            '    asm volatile("trap;");',
            "  }",
            "  auto* const generic_address =",
            "      __cvta_shared_to_generic(storage_address);",
            "  auto& storage = "
            "*reinterpret_cast<storage_type*>(generic_address);",
            (
                "  implementation_type(storage)."
                f"{request.implementation.method_name}({args});"
            ),
            "  if (storage_auto_sync != 0) { __syncthreads(); }",
        ]
    else:
        call_lines = _warp_call(request, payload_args, *counts)
    return [
        f"void {request.symbol_name}({', '.join(params)}) {{",
        f"  using implementation_type = {request.cpp_type};",
        *inputs,
        *call_lines,
        *outputs,
        "}",
    ]


def _scratch_probe(request):
    if request.is_block:
        return _rendering.make_scratch_layout_probe(
            request.scratch_requirement_key,
            f"typename {request.cpp_type}::TempStorage",
        )
    return None


_rendering.register_bundle_renderer(
    "cub_group_topk",
    render=_render_topk,
    cccl_headers=tuple((f"#include <{header}>", header) for header in _HEADERS),
    scratch_layout_probe=_scratch_probe,
)


def _typed_item(value, dtype):
    """Convert a verified payload item to its scalar ABI dtype."""

    if isinstance(value, np.generic):
        value = value.item()
    converted = _types.coerce_plain_scalar(
        value, dtype, name="TopK item", scope=_SCOPE, allow_nonfinite=True
    )
    return dtype(value) if converted is _types._NOT_PLAIN_SCALAR else converted


def provider_topk(
    *,
    group,
    launch,
    keys,
    values,
    selection,
    k,
    valid_items,
    temp_storage,
    max_k=None,
):
    """Emit selection with independently typed key and value outputs.

    The TopK entry point calls this during tracing after choosing
    min/max and keys/pairs form. The result allocates as many slots as the
    input so a runtime k can vary without changing the return shape. Only
    items belonging to the selected prefix are defined.

    Resolve initialized payloads, retain static counts in the request, and
    carry runtime counts as Int64. Allocate aligned register outputs and
    register exact deferred scratch before the call. Return fresh ThreadData
    with each input's dtype and extent.

    Restore queued session state on failure. Emitted IR and register
    allocations are outside that rollback.

    Parameters
    ----------
    group : ThreadGroup
        Complete block or physical or logical warp participating in selection.
    launch : LaunchFacts
        Exact compiler-provided dimensions for shared planning.
    keys : ThreadData
        Initialized per-thread keys.
    values : ThreadData or None
        Optional associated values with the same item count as keys.
    selection : str
        Normalized min or max selector.
    k : integer
        Static or runtime selected-item count across the group.
    max_k : integer or None
        Compile-time limit on the number of selected items for a warp.
    valid_items : integer or None
        Input-prefix length across the group. None selects the full tile.
    temp_storage : TempStorage or None
        Optional descriptor for the block's deferred scratch allocation.

    Returns
    -------
    ThreadData or tuple of ThreadData
        Fresh key payload, or key/value payload pair, with input item counts.
    """

    payloads = [keys] if values is None else [keys, values]
    resolved = [
        _types.resolve_thread_data_value_type(
            payload,
            allowed=_types.ALL_PROVIDER_TYPES,
            feature="topk",
            scope=_SCOPE,
            resolve_type=_resolve_type,
        )
        for payload in payloads
    ]
    plan = _make_topk_plan(
        group=group,
        launch=launch,
        key_type=resolved[0][0],
        value_type=None if values is None else resolved[1][0],
        items=keys.items_per_thread,
        selection=selection,
        k=k,
        valid_items=valid_items,
        max_k=max_k,
        temp_storage=temp_storage,
    )
    request = _CubTopKRequest(plan)
    arguments, parameter_types = [], []
    for dtype, items in resolved:
        arguments.extend(_typed_item(item, dtype) for item in items)
        parameter_types.extend([dtype] * len(items))
    for value, binding in (
        (k, request.operation.k),
        (valid_items, request.operation.valid_items),
    ):
        if binding.kind is BindingKind.RUNTIME:
            arguments.append(Int64(value))
            parameter_types.append(Int64)
    tensors = [
        _make_rmem_tensor(payload.items_per_thread, dtype, payload.alignment)
        for payload, (dtype, _) in zip(payloads, resolved)
    ]
    snapshot = _state.snapshot_active_session_state()
    try:
        _state.register_request(request)
        if request.is_block:
            descriptor = (
                TempStorage(auto_sync=True)
                if temp_storage is None
                else temp_storage
            )
            arguments.extend(
                _storage.register_deferred_temp_storage_event(
                    descriptor,
                    primitive_name="topk",
                    requirement_key=request.scratch_requirement_key,
                )
            )
            parameter_types.extend((Uint32, Int32, Int32))
        arguments.extend(tensor.iterator.llvm_ptr for tensor in tensors)
        parameter_types.extend([llvm.PointerType.get(0)] * len(tensors))
        ffi(
            name=request.symbol_name,
            params_types=parameter_types,
            return_type=None,
        )(*arguments)
        results = tuple(
            ThreadData(
                payload.items_per_thread,
                dtype=_types.thread_data_output_dtype(payload, dtype),
                values=[
                    dtype(tensor[i]) for i in range(payload.items_per_thread)
                ],
                alignment=payload.alignment,
            )
            for payload, (dtype, _), tensor in zip(payloads, resolved, tensors)
        )
        return results[0] if values is None else results
    except BaseException:
        _state.restore_active_session_state(snapshot)
        raise
