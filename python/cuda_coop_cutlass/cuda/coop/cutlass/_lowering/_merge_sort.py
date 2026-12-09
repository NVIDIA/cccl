# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Generate CUB Merge Sort wrappers and call them from CuTe tracing.

The trace calls generated C++ functions through the foreign function
interface. Wrappers receive keys and optional values by value, sort local
copies, and write fresh register results without changing the caller's
inputs. Only built-in less or greater ordering is supported. Shared plans
select the block or warp CUB class, keys or pairs, and full or partial tiles.

Block scratch allocation waits for a C++ probe to report the exact size and
alignment of CUB's TempStorage. Tracing emits placeholder address and size
values, which storage materialization replaces after allocation. Warp
wrappers declare shared arrays with one scratch slice per logical warp.
"""

import hashlib
from dataclasses import dataclass, replace

from cuda.coop.cutlass._planning import (
    Algorithm,
    BindingKind,
    CxxOperator,
    Dependency,
    GroupLoweringPlan,
    GroupLoweringTarget,
    GroupMergeSortSemantics,
    StorageOwnership,
    SynchronizationScope,
    make_block_merge_sort_semantics,
    make_group_primitive_call,
    plan_group_primitive,
)
from cutlass.base_dsl.typing import Int64

from .._compiler import _rendering
from .._compiler._types import ALL_PROVIDER_TYPES, TYPE_SPECIFICATIONS
from .._temp_storage import TempStorage
from . import _sort

_LESS = "::cuda::std::less<KeyT>"
_GREATER = "::cuda::std::greater<KeyT>"


def _make_merge_sort_plan(
    *,
    group,
    launch,
    key_type,
    value_type,
    items_per_thread,
    descending,
    valid_items,
    temp_storage=None,
):
    """Plan built-in ordering and attach the block scratch policy.

    Choose the built-in less or greater comparator and keep the count binding.
    Zero placeholders select the partial-tile specialization; the actual count
    and sentinel travel separately. Shared planning checks group shape and
    static counts. For blocks, require an exact scratch layout and honor
    explicit sharing, size, alignment, and synchronization controls.
    """

    if not isinstance(descending, bool):
        raise TypeError("Merge Sort descending must be a compile-time bool")
    valid = _sort.valid_binding(valid_items, feature="Merge Sort")
    partial = valid.kind is not BindingKind.OMITTED
    primitive = make_block_merge_sort_semantics(
        key_dtype=key_type,
        value_dtype=value_type,
        items_per_thread=items_per_thread,
        compare_operator=CxxOperator(
            _GREATER if descending else _LESS, Dependency("KeyT"), "compare_op"
        ),
        valid_items=0 if partial else None,
        oob_default=0 if partial else None,
    )
    plan = plan_group_primitive(
        make_group_primitive_call(
            group, GroupMergeSortSemantics(primitive, valid)
        ),
        launch,
    ).require_supported()
    if (
        temp_storage is not None
        and plan.target is not GroupLoweringTarget.CUB_BLOCK
    ):
        raise ValueError("Merge Sort temp_storage applies only to block groups")
    if temp_storage is not None and not isinstance(temp_storage, TempStorage):
        raise TypeError("Merge Sort temp_storage must be CUTLASS TempStorage")
    if plan.target is GroupLoweringTarget.CUB_BLOCK:
        plan = replace(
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
                auto_sync=True
                if temp_storage is None
                else temp_storage.auto_sync,
            ),
            synchronization=replace(
                plan.synchronization,
                storage_reuse_barrier=SynchronizationScope.BLOCK
                if temp_storage is None or temp_storage.auto_sync
                else SynchronizationScope.NONE,
            ),
        )
    return plan


@dataclass(frozen=True, eq=False)
class _CubMergeSortRequest:
    """Identify one validated sort wrapper and its scratch requirements.

    The plan artifact key controls request equality and symbol identity. Key
    and value dtypes remain independent; result contracts must agree with both
    types and the per-thread extent.
    """

    plan: GroupLoweringPlan
    kind: str = "cub_group_merge_sort"

    def __post_init__(self):
        """Check the CUB specialization against payload and result contracts.

        Require built-in ordering, the correct full or checked partial-tile
        class, matching template arguments, and exact block dimensions or
        logical warp width. Block scratch must request an exact C++ layout.
        """

        self.plan.require_supported()
        if self.plan.target not in {
            GroupLoweringTarget.CUB_BLOCK,
            GroupLoweringTarget.CUB_WARP,
        }:
            raise ValueError("Merge Sort requires a CUB block or warp plan")
        if not isinstance(self.plan.call.operation, GroupMergeSortSemantics):
            raise TypeError(
                "Merge Sort request requires shared Merge Sort semantics"
            )
        if not isinstance(self.plan.implementation, Algorithm):
            raise TypeError("Merge Sort request requires an Algorithm")
        if self.key_type not in ALL_PROVIDER_TYPES or (
            self.value_type is not None
            and self.value_type not in ALL_PROVIDER_TYPES
        ):
            raise TypeError("Merge Sort requires supported numeric dtypes")
        comparator = self.operation.primitive.compare_operator
        if not isinstance(comparator, CxxOperator) or comparator.cpp not in {
            _LESS,
            _GREATER,
        }:
            raise TypeError("Merge Sort supports built-in ordering only")
        expected = "BlockMergeSort" if self.is_block else "WarpMergeSort"
        if self.partial:
            expected = "CudaCoop" + expected
        if (
            self.implementation.struct_name != expected
            or self.implementation.method_name != "Sort"
        ):
            raise ValueError(
                "Merge Sort implementation does not match its plan"
            )
        arguments = self.implementation.template_arguments
        if (
            arguments.get("KeyT") is not self.key_type
            or arguments.get("ITEMS_PER_THREAD") != self.items
        ):
            raise ValueError(
                "Merge Sort template payload does not match its plan"
            )
        if arguments.get("ValueT") != (
            self.value_type if self.value_type else "::cub::NullType"
        ):
            raise ValueError("Merge Sort value dtype does not match its plan")
        dimensions = self.plan.participation.exact_block_dim
        if self.is_block:
            if (
                tuple(arguments.get(f"BLOCK_DIM_{axis}") for axis in "XYZ")
                != dimensions
            ):
                raise ValueError(
                    "Merge Sort block dimensions do not match its plan"
                )
            if not self.plan.temp_storage.exact_layout_required:
                raise ValueError(
                    "Block Merge Sort requires exact scratch layout"
                )
        elif (
            arguments.get("VIRTUAL_WARP_THREADS")
            != self.plan.resolved_group.static_size
        ):
            raise ValueError("Merge Sort warp width does not match its plan")
        expected_dtypes = (
            (self.key_type,)
            if self.value_type is None
            else (self.key_type, self.value_type)
        )
        result = self.plan.result
        if (
            result is None
            or tuple(item.dtype for item in result.values) != expected_dtypes
        ):
            raise ValueError("Merge Sort result dtypes do not match its plan")
        if any(item.items_per_member != self.items for item in result.values):
            raise ValueError("Merge Sort result extents do not match its plan")

    @property
    def operation(self):
        return self.plan.call.operation

    @property
    def implementation(self):
        return self.plan.implementation

    @property
    def key_type(self):
        return self.operation.primitive.key_dtype

    @property
    def value_type(self):
        return self.operation.primitive.value_dtype

    @property
    def items(self):
        return self.operation.primitive.items_per_thread

    @property
    def partial(self):
        return self.operation.primitive.has_partial_tile

    @property
    def is_block(self):
        return self.plan.target is GroupLoweringTarget.CUB_BLOCK

    @property
    def cpp_type(self):
        """Spell the C++ type used by calls and layout probes."""

        return _sort.cpp_type(self.implementation)

    @property
    def scratch_requirement_key(self):
        """Key layout probes by their CUB storage type."""

        return "cub_merge_sort_storage", self.cpp_type

    @property
    def symbol_name(self):
        """Hash the complete plan identity into a wrapper symbol."""

        digest = hashlib.sha256(
            repr(self.plan.artifact_key).encode()
        ).hexdigest()[:16]
        return f"cuda_coop_cutlass_merge_sort_{digest}"

    def __eq__(self, other):
        return (
            isinstance(other, _CubMergeSortRequest)
            and self.plan.artifact_key == other.plan.artifact_key
        )

    def __hash__(self):
        return hash(self.plan.artifact_key)


def _render_merge_sort(request):
    """Render copied key/value arrays, scratch checks, and result writes.

    The ABI passes all keys, then optional values. Partial tiles add a runtime
    count when needed and always add the key sentinel. Block calls then pass
    scratch address, byte count, and synchronization control. Result pointers
    come last. Checked partial-tile classes trap on an out-of-range count,
    then narrow it to int for CUB.

    Blocks check scratch size and alignment before use; warp groups use
    separate static slices. After sorting the local copies, blocks call
    ``__syncthreads()`` only when ``auto_sync`` is set. Warps always call
    ``__syncwarp()`` with their logical group's lane mask. Results are then
    copied to the output pointers. Only the valid prefix is defined for a
    partial tile.
    """

    request.__post_init__()
    key_cpp = TYPE_SPECIFICATIONS[request.key_type].cpp_type
    names = [("keys", request.key_type)]
    if request.value_type is not None:
        names.append(("values", request.value_type))
    params, inputs, outputs = _sort.render_payloads(names, request.items)
    args = [name for name, _ in names]
    args.append(request.operation.primitive.compare_operator.cpp + "{}")
    if request.partial:
        if request.operation.valid_items.kind is BindingKind.RUNTIME:
            params.append("long long valid_items")
            args.append("valid_items")
        else:
            args.append(f"{request.operation.valid_items.value}ll")
        params.append(f"{key_cpp} oob_default")
        args.append("oob_default")
    if request.is_block:
        params.extend(
            (
                "unsigned int storage_address",
                "int storage_bytes",
                "int storage_auto_sync",
            )
        )
        storage_lines = [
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
            (
                "  auto& storage = "
                "*reinterpret_cast<storage_type*>(generic_address);"
            ),
        ]
        barrier = ["  if (storage_auto_sync != 0) { __syncthreads(); }"]
    else:
        x, y, z = request.plan.participation.exact_block_dim
        width = request.plan.resolved_group.static_size
        storage_lines = [
            (
                "  __shared__ typename implementation_type::TempStorage "
                f"scratch[{x * y * z // width}];"
            ),
            (
                "  unsigned int tid = threadIdx.x + blockDim.x * "
                "(threadIdx.y + blockDim.y * threadIdx.z);"
            ),
            f"  auto& storage = scratch[tid / {width}u];",
        ]
        mask = (
            "0xffffffffu"
            if width == 32
            else f"{(1 << width) - 1}u << (tid % 32u / {width}u * {width}u)"
        )
        barrier = [f"  __syncwarp({mask});"]
    params.extend(
        f"{TYPE_SPECIFICATIONS[dtype].cpp_type}* result_{name}"
        for name, dtype in names
    )
    return [
        f"void {request.symbol_name}({', '.join(params)}) {{",
        f"  using KeyT = {key_cpp};",
        f"  using implementation_type = {request.cpp_type};",
        *storage_lines,
        *inputs,
        f"  implementation_type(storage).Sort({', '.join(args)});",
        *barrier,
        *outputs,
        "}",
    ]


def _scratch_probe(request):
    """Request the exact block scratch size and alignment from C++.

    Warp wrappers declare their own scratch arrays, so they need no deferred
    allocation or external layout probe.
    """

    if not request.is_block:
        return None
    return _rendering.make_scratch_layout_probe(
        request.scratch_requirement_key,
        f"typename {request.cpp_type}::TempStorage",
    )


_rendering.register_bundle_renderer(
    "cub_group_merge_sort",
    render=_render_merge_sort,
    include_lines=(
        "#include <cub/block/block_merge_sort.cuh>",
        "#include <cub/warp/warp_merge_sort.cuh>",
        "#include <cuda/std/functional>",
    ),
    cccl_headers=(
        (
            "#include <cub/block/block_merge_sort.cuh>",
            "cub/block/block_merge_sort.cuh",
        ),
        (
            "#include <cub/warp/warp_merge_sort.cuh>",
            "cub/warp/warp_merge_sort.cuh",
        ),
    ),
    scratch_layout_probe=_scratch_probe,
)


def provider_merge_sort(
    *,
    group,
    launch,
    keys,
    values,
    descending,
    valid_items,
    oob_default,
    temp_storage,
):
    """Emit one input-preserving sort with independently typed results.

    Resolve initialized payloads, bind ordering and count, and copy scalar ABI
    arguments. Allocate separate aligned register outputs for keys and
    optional values. Block scratch is registered as a deferred event keyed by
    the C++ layout; warp scratch stays inside the wrapper.

    Restore queued session state if registration or emission fails. This
    rollback does not remove emitted IR or register allocations.
    """

    payloads, resolved = _sort.resolve_payloads(
        keys, values, feature="merge_sort"
    )
    key_type = resolved[0][0]
    plan = _make_merge_sort_plan(
        group=group,
        launch=launch,
        key_type=key_type,
        value_type=None if values is None else resolved[1][0],
        items_per_thread=keys.items_per_thread,
        descending=descending,
        valid_items=valid_items,
        temp_storage=temp_storage,
    )
    request = _CubMergeSortRequest(plan)
    controls = []
    if request.partial:
        if request.operation.valid_items.kind is BindingKind.RUNTIME:
            controls.append((Int64, Int64(valid_items)))
        controls.append(
            (key_type, _sort.typed_value(oob_default, key_type, sentinel=True))
        )
    if request.is_block and temp_storage is None:
        temp_storage = TempStorage(auto_sync=True)
    return _sort.emit_sort(
        request,
        payloads,
        resolved,
        controls,
        feature="Merge Sort",
        block_storage=temp_storage,
    )
