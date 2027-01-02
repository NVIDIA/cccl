# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Emit CuTe extern calls for CUB reduction plans.

Requests bind generated definitions to plan identities and extern signatures.
Collective results belong to rank zero or to every lane. Thread sums
use only the caller's registers. Finalization compiles the queued C++
definitions and resolves any shared-memory layouts.
"""

from __future__ import annotations

import dataclasses
import hashlib
from numbers import Real
from typing import Any

from cuda.coop.cutlass._planning import (
    Algorithm,
    ArgumentBinding,
    BindingKind,
    CxxOperator,
    Dependency,
    GroupLoweringPlan,
    GroupLoweringTarget,
    GroupReduceSemantics,
    LaunchFacts,
    ReduceOperation,
    ReduceValueKind,
    StorageOwnership,
    SynchronizationScope,
    make_group_primitive_call,
    make_reduce_semantics,
    plan_group_primitive,
)
from cuda.coop.cutlass._planning.block import BlockReduceAlgorithm
from cuda.coop.cutlass._planning.thread_group import ThreadGroup
from cutlass._mlir import ir
from cutlass.base_dsl.typing import Float32, Int32, Numeric, Uint32

from .._compiler import _rendering, _state, _types
from .._compiler._launch import current_kernel_launch_facts
from .._compiler._types import (
    ALL_PROVIDER_TYPES,
    FLOAT_VALUE_TYPES,
    TYPE_SPECIFICATIONS,
    provider_ffi,
)
from .._device_operator import DeviceOperator
from .._group_reduce import _classify_valid_items
from .._operators import (
    operator_cpp_type,
    operator_expression,
    operator_symbol_token,
    validate_operator_dtype,
)
from .._thread_data import ThreadData

_provider_rendering = _rendering
_provider_state = _state
_provider_types = _types

_ROOT_SCOPE = "cuda.coop.cutlass"
_THREAD_SUM = "reduce this_thread()"
_THREAD_SUM_TYPES = frozenset({Int32, Float32})


def _make_group_reduce_plan(
    *,
    group: ThreadGroup,
    launch: LaunchFacts,
    dtype: Any,
    value_kind: ReduceValueKind,
    items_per_thread: int,
    op: str | DeviceOperator,
    valid_items: ArgumentBinding | None = None,
    broadcast: bool = False,
    algorithm: Any = None,
    temp_storage: Any = None,
) -> GroupLoweringPlan:
    """Build shared reduction semantics and select a lowering route.

    Represent non-sum operators as C++ functors with a payload dtype
    dependency. Shared planning decides result visibility, participation,
    scratch, and specialization; this helper does not emit a device call.
    """

    reduce_operator = None
    operation = ReduceOperation.SUM
    if op != "sum":
        try:
            cpp = operator_cpp_type(op)
        except KeyError as exc:
            raise NotImplementedError(
                f"unsupported group reduce operator {op!r}"
            ) from exc
        operation = ReduceOperation.REDUCE
        reduce_operator = CxxOperator(
            cpp=cpp,
            dtype=Dependency("T"),
            name="binary_op",
        )
    if valid_items is None:
        valid_items = ArgumentBinding.omitted()
    primitive = make_reduce_semantics(
        dtype=dtype,
        operation=operation,
        value_kind=value_kind,
        items_per_thread=items_per_thread,
        reduce_operator=reduce_operator,
        valid_items=valid_items,
    )
    call = make_group_primitive_call(
        group,
        GroupReduceSemantics(
            primitive=primitive,
            broadcast=broadcast,
            cub_algorithm=algorithm,
            storage_ownership=(
                StorageOwnership.IMPLEMENTATION
                if temp_storage is None
                else StorageOwnership.CALLER
            ),
            storage_sharing=None
            if temp_storage is None
            else temp_storage.sharing,
            storage_size_in_bytes=None
            if temp_storage is None
            else temp_storage.size_in_bytes,
            storage_alignment=None
            if temp_storage is None
            else temp_storage.alignment,
            storage_auto_sync=True
            if temp_storage is None
            else temp_storage.auto_sync,
        ),
    )
    return plan_group_primitive(call, launch)


def _validate_valid_items_payload(
    binding: ArgumentBinding,
    value: Any,
) -> None:
    """Check that a count value agrees with its binding description.

    An omitted binding carries no value, a runtime binding needs an operand,
    and a static binding must match its recorded constant.
    """

    if binding.kind is BindingKind.OMITTED:
        if value is not None:
            raise ValueError("omitted valid_items binding cannot carry a value")
        return
    if binding.kind is BindingKind.RUNTIME:
        if value is None:
            raise ValueError("runtime valid_items binding requires a value")
        return
    if value != binding.value:
        raise ValueError("static valid_items value does not match its binding")


def _validate_reduce_request_plan(
    plan: GroupLoweringPlan,
    *,
    op: str | DeviceOperator,
    value_type: type,
) -> GroupReduceSemantics:
    """Match a wrapper request to its planned dtype and operator.

    Check the C++ functor spelling as well as sum versus general Reduce so the
    rendered operation cannot differ from the artifact identity.
    """

    operation = plan.call.operation
    if not isinstance(operation, GroupReduceSemantics):
        raise TypeError("group reduce request requires reduce semantics")
    if operation.dtype is not value_type:
        raise ValueError("group reduce request dtype does not match its plan")
    if isinstance(op, DeviceOperator):
        validate_operator_dtype(op, value_type)
    expected_operation = (
        ReduceOperation.SUM if op == "sum" else ReduceOperation.REDUCE
    )
    if operation.operation is not expected_operation:
        raise ValueError(
            "group reduce request operator does not match its plan"
        )
    if expected_operation is ReduceOperation.REDUCE:
        try:
            expected_cpp = operator_cpp_type(op)
        except KeyError:
            expected_cpp = None
        if expected_cpp is None or operation.reduce_operator is None:
            raise ValueError(
                "group reduce request operator does not match its plan"
            )
        if operation.reduce_operator.cpp != expected_cpp:
            raise ValueError(
                "group reduce request operator does not match its plan"
            )
    return operation


_BLOCK_ALGORITHM_TOKENS = {
    BlockReduceAlgorithm.RAKING_COMMUTATIVE_ONLY: "raking_commutative",
    BlockReduceAlgorithm.RAKING: "raking",
    BlockReduceAlgorithm.WARP_REDUCTIONS: "warp_reductions",
    BlockReduceAlgorithm.WARP_REDUCTIONS_NONDETERMINISTIC: "nondeterministic",
}


@dataclasses.dataclass(frozen=True, eq=False)
class _CubReduceRequest:
    """Describe a direct CUB reduction with a shared specialization.

    The plan artifact key includes controls and topology needed by the
    wrapper. Scalar and one-item array forms stay distinct: the array form
    passes a local one-element array to CUB and adds an ``_x1`` symbol suffix.
    """

    plan: GroupLoweringPlan
    op: str | DeviceOperator
    value_type: type
    kind: str = "cub_group_reduce"

    def __post_init__(self) -> None:
        """Require a CUB plan with a matching dtype and operator."""

        self.plan.require_supported()
        if self.plan.target not in {
            GroupLoweringTarget.CUB_BLOCK,
            GroupLoweringTarget.CUB_WARP,
        }:
            raise ValueError("CUB reduce request requires a CUB lowering plan")
        if not isinstance(self.plan.implementation, Algorithm):
            raise TypeError("CUB reduce request requires an Algorithm")
        _validate_reduce_request_plan(
            self.plan,
            op=self.op,
            value_type=self.value_type,
        )

    @property
    def semantic_key(self) -> tuple[Any, ...]:
        assert self.plan.artifact_key is not None
        return self.plan.artifact_key

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _CubReduceRequest):
            return NotImplemented
        return self.semantic_key == other.semantic_key

    def __hash__(self) -> int:
        return hash(self.semantic_key)

    @property
    def group(self) -> ThreadGroup:
        return self.plan.resolved_group

    @property
    def implementation(self) -> Algorithm:
        assert isinstance(self.plan.implementation, Algorithm)
        return self.plan.implementation

    @property
    def operation(self) -> GroupReduceSemantics:
        operation = self.plan.call.operation
        assert isinstance(operation, GroupReduceSemantics)
        return operation

    @property
    def items_per_thread(self) -> int:
        return self.operation.items_per_thread

    @property
    def valid_items_suffix(self) -> str:
        binding = self.operation.valid_items
        if binding.kind is BindingKind.OMITTED:
            return "full"
        if binding.kind is BindingKind.RUNTIME:
            return "valid_r"
        return f"valid_s{binding.value}"

    @property
    def algorithm_suffix(self) -> str:
        """Name the selected block strategy or the warp provider route."""

        if self.plan.target is GroupLoweringTarget.CUB_WARP:
            return "warp"
        algorithm = (
            self.operation.cub_algorithm or BlockReduceAlgorithm.WARP_REDUCTIONS
        )
        return _BLOCK_ALGORITHM_TOKENS[algorithm]

    @property
    def cpp_type(self) -> str:
        implementation = self.implementation
        arguments = ", ".join(
            _render_cub_template_argument(self, name, value)
            for name, value in implementation.ordered_template_arguments
        )
        return f"::cub::{implementation.struct_name}<{arguments}>"

    @property
    def storage_free(self) -> bool:
        assert self.plan.temp_storage is not None
        return self.plan.temp_storage.ownership is StorageOwnership.NONE

    @property
    def storage_instances(self) -> int:
        assert self.plan.topology is not None
        return self.plan.topology.instances

    @property
    def scratch_requirement_key(self) -> tuple[Any, ...]:
        return (
            "cub_reduce_layout",
            self.implementation.semantic_key,
            self.storage_instances,
        )

    @property
    def symbol_name(self) -> str:
        """Name the CUB call and include a short artifact-key hash."""

        arity = (
            f"_x{self.items_per_thread}"
            if self.operation.primitive.value_kind is ReduceValueKind.ARRAY
            else ""
        )
        signature = hashlib.sha256(
            repr(self.semantic_key).encode()
        ).hexdigest()[:12]
        return (
            "cuda_coop_cutlass_cub_reduce_"
            f"{self.group.symbol_suffix}_{operator_symbol_token(self.op)}_"
            f"{TYPE_SPECIFICATIONS[self.value_type].token}{arity}_"
            f"{self.algorithm_suffix}_{self.valid_items_suffix}_{signature}"
        )


def _render_cub_template_argument(
    request: _CubReduceRequest,
    name: str,
    value: Any,
) -> str:
    """Spell a bound CUB argument and verify the payload dtype."""

    if name == "T":
        if value is not request.value_type:
            raise ValueError(
                "CUB reduce template dtype does not match its request"
            )
        return TYPE_SPECIFICATIONS[request.value_type].cpp_type
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return value
    raise TypeError(
        f"cannot render CUB reduce template argument {name}={value!r}"
    )


def _render_cub_reduce(request: _CubReduceRequest) -> list[str]:
    """Render a CUB call with deferred scratch and optional broadcast.

    Item scalars come before an optional runtime count in the extern ABI. If
    a runtime count is outside 1 through the group size, the wrapper traps;
    the planner already checked static counts. Select one scratch object per
    block or incomplete warp partition from the deferred region. Power-of-two
    warp reductions use no shared memory.
    """

    implementation = request.implementation
    type_specification = TYPE_SPECIFICATIONS[request.value_type]
    runtime_valid_items = (
        request.operation.valid_items.kind is BindingKind.RUNTIME
    )
    params = [
        *(
            f"{type_specification.cpp_type} item{index}"
            for index in range(request.items_per_thread)
        ),
        *(["int valid_items"] if runtime_valid_items else []),
    ]
    input_name = "item0"
    input_lines: list[str] = []
    if request.operation.primitive.value_kind is ReduceValueKind.ARRAY:
        values = ", ".join(
            f"item{index}" for index in range(request.items_per_thread)
        )
        input_name = "thread_data"
        input_lines.append(
            f"  {type_specification.cpp_type} "
            f"thread_data[{request.items_per_thread}] "
            f"= {{{values}}};"
        )

    call_arguments = [input_name]
    if request.operation.operation is ReduceOperation.REDUCE:
        expression = operator_expression(request.op)
        if (
            request.value_type in FLOAT_VALUE_TYPES
            and request.op in ("min", "max")
            and (
                request.operation.primitive.has_valid_items
                or implementation.struct_name == "WarpReduceBroadcast"
            )
        ):
            # Keep the ordered shuffle path. Padding a valid prefix with
            # infinity changes an all-NaN result. With NVRTC, min/max of
            # opposite signed zeros can depend on operand order (#13361),
            # so XOR shuffles can disagree across lanes.
            scalar = type_specification.cpp_type
            expression = (
                f"[] ({scalar} a, {scalar} b) {{ return {expression}(a, b); }}"
            )
        call_arguments.append(expression)
    if runtime_valid_items:
        call_arguments.append("valid_items")
    elif request.operation.valid_items.kind is BindingKind.STATIC:
        call_arguments.append(str(request.operation.valid_items.value))

    if request.storage_free:
        # Power-of-two WarpReduce uses shuffles.
        storage_lines = ["  typename implementation_type::TempStorage storage;"]
    else:
        params.extend(
            (
                "unsigned int temp_storage_smem_addr",
                "int temp_storage_bytes",
                "int temp_storage_auto_sync",
            )
        )
        storage_lines = [
            "  using storage_type = typename implementation_type::TempStorage;",
            "  if (temp_storage_bytes <= 0 ||",
            "      static_cast<unsigned int>(temp_storage_bytes) < "
            f"{request.storage_instances}u * sizeof(storage_type) ||",
            "      (temp_storage_smem_addr & "
            "(alignof(storage_type) - 1)) != 0) {",
            '    asm volatile("trap;");',
            "  }",
            "  auto* const generic_addr =",
            "      __cvta_shared_to_generic(temp_storage_smem_addr);",
        ]
        instance = "0"
        if request.plan.target is GroupLoweringTarget.CUB_WARP:
            # Each physical warp has one complete group of 17 to 31 lanes.
            width = request.group.static_size
            storage_lines.extend(
                (
                    "  const unsigned int thread_rank = "
                    "threadIdx.x + blockDim.x *",
                    "      (threadIdx.y + blockDim.y * threadIdx.z);",
                    f"  if (thread_rank % 32u >= {width}u) {{",
                    '    asm volatile("trap;");',
                    "  }",
                )
            )
            instance = "thread_rank / 32u"
        storage_lines.append(
            "  auto& storage = reinterpret_cast<storage_type*>(generic_addr)"
            f"[{instance}];"
        )
    synchronization = request.plan.synchronization
    assert synchronization is not None
    barrier = ""
    if synchronization.storage_reuse_barrier is SynchronizationScope.BLOCK:
        barrier = "__syncthreads();"
    elif synchronization.storage_reuse_barrier is SynchronizationScope.WARP:
        width = request.group.static_size
        assert width is not None
        barrier = f"__syncwarp({(1 << width) - 1}u);"

    broadcast_lines = []
    if (
        request.operation.broadcast
        and implementation.struct_name == "WarpReduce"
    ):
        # Include all members, even lanes past valid_items. Other logical
        # groups in the same warp can be executing a different branch.
        width = request.group.static_size
        assert width is not None
        root = (
            "0u"
            if width > 16
            else f"::cuda::ptx::get_sreg_laneid() / {width}u * {width}u"
        )
        broadcast_lines = [
            f"  const unsigned int root = {root};",
            f"  const unsigned int mask = {(1 << width) - 1}u << root;",
            "  result = ::cuda::device::warp_shuffle_idx("
            "result, root, mask).data;",
        ]

    return [
        (
            f"{type_specification.cpp_type} "
            f"{request.symbol_name}({', '.join(params)}) {{"
        ),
        f"  using implementation_type = {request.cpp_type};",
        *(
            [
                (
                    "  if (valid_items < 1 || valid_items > "
                    f"{request.group.static_size}) {{"
                ),
                '    asm volatile("trap;" : : :);',
                "  }",
            ]
            if runtime_valid_items
            else []
        ),
        *storage_lines,
        *input_lines,
        (
            f"  {type_specification.cpp_type} result "
            f"= implementation_type(storage)."
            f"{implementation.method_name}({', '.join(call_arguments)});"
        ),
        *broadcast_lines,
        *(
            [f"  if (temp_storage_auto_sync != 0) {{ {barrier} }}"]
            if barrier
            else []
        ),
        "  return result;",
        "}",
    ]


def _scratch_layout_probe(request: _CubReduceRequest):
    """Resolve CUB size and alignment for every independent group instance."""

    if request.storage_free:
        return None
    return _provider_rendering.make_scratch_layout_probe(
        request.scratch_requirement_key,
        f"typename {request.cpp_type}::TempStorage"
        f"[{request.storage_instances}]",
    )


def _scratch_arguments(request: _CubReduceRequest, temp_storage):
    """Record this call's scratch use and return deferred ABI operands."""

    from .._compiler._storage import register_deferred_temp_storage_event
    from .._temp_storage import TempStorage

    if request.storage_free:
        return (), ()
    if temp_storage is None:
        temp_storage = TempStorage(auto_sync=True)
    elif not isinstance(temp_storage, TempStorage):
        raise TypeError(
            "cuda.coop.cutlass Reduce scratch must be CUTLASS TempStorage"
        )
    arguments = register_deferred_temp_storage_event(
        temp_storage,
        primitive_name="reduce",
        requirement_key=request.scratch_requirement_key,
    )
    return (Uint32, Int32, Int32), arguments


def _register_renderer() -> None:
    """Register CUB reductions and their deferred scratch layouts."""

    headers = (
        "cuda/functional",
        "cuda/std/functional",
        "cub/block/block_reduce.cuh",
        "cub/warp/warp_reduce.cuh",
        "cub/warp/warp_reduce_broadcast.cuh",
        "cuda/warp",
        "cuda/ptxs/get_sreg.h",
    )
    _provider_rendering.register_bundle_renderer(
        "cub_group_reduce",
        render=_render_cub_reduce,
        scratch_layout_probe=_scratch_layout_probe,
        include_lines=(
            "#include <cuda/functional>",
            "#include <cuda/std/functional>",
        ),
        cccl_headers=tuple((f"#include <{h}>", h) for h in headers),
    )


@dataclasses.dataclass(frozen=True)
class _ThreadSumRequest:
    """Specialize the scalar ABI of a whole-fragment CUB ThreadReduce."""

    value_type: type
    items_per_thread: int
    seeded: bool
    kind = "cub_thread_sum"
    requires_convergence = False

    @property
    def symbol_name(self) -> str:
        token = TYPE_SPECIFICATIONS[self.value_type].token
        suffix = "_seeded" if self.seeded else ""
        return (
            f"cuda_coop_cutlass_thread_sum_{token}_x{self.items_per_thread}"
            f"{suffix}"
        )


def _render_thread_sum(request: _ThreadSumRequest) -> list[str]:
    dtype = TYPE_SPECIFICATIONS[request.value_type].cpp_type
    items = [f"item{i}" for i in range(request.items_per_thread)]
    params = [f"{dtype} {item}" for item in items]
    arguments = ["items", "::cuda::std::plus<>{}"]
    if request.seeded:
        params.append(f"{dtype} initial_value")
        arguments.append("initial_value")
    return [
        f"{dtype} {request.symbol_name}({', '.join(params)}) {{",
        f"  {dtype} items[] = {{{', '.join(items)}}};",
        f"  return ::cub::ThreadReduce({', '.join(arguments)});",
        "}",
    ]


_register_renderer()

_provider_rendering.register_bundle_renderer(
    _ThreadSumRequest.kind,
    render=_render_thread_sum,
    include_lines=(
        "#include <cuda/std/functional>",
        "#include <cub/thread/thread_reduce.cuh>",
    ),
    cccl_headers=(
        (
            "#include <cub/thread/thread_reduce.cuh>",
            "cub/thread/thread_reduce.cuh",
        ),
    ),
)

_resolve_type = _provider_types.make_provider_type_resolver(
    scope=_ROOT_SCOPE,
    root_scope=_ROOT_SCOPE,
    namespace="thread_group",
)


def _reduce_values(value, *, allowed, feature, resolve_type=_resolve_type):
    if isinstance(value, ThreadData):
        return _provider_types.resolve_thread_data_value_type(
            value,
            allowed=allowed,
            feature=feature,
            scope=_ROOT_SCOPE,
            resolve_type=resolve_type,
        )
    return resolve_type(value, allowed=allowed, feature=feature), (value,)


def _resolve_thread_sum_type(value, *, allowed, feature):
    dtype = _provider_types.canonical_dsl_type(value)
    if dtype not in allowed:
        supported = _provider_types.supported_names(allowed)
        raise NotImplementedError(
            f"{_ROOT_SCOPE}.{feature} supports {supported} only"
        )
    return dtype


def _is_thread_sum_scalar(value):
    return isinstance(value, (Numeric, Real)) or (
        isinstance(value, ir.Value)
        and isinstance(value.type, (ir.IntegerType, ir.FloatType))
    )


def provider_thread_sum(value, *, initial_value=None):
    """Emit a register-only CUB sum with an optional per-thread seed."""
    scope = f"{_ROOT_SCOPE}.{_THREAD_SUM}"
    # Require an enclosing kernel. Its launch dimensions may remain dynamic.
    current_kernel_launch_facts()
    if not isinstance(value, ThreadData) and not _is_thread_sum_scalar(value):
        raise TypeError(
            f"{scope} value must be a scalar value or a register payload"
        )
    value_type, values = _reduce_values(
        value,
        allowed=_THREAD_SUM_TYPES,
        feature=_THREAD_SUM,
        resolve_type=_resolve_thread_sum_type,
    )
    args = [
        _provider_types.as_provider_scalar(
            item, value_type, name=f"{_THREAD_SUM} value"
        )
        for item in values
    ]
    if initial_value is not None:
        if not _is_thread_sum_scalar(initial_value):
            raise TypeError(f"{scope} initial_value must be a scalar value")
        if (
            type(initial_value) not in (int, float)
            and _provider_types.canonical_dsl_type(initial_value)
            is not value_type
        ):
            raise TypeError(
                f"{scope} initial_value dtype must match value dtype"
            )
        args.append(
            _provider_types.as_provider_scalar(
                initial_value, value_type, name=f"{_THREAD_SUM} initial_value"
            )
        )
    request = _ThreadSumRequest(
        value_type, len(values), initial_value is not None
    )
    snapshot = _provider_state.snapshot_active_session_state()
    try:
        _provider_state.register_request(request)
        result = provider_ffi(
            name=request.symbol_name,
            params_types=[value_type] * len(args),
            return_type=value_type,
        )(*args)
        return value_type(result)
    except BaseException:
        _provider_state.restore_active_session_state(snapshot)
        raise


def provider_reduce(
    *,
    group: ThreadGroup,
    launch: LaunchFacts,
    value: Any,
    op: str | DeviceOperator = "sum",
    valid_items: Any = None,
    valid_items_binding: ArgumentBinding | None = None,
    broadcast: bool = False,
    algorithm: Any = None,
    temp_storage: Any = None,
) -> Any:
    """Plan a reduction and emit its typed CuTe extern call.

    Resolve scalar or initialized ThreadData values to one dtype and validate
    the operator dtype. Each payload element becomes a scalar ABI argument;
    a runtime valid count follows those items. Inputs remain unchanged, and
    the returned scalar follows the plan's result visibility.
    """

    if not isinstance(group, ThreadGroup):
        raise TypeError(f"{_ROOT_SCOPE}.reduce group must be a ThreadGroup")
    if not isinstance(launch, LaunchFacts):
        raise TypeError("group reduce provider requires exact launch facts")
    if valid_items_binding is None:
        valid_items_binding = _classify_valid_items(valid_items)
    _validate_valid_items_payload(valid_items_binding, valid_items)

    def materialize(
        *,
        value_type: type,
        value_kind: ReduceValueKind,
        values: tuple[Any, ...],
    ) -> Any:
        """Bind one operand shape and emit its planned reduction.

        Convert literals and runtime counts before registration. On
        failure, restore queued requests; this bookkeeping rollback does
        not remove emitted IR.
        """

        plan = _make_group_reduce_plan(
            group=group,
            launch=launch,
            dtype=value_type,
            value_kind=value_kind,
            items_per_thread=len(values),
            op=op,
            valid_items=valid_items_binding,
            broadcast=broadcast,
            algorithm=algorithm,
            temp_storage=temp_storage,
        ).require_supported()
        request = _CubReduceRequest(plan=plan, op=op, value_type=value_type)

        runtime_valid_items = valid_items_binding.kind is BindingKind.RUNTIME
        runtime_valid_args = (
            [_provider_types.as_valid_items_arg(valid_items, scope=_ROOT_SCOPE)]
            if runtime_valid_items
            else []
        )
        typed_values = [
            _provider_types.as_provider_scalar(
                item, value_type, name="reduce value"
            )
            for item in values
        ]
        snapshot = _provider_state.snapshot_active_session_state()
        try:
            _provider_state.register_request(request)
            scratch_types, scratch_args = _scratch_arguments(
                request, temp_storage
            )
            result = provider_ffi(
                name=request.symbol_name,
                params_types=[
                    *([value_type] * len(values)),
                    *([Int32] if runtime_valid_items else []),
                    *scratch_types,
                ],
                return_type=value_type,
            )(*typed_values, *runtime_valid_args, *scratch_args)
            return value_type(result)
        except BaseException:
            _provider_state.restore_active_session_state(snapshot)
            raise

    value_type, values = _reduce_values(
        value, allowed=ALL_PROVIDER_TYPES, feature="reduce"
    )
    validate_operator_dtype(op, value_type)
    return materialize(
        value_type=value_type,
        value_kind=ReduceValueKind.ARRAY
        if isinstance(value, ThreadData)
        else ReduceValueKind.SCALAR,
        values=values,
    )


__all__ = [
    "_CubReduceRequest",
    "provider_reduce",
    "provider_thread_sum",
]
