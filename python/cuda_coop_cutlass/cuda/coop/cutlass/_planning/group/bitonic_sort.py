# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Plan a striped, register-only CUB warp bitonic sort."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .._algorithm import Algorithm
from .._bindings import ArgumentBinding, BindingKind, i32_parameter
from .._symbols import semantic_token
from .._types import (
    ArgumentKind,
    Array,
    CxxOperator,
    Dependency,
    ParameterClassification,
    ParameterRole,
    TemplateParameter,
)
from ..block._common import checked_tile_size, normalize_positive_int
from ._dispatch import _register_group_operation_family
from ._execution_requirements import (
    _build_execution_requirements,
    _unsupported_cub_warp_width,
)
from ._model import (
    ArgumentPrecondition,
    GroupLoweringPlan,
    GroupLoweringTarget,
    GroupOperandKind,
    ImplementationProvenance,
    LogicalResultContract,
    PreconditionEnforcement,
    ResultContract,
    ResultOwnership,
    ResultVisibility,
    StorageOwnership,
)


@dataclass(frozen=True)
class GroupBitonicSortSemantics:
    """Describe a keys or pairs sort before the logical warp width is known."""

    key_dtype: Any
    value_dtype: Any
    items_per_thread: int
    descending: bool
    valid_items: ArgumentBinding

    @property
    def compare_op(self):
        order = "greater" if self.descending else "less"
        return CxxOperator(
            f"::cuda::std::{order}<>", Dependency("KeyT"), "compare_op"
        )

    @property
    def payloads(self):
        if self.value_dtype is None:
            return (("keys", self.key_dtype),)
        return (("keys", self.key_dtype), ("values", self.value_dtype))

    @property
    def semantic_key(self):
        return (
            "bitonic_sort",
            semantic_token(self.key_dtype),
            semantic_token(self.value_dtype),
            self.items_per_thread,
            self.descending,
            self.valid_items.semantic_key,
        )

    @property
    def result_visibility(self):
        return ResultVisibility.PER_MEMBER

    @property
    def returns_value(self):
        return True


def _classifications(op):
    params = [
        ParameterClassification(name, ArgumentKind.RUNTIME, ParameterRole.INPUT)
        for name, _ in op.payloads
    ]
    params.append(
        ParameterClassification(
            "compare_op", ArgumentKind.STATIC, ParameterRole.OPERATOR
        )
    )
    if op.valid_items.kind is not BindingKind.OMITTED:
        params.append(
            ParameterClassification(
                "valid_items", op.valid_items.argument_kind, ParameterRole.INPUT
            )
        )
    return tuple(params)


def _plan_bitonic_sort(call, resolved, launch, op):
    width, error = _unsupported_cub_warp_width(call, resolved)
    if error is not None:
        return error
    assert width is not None
    items = normalize_positive_int("items_per_thread", op.items_per_thread)
    capacity = checked_tile_size((width,), items)
    if not isinstance(op.descending, bool):
        raise TypeError("Bitonic Sort descending must be a compile-time bool")
    count = i32_parameter(op.valid_items, name="valid_items")
    if (
        op.valid_items.kind is BindingKind.STATIC
        and not 0 <= op.valid_items.value <= capacity
    ):
        raise ValueError(
            "valid_items must be between 0 and the group tile size "
            f"({capacity})"
        )

    params = [
        Array(
            Dependency(type_name),
            Dependency("ItemsPerThread"),
            name=name,
            is_inout=True,
            is_return=False,
        )
        for (name, _), type_name in zip(op.payloads, ("KeyT", "ValueT"))
    ]
    params.append(op.compare_op)
    if count is not None:
        params.append(count)
    bindings = {
        "KeyT": op.key_dtype,
        "ItemsPerThread": items,
        "LogicalWarpThreads": width,
        "ValueT": op.value_dtype
        if op.value_dtype is not None
        else "::cub::NullType",
    }
    header = "cub/warp/warp_bitonic_sort.cuh"
    implementation = Algorithm(
        struct_name="detail::WarpBitonicSort",
        method_name="Sort",
        c_name="warp_bitonic_sort",
        includes=(header, "cuda/std/functional"),
        template_parameters=tuple(TemplateParameter(name) for name in bindings),
        template_arguments=bindings,
        parameters=(tuple(params),),
    )
    requirements = _build_execution_requirements(
        resolved,
        launch,
        storage_ownership=StorageOwnership.NONE,
        cpp_type=None,
        uniform_arguments=("valid_items",) if count is not None else (),
        argument_preconditions=(
            ArgumentPrecondition(
                name="valid_items",
                minimum=0,
                maximum=capacity,
                enforcement=(
                    PreconditionEnforcement.PLANNER_VALIDATED
                    if op.valid_items.kind is BindingKind.STATIC
                    else PreconditionEnforcement.CALLER
                ),
            ),
        )
        if count is not None
        else (),
    )
    return GroupLoweringPlan(
        target=GroupLoweringTarget.CUB_WARP,
        call=call,
        resolved_group=resolved,
        implementation=implementation,
        topology=requirements.topology,
        participation=requirements.participation,
        synchronization=requirements.synchronization,
        temp_storage=requirements.temp_storage,
        result=ResultContract(
            tuple(
                LogicalResultContract(
                    name=name,
                    dtype=dtype,
                    visibility=ResultVisibility.PER_MEMBER,
                    ownership=ResultOwnership.EACH_MEMBER,
                    operand_kind=GroupOperandKind.ARRAY,
                    items_per_member=items,
                )
                for name, dtype in op.payloads
            )
        ),
        provenance=ImplementationProvenance(
            library="CUB",
            header=header,
            cpp_class="cub::detail::WarpBitonicSort",
            method="Sort",
        ),
    )


_register_group_operation_family(
    GroupBitonicSortSemantics,
    classifications=_classifications,
    planner=_plan_bitonic_sort,
    group_kinds=frozenset({"warp", "threads_within_warp"}),
    unsupported_group_message=(
        "Bitonic Sort requires a physical warp or logical warp subgroup"
    ),
)
