# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Plan block and warp TopK results, participation, and scratch ownership.

Count bindings distinguish compile-time values from runtime inputs. The plan
retains each payload's full extent while the public TopK contract limits reads
to the selected prefix. Compiler adapters preserve inputs with working
copies. By default, lowering arranges scratch; an explicit TempStorage makes
it caller-owned. Warp TopK operates on registers.
Planning does not allocate memory or run the call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral
from typing import Any

from .._bindings import ArgumentBinding, BindingKind
from .._symbols import semantic_token
from .._types import ArgumentKind, ParameterClassification, ParameterRole
from ..block.topk import make_block_topk_specialization
from ..warp.topk import make_warp_topk_specialization
from ._dispatch import _register_group_operation_family
from ._execution_requirements import (
    _build_execution_requirements,
    _unsupported_cub_warp_width,
)
from ._model import (
    GroupLoweringPlan,
    GroupLoweringTarget,
    GroupOperandKind,
    ImplementationProvenance,
    LogicalResultContract,
    ResultContract,
    ResultOwnership,
    ResultVisibility,
    StorageOwnership,
)


@dataclass(frozen=True, eq=False)
class GroupTopKSemantics:
    """Describe a TopK request independently of its block launch shape.

    ``key_dtype`` and optional ``value_dtype`` identify keys-only or paired
    selection. ``items_per_thread`` fixes the payload extent; ``selection``
    chooses minimum or maximum keys. ``k`` is a count binding, and omission of
    ``valid_items`` means the full tile. Count bindings are part of semantic
    identity so different static counts do not share the same request key.

    Warp selection can specialize the comparison network for a static
    maximum. The primitive factory validates this limit and the count bounds.
    """

    key_dtype: Any
    items_per_thread: int
    selection: str
    k: ArgumentBinding
    value_dtype: Any = None
    valid_items: ArgumentBinding = field(
        default_factory=ArgumentBinding.omitted
    )
    max_k: int | None = None

    def __post_init__(self) -> None:
        """Keep static and runtime counts in explicit binding objects."""

        if not isinstance(self.k, ArgumentBinding):
            raise TypeError("topk k must be an ArgumentBinding")
        if not isinstance(self.valid_items, ArgumentBinding):
            raise TypeError("topk valid_items must be an ArgumentBinding")
        if self.max_k is not None:
            if isinstance(self.max_k, (bool, Enum)) or not isinstance(
                self.max_k, Integral
            ):
                raise TypeError("TopK max_k must be a compile-time integer")
            object.__setattr__(self, "max_k", int(self.max_k))

    @property
    def semantic_key(self) -> tuple[Any, ...]:
        """Key the request by dtypes, shape, direction, and count bindings."""

        key = (
            "topk",
            semantic_token(self.key_dtype),
            semantic_token(self.value_dtype),
            self.items_per_thread,
            self.selection,
            self.k.semantic_key,
            self.valid_items.semantic_key,
        )
        return key if self.max_k is None else (*key, self.max_k)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GroupTopKSemantics):
            return NotImplemented
        return self.semantic_key == other.semantic_key

    def __hash__(self) -> int:
        return hash(self.semantic_key)

    @property
    def result_visibility(self) -> ResultVisibility:
        """Report per-thread results; only the selected prefix is defined."""

        return ResultVisibility.PER_MEMBER

    @property
    def returns_value(self) -> bool:
        """Report that every TopK request produces result payloads."""

        return True


def _classifications(operation):
    """Classify payloads as inputs and counts by their binding policy.

    Omitted counts need no call operand. Static counts are constants; runtime
    counts remain inputs that the backend passes to the specialized operation.
    """

    result = [
        ParameterClassification(
            "keys", ArgumentKind.RUNTIME, ParameterRole.INPUT
        )
    ]
    if operation.value_dtype is not None:
        result.append(
            ParameterClassification(
                "values", ArgumentKind.RUNTIME, ParameterRole.INPUT
            )
        )
    for name, binding in (
        ("k", operation.k),
        ("valid_items", operation.valid_items),
    ):
        if binding.argument_kind is not None:
            result.append(
                ParameterClassification(
                    name,
                    binding.argument_kind,
                    ParameterRole.CONSTANT
                    if binding.argument_kind is ArgumentKind.STATIC
                    else ParameterRole.INPUT,
                )
            )
    if operation.max_k is not None:
        result.append(
            ParameterClassification(
                "max_k", ArgumentKind.STATIC, ParameterRole.CONSTANT
            )
        )
    return tuple(result)


def _plan_topk(call, resolved, launch, operation):
    """Choose a blocked block selection or a sorted, striped warp selection."""

    if resolved.kind == "block":
        if operation.max_k is not None:
            raise ValueError("TopK max_k applies only to warp groups")
        specialization = make_block_topk_specialization(
            key_dtype=operation.key_dtype,
            value_dtype=operation.value_dtype,
            block_dim=launch.exact_block_dim,
            items_per_thread=operation.items_per_thread,
            selection=operation.selection,
            k=operation.k,
            num_valid=operation.valid_items,
        ).specialization
        target = GroupLoweringTarget.CUB_BLOCK
        cpp_class = "cub::detail::block_topk"
        storage = StorageOwnership.IMPLEMENTATION
    else:
        width, error = _unsupported_cub_warp_width(call, resolved)
        if error is not None:
            return error
        assert width is not None
        specialization = make_warp_topk_specialization(operation, width)
        target = GroupLoweringTarget.CUB_WARP
        cpp_class = "cub::detail::WarpBitonicTopK"
        storage = StorageOwnership.NONE
    results = [("keys", operation.key_dtype)]
    if operation.value_dtype is not None:
        results.append(("values", operation.value_dtype))
    result = ResultContract(
        tuple(
            LogicalResultContract(
                name=name,
                dtype=dtype,
                visibility=ResultVisibility.PER_MEMBER,
                ownership=ResultOwnership.EACH_MEMBER,
                operand_kind=GroupOperandKind.ARRAY,
                items_per_member=operation.items_per_thread,
            )
            for name, dtype in results
        )
    )
    requirements = _build_execution_requirements(
        resolved,
        launch,
        storage_ownership=storage,
        cpp_type=None,
        uniform_arguments=("k",)
        if operation.valid_items.kind is BindingKind.OMITTED
        else ("k", "valid_items"),
    )
    return GroupLoweringPlan(
        target=target,
        call=call,
        resolved_group=resolved,
        implementation=specialization,
        topology=requirements.topology,
        participation=requirements.participation,
        result=result,
        synchronization=requirements.synchronization,
        temp_storage=requirements.temp_storage,
        provenance=ImplementationProvenance(
            library="CUB",
            header=specialization.includes[0],
            cpp_class=cpp_class,
            method=specialization.method_name,
        ),
    )


_register_group_operation_family(
    GroupTopKSemantics,
    classifications=_classifications,
    planner=_plan_topk,
    group_kinds=frozenset({"block", "warp", "threads_within_warp"}),
    unsupported_group_message="TopK requires a block, warp, or logical warp",
)
