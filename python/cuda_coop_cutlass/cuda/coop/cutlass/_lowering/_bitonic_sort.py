# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Emit striped key and pair sorts using CUB's warp bitonic network."""

import hashlib
from dataclasses import dataclass
from enum import Enum

from cuda.coop.cutlass._planning import (
    BindingKind,
    GroupLoweringPlan,
    make_group_primitive_call,
    plan_group_primitive,
)
from cuda.coop.cutlass._planning.group.bitonic_sort import (
    GroupBitonicSortSemantics,
)
from cutlass.base_dsl.typing import Int64

from .._compiler import _rendering
from .._compiler._types import TYPE_SPECIFICATIONS
from . import _sort


@dataclass(frozen=True)
class _CubBitonicSortRequest:
    plan: GroupLoweringPlan
    kind = "cub_warp_bitonic_sort"

    @property
    def symbol_name(self):
        digest = hashlib.sha256(
            repr(self.plan.artifact_key).encode()
        ).hexdigest()[:16]
        return f"cuda_coop_cutlass_bitonic_sort_{digest}"


def _render_bitonic_sort(request):
    plan = request.plan
    op = plan.call.operation
    width = plan.resolved_group.static_size
    items = op.items_per_thread
    args = [name for name, _ in op.payloads]
    args.append(op.compare_op.cpp + "{}")
    params, inputs, outputs = _sort.render_payloads(op.payloads, items)
    guards = []
    if op.valid_items.kind is BindingKind.RUNTIME:
        params.append("long long valid_items")
        guards = [
            f"  if (valid_items < 0 || valid_items > {width * items}) {{",
            '    asm volatile("trap;");',
            "  }",
        ]
        args.append("static_cast<int>(valid_items)")
    elif op.valid_items.kind is BindingKind.STATIC:
        args.append(str(op.valid_items.value))
    params.extend(
        f"{TYPE_SPECIFICATIONS[dtype].cpp_type}* result_{name}"
        for name, dtype in op.payloads
    )
    return [
        f"void {request.symbol_name}({', '.join(params)}) {{",
        f"  using Sort = {_sort.cpp_type(plan.implementation)};",
        "  typename Sort::TempStorage storage;",
        *guards,
        *inputs,
        f"  Sort(storage).Sort({', '.join(args)});",
        *outputs,
        "}",
    ]


_HEADERS = ("cub/warp/warp_bitonic_sort.cuh", "cuda/std/functional")
_rendering.register_bundle_renderer(
    _CubBitonicSortRequest.kind,
    render=_render_bitonic_sort,
    include_lines=tuple(f"#include <{header}>" for header in _HEADERS),
    cccl_headers=tuple((f"#include <{header}>", header) for header in _HEADERS),
)


def provider_bitonic_sort(
    *, group, launch, keys, values, descending, valid_items
):
    """Check the group and count, then return sorted register payloads."""

    if isinstance(valid_items, Enum):
        raise TypeError(
            "Bitonic Sort valid_items must be an integer, not an Enum"
        )
    valid = _sort.valid_binding(valid_items, feature="Bitonic Sort")
    payloads, resolved = _sort.resolve_payloads(
        keys, values, feature="bitonic_sort"
    )
    op = GroupBitonicSortSemantics(
        key_dtype=resolved[0][0],
        value_dtype=None if values is None else resolved[1][0],
        items_per_thread=keys.items_per_thread,
        descending=descending,
        valid_items=valid,
    )
    plan = plan_group_primitive(
        make_group_primitive_call(group, op), launch
    ).require_supported()
    controls = (
        [(Int64, Int64(valid_items))]
        if valid.kind is BindingKind.RUNTIME
        else []
    )
    return _sort.emit_sort(
        _CubBitonicSortRequest(plan),
        payloads,
        resolved,
        controls,
        feature="Bitonic Sort",
    )
