# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Combine two CUB warp reductions using a caller-reserved named barrier."""

from __future__ import annotations

from dataclasses import dataclass

from cutlass.base_dsl.typing import Float32, Int32

from .._compiler import _rendering, _state
from .._compiler._storage import _active_cuda_kernel_op
from .._compiler._types import TYPE_SPECIFICATIONS
from .._operators import operator_expression
from .._planning import resolve_thread_group
from .._planning.thread_group import ThreadGroup


@dataclass(frozen=True)
class WarpPairReduceRequest:
    """Bind each pair to a scratch slot and a barrier for both phases."""

    group: ThreadGroup
    barrier_ids: tuple[int, ...]
    value_type: type
    op: str
    kind = "warp_pair_reduce"
    storage_free = False

    @property
    def symbol_name(self):
        ids = "_".join(map(str, self.barrier_ids))
        token = TYPE_SPECIFICATIONS[self.value_type].token
        return (
            f"cuda_coop_cutlass_pair_{self.group.symbol_suffix}_"
            f"{self.op}_{token}_barriers_{ids}"
        )

    @property
    def scratch_requirement_key(self):
        # Each deferred event also records the kernel owning this reservation.
        return self

    @property
    def owners(self):
        first = self.group.mapping.first_warp
        return {
            barrier: first + 2 * index
            for index, barrier in enumerate(self.barrier_ids)
        }


def make_warp_pair_request(group, launch, barrier_ids, value_type, op):
    """Reject unsafe mappings before recording scratch or emitting a call."""

    group = resolve_thread_group(group, launch).require_supported()
    if group.mapping.count != 2:
        raise NotImplementedError("warp pair reduce requires block.group_by(2)")
    if value_type not in (Int32, Float32) or op not in ("sum", "max"):
        raise NotImplementedError(
            "warp pair reduce supports Int32 and Float32 sum and max only"
        )
    if not isinstance(barrier_ids, tuple) or any(
        type(i) is not int for i in barrier_ids
    ):
        raise TypeError("barrier_ids must be a tuple of static integers")
    if len(barrier_ids) != group.groups_per_parent:
        raise ValueError("barrier_ids requires one ID per complete warp pair")
    if len(set(barrier_ids)) != len(barrier_ids) or any(
        not 1 <= i <= 15 for i in barrier_ids
    ):
        raise ValueError("barrier_ids must be distinct and in [1, 15]")

    return WarpPairReduceRequest(group, barrier_ids, value_type, op)


def check_barrier_owners(request):
    """Match reservations to physical warp ranges within this kernel."""

    owners = request.owners
    kernel = _active_cuda_kernel_op()
    session = _state.active_bundle_session()
    for event in session.deferred_temp_storage_event_list():
        previous = event.requirement_key
        if event.kernel_op != kernel or not isinstance(
            previous, WarpPairReduceRequest
        ):
            continue
        for barrier, first in previous.owners.items():
            if barrier in owners and owners[barrier] != first:
                raise ValueError(
                    f"barrier {barrier} already belongs to another warp pair"
                )


def _scratch_layout_probe(request):
    dtype = TYPE_SPECIFICATIONS[request.value_type].cpp_type
    return _rendering.make_scratch_layout_probe(
        request.scratch_requirement_key, f"{dtype}[{len(request.barrier_ids)}]"
    )


def _render(request):
    """Publish only the second partial. Protect its read before reuse."""

    dtype = TYPE_SPECIFICATIONS[request.value_type].cpp_type
    first = request.group.mapping.first_warp
    pairs = len(request.barrier_ids)
    op = operator_expression(request.op)
    # The unaligned intrinsic allows other warps to take a different branch.
    # Keep the ID and the participant count immediate in each case.
    if pairs == 1:
        sync = [
            "  const auto sync = []() {",
            f"    ::__barrier_sync_count({request.barrier_ids[0]}, 64);",
            "  };",
        ]
    else:
        sync = [
            "  const auto sync = [pair]() {",
            "    switch (pair) {",
            *(
                f"      case {i}: ::__barrier_sync_count({barrier}, 64); break;"
                for i, barrier in enumerate(request.barrier_ids)
            ),
            "    }",
            "  };",
        ]
    return [
        f"{dtype} {request.symbol_name}({dtype} value, unsigned int addr, "
        "int bytes, int auto_sync) {",
        "  const unsigned int tid = threadIdx.x + blockDim.x *",
        "      (threadIdx.y + blockDim.y * threadIdx.z);",
        f"  const unsigned int local = tid - {first * 32}u;",
        "  const unsigned int pair = local / 64u;",
        f"  if (pair >= {pairs}u || bytes < {pairs} * int(sizeof({dtype})) ||",
        f"      (addr % alignof({dtype})) != 0 || !auto_sync) {{",
        '    asm volatile("trap;");',
        "  }",
        f"  auto* partials = reinterpret_cast<{dtype}*>(",
        "      __cvta_shared_to_generic(addr));",
        *sync,
        f"  using warp_reduce = ::cub::WarpReduce<{dtype}, 32>;",
        "  typename warp_reduce::TempStorage storage;",
        f"  auto result = warp_reduce(storage).Reduce(value, {op});",
        "  if (local % 64u == 32u) { partials[pair] = result; }",
        "  sync();",
        "  if (local % 64u == 0u) {",
        f"    result = {op}(result, partials[pair]);",
        "  }",
        "  sync();",
        "  return result;",
        "}",
    ]


_rendering.register_bundle_renderer(
    WarpPairReduceRequest.kind,
    render=_render,
    scratch_layout_probe=_scratch_layout_probe,
    include_lines=(
        "#include <cuda/functional>",
        "#include <cuda/std/functional>",
        "#include <cub/warp/warp_reduce.cuh>",
    ),
    cccl_headers=(
        ("#include <cub/warp/warp_reduce.cuh>", "cub/warp/warp_reduce.cuh"),
    ),
)
