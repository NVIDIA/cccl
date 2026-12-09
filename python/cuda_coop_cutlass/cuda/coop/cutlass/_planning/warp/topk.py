# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Bind CUB's striped, register-based logical-warp TopK."""

from .._algorithm import Algorithm
from .._bindings import BindingKind
from .._types import CxxOperator, Dependency, TemplateParameter
from ..block._common import checked_tile_size, normalize_positive_int
from ..block.topk import _count_parameter, _payload_parameters


def make_warp_topk_specialization(operation, width):
    """Bind the native maximum and overload for a resolved logical warp."""

    items = normalize_positive_int(
        "items_per_thread", operation.items_per_thread
    )
    tile_size = checked_tile_size((width,), items)
    if operation.selection not in {"min", "max"}:
        raise ValueError("topk selection must be min or max")
    if operation.k.kind is BindingKind.OMITTED:
        raise TypeError("topk k requires an integer binding")

    k = _count_parameter(operation.k, name="k", tile_size=tile_size)
    maximum = operation.max_k
    if maximum is None:
        maximum = tile_size
        if operation.k.kind is BindingKind.STATIC:
            maximum = (
                max(1, (int(operation.k.value) + width - 1) // width) * width
            )
    if maximum < 1 or maximum > tile_size or maximum % width:
        raise ValueError(
            f"TopK max_k must be a positive multiple of warp width {width} "
            f"no greater than the tile size {tile_size}"
        )
    if operation.k.kind is BindingKind.STATIC and operation.k.value > maximum:
        raise ValueError(f"TopK k must be in [0, max_k={maximum}]")

    comparator = "less" if operation.selection == "min" else "greater"
    parameters = _payload_parameters(operation.value_dtype)
    parameters.extend(
        (
            CxxOperator(
                f"::cuda::std::{comparator}<>", Dependency("KeyT"), "compare_op"
            ),
            k,
        )
    )
    if operation.valid_items.kind is not BindingKind.OMITTED:
        parameters.append(
            _count_parameter(
                operation.valid_items, name="num_valid", tile_size=tile_size
            )
        )
    return Algorithm(
        struct_name="detail::WarpBitonicTopK",
        method_name="TopK",
        c_name="warp_bitonic_topk",
        includes=("cub/warp/warp_bitonic_topk.cuh", "cuda/std/functional"),
        template_parameters=tuple(
            TemplateParameter(name)
            for name in ("KeyT", "MAX_K", "LOGICAL_WARP_THREADS", "ValueT")
        ),
        parameters=(tuple(parameters),),
        template_arguments={
            "KeyT": operation.key_dtype,
            "MAX_K": maximum,
            "LOGICAL_WARP_THREADS": width,
            "ValueT": operation.value_dtype
            if operation.value_dtype is not None
            else "::cub::NullType",
            "ITEMS_PER_THREAD": items,
        },
        metadata={
            "scope": "warp",
            "primitive": "topk",
            "selection": operation.selection,
        },
    )
