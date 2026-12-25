# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Shared register payload handling for comparison sorts."""

import math
from numbers import Integral

import numpy as np

from cuda.coop.cutlass._planning import ArgumentBinding, GroupLoweringTarget
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl.typing import Int32, Uint32

from .._compiler import _state, _storage, _types
from .._compiler._types import (
    ALL_PROVIDER_TYPES,
    TYPE_SPECIFICATIONS,
    provider_ffi,
)
from .._temp_storage import TempStorage
from .._thread_data import ThreadData, _make_rmem_tensor

_SCOPE = "cuda.coop.cutlass"
_resolve_type = _types.make_provider_type_resolver(
    scope=_SCOPE, root_scope=_SCOPE, namespace="thread_group"
)


def valid_binding(value, *, feature):
    """Classify an omitted, static, or runtime valid-item count.

    Reject Boolean counts, non-integer runtime values, and unsigned 64-bit
    runtime values. Every accepted runtime count then fits the signed 64-bit
    ABI. Shared planning checks static counts; the checked C++ class checks
    runtime bounds before narrowing to int.
    """

    if value is None:
        return ArgumentBinding.omitted()
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{feature} valid_items must be an integer")
    if isinstance(value, Integral):
        return ArgumentBinding.static(int(value))
    type_specification = TYPE_SPECIFICATIONS.get(
        _types.canonical_dsl_type(value)
    )
    if (
        type_specification is None
        or type_specification.token[0] not in {"i", "u"}
        or type_specification.token == "u64"
    ):
        raise TypeError(
            f"{feature} valid_items requires a signed integer up to 64 bits "
            "or an unsigned integer up to 32 bits"
        )
    return ArgumentBinding.runtime()


def typed_value(value, dtype, *, feature="Merge Sort", sentinel=False):
    """Convert a payload item or sentinel without losing dtype checks.

    NumPy and runtime CuTe scalars must match the payload dtype. Plain Python
    int and float literals convert to it when in range; floats cannot convert
    to integers. Floating dtypes accept infinities. Reject a NaN sentinel when
    its host value is known. Runtime sentinel ordering remains the caller's
    responsibility.
    """

    if isinstance(value, np.generic):
        if _types.canonical_dsl_type(value) is not dtype:
            raise TypeError(
                f"{feature} scalar dtype does not match payload dtype"
            )
        if sentinel:
            value = value.item()
    if sentinel and type(value) is float and math.isnan(value):
        raise ValueError(
            f"cuda.coop.cutlass.{feature} oob_default must not be NaN"
        )
    converted = _types.coerce_plain_scalar(
        value,
        dtype,
        name=f"{feature} oob_default" if sentinel else f"{feature} item",
        scope=_SCOPE,
        allow_nonfinite=True,
    )
    if converted is not _types._NOT_PLAIN_SCALAR:
        return converted
    # Payload resolution already checked the item against its declared dtype,
    # which supplies signedness for raw MLIR integer values.
    if sentinel and _types.canonical_dsl_type(value) is not dtype:
        raise TypeError(
            f"{feature} oob_default dtype does not match keys dtype"
        )
    return dtype(value)


def resolve_payloads(keys, values, *, feature):
    """Resolve element types and items for the sort operands."""
    payloads = [keys] if values is None else [keys, values]
    resolved = [
        _types.resolve_thread_data_value_type(
            payload,
            allowed=ALL_PROVIDER_TYPES,
            feature=feature,
            scope=_SCOPE,
            resolve_type=_resolve_type,
        )
        for payload in payloads
    ]
    return payloads, resolved


def cpp_type(specialization):
    """Spell a CUB sort specialization in declared template order."""
    arguments = []
    for name, value in specialization.ordered_template_arguments:
        if name in {"KeyT", "ValueT"} and value in TYPE_SPECIFICATIONS:
            arguments.append(TYPE_SPECIFICATIONS[value].cpp_type)
        elif isinstance(value, (int, str)) and not isinstance(value, bool):
            arguments.append(str(value))
        else:
            raise TypeError(f"Unsupported sort template argument {name}")
    return f"::cub::{specialization.struct_name}<{', '.join(arguments)}>"


def render_payloads(names, items):
    """Render by-value operands, local arrays and result writes."""
    params, inputs, outputs = [], [], []
    for name, dtype in names:
        cpp = TYPE_SPECIFICATIONS[dtype].cpp_type
        params.extend(f"{cpp} {name}{i}" for i in range(items))
        values = ", ".join(f"{name}{i}" for i in range(items))
        inputs.append(f"  {cpp} {name}[{items}] = {{{values}}};")
        outputs.extend(
            f"  result_{name}[{i}] = {name}[{i}];" for i in range(items)
        )
    return params, inputs, outputs


def emit_sort(
    request, payloads, resolved, controls, *, feature, block_storage=None
):
    """Emit a sort on copied inputs and return fresh register payloads."""
    arguments, parameter_types = [], []
    for dtype, items in resolved:
        arguments.extend(
            typed_value(item, dtype, feature=feature) for item in items
        )
        parameter_types.extend([dtype] * len(items))
    for dtype, value in controls:
        arguments.append(value)
        parameter_types.append(dtype)
    tensors = [
        _make_rmem_tensor(payload.items_per_thread, dtype, payload.alignment)
        for payload, (dtype, _) in zip(payloads, resolved)
    ]
    snapshot = _state.snapshot_active_session_state()
    try:
        _state.register_request(request)
        if request.plan.target is GroupLoweringTarget.CUB_BLOCK:
            if block_storage is None:
                block_storage = TempStorage(auto_sync=True)
            arguments.extend(
                _storage.register_deferred_temp_storage_event(
                    block_storage,
                    primitive_name="merge_sort",
                    requirement_key=request.scratch_requirement_key,
                )
            )
            parameter_types.extend((Uint32, Int32, Int32))
        arguments.extend(tensor.iterator.llvm_ptr for tensor in tensors)
        parameter_types.extend([llvm.PointerType.get(0)] * len(tensors))
        provider_ffi(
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
        return results[0] if len(results) == 1 else results
    except BaseException:
        _state.restore_active_session_state(snapshot)
        raise
