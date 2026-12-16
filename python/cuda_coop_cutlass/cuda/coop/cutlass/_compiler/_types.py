# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Reconcile payload values and the provider's C++ ABI.

Normalize supported numeric dtypes and preserve signedness, width and literal
range checks when converting CuTe and NumPy values for generated CUB calls.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from numbers import Integral, Number
from typing import Any

import numpy as np

from cutlass.base_dsl.typing import (
    BFloat16,
    Float16,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
)

from .._thread_data import ThreadData

ROOT_SCOPE = "cuda.coop.cutlass"


@dataclass(frozen=True)
class TypeSpecification:
    """Describe a scalar type for the C++ wrapper and its symbol."""

    cpp_type: str
    token: str
    width_bits: int
    zero_literal: str


@dataclass(frozen=True)
class BundleRenderer:
    """Associate a provider kind with its source and scratch requirements.

    The renderer supplies includes, header lookup paths, and C++ wrapper text.
    Its optional ``scratch_layout_probe`` callback returns a layout query
    when a request needs storage, or ``None`` for a storage-free request.
    """

    include_lines: tuple[str, ...]
    cccl_headers: tuple[tuple[str, str], ...]
    render: Callable[[Any], list[str]]
    scratch_layout_probe: Callable[[Any], ScratchLayoutProbe | None] | None = (
        None
    )


@dataclass(frozen=True)
class ScratchLayout:
    """Record a compiled C++ scratch size and alignment, both in bytes.

    The probe decoder validates these values before allocation planning uses
    them. This record does not allocate storage or select a sharing policy.
    """

    size_in_bytes: int
    alignment: int


@dataclass(frozen=True)
class ScratchLayoutProbe:
    """Describe a C++ layout query and the calls that will consume it.

    ``requirement_key`` joins traced uses to the result. ``size_expression``
    and ``alignment_expression`` are C++ constant expressions evaluated in the
    provider translation unit. Several keys may refer to the same expressions;
    the compiler only needs to evaluate that expression pair once.
    """

    requirement_key: Hashable
    size_expression: str
    alignment_expression: str


@dataclass(frozen=True)
class DeferredTempStorageEvent:
    """Keep one traced call's scratch operands until finalization.

    ``kernel_op`` and ``temp_storage`` identify the kernel and descriptor that
    own the allocation. ``requirement_key`` selects its compiled C++ layout.
    Sharing, synchronization, and capacity fields capture descriptor policy
    at the call. The planner checks that later uses retain the same policy.
    A typed reservation supplies ``reservation_layout`` directly instead of
    a C++ layout probe.

    ``smem_addr_placeholder`` and ``size_placeholder`` are MLIR values to
    replace after allocation. ``kernel_name``, ``primitive_name``, and
    ``location`` identify the use in diagnostics. An event represents a traced
    call site, not each runtime execution of a loop containing that call.
    """

    kernel_op: Any
    kernel_name: str
    temp_storage: Any
    primitive_name: str
    requirement_key: Hashable
    sharing: str
    auto_sync: bool
    capacity_size_in_bytes: int | None
    capacity_alignment: int | None
    smem_addr_placeholder: Any
    size_placeholder: Any
    location: str
    reservation_layout: ScratchLayout | None = None
    release_itemsize: int | None = None


@dataclass(frozen=True)
class DeferredTempStorageBinding:
    """Assign one traced call a slice within a descriptor's allocation.

    ``byte_offset_in_bytes`` is relative to the allocation base. The byte size
    and alignment describe the slice available to ``event``. Shared bindings
    use the whole allocation; exclusive bindings use their own C++ layout.
    """

    event: DeferredTempStorageEvent
    byte_offset_in_bytes: int
    size_in_bytes: int
    alignment: int


@dataclass(frozen=True)
class DeferredTempStoragePlan:
    """Collect all scratch uses of one descriptor in one kernel.

    ``size_in_bytes`` and ``alignment`` describe the allocation to insert at
    kernel entry. ``bindings`` maps its slices back to traced call operands.
    The same descriptor used in another kernel receives a separate plan.
    """

    kernel_op: Any
    kernel_name: str
    temp_storage: Any
    size_in_bytes: int
    alignment: int
    bindings: tuple[DeferredTempStorageBinding, ...]


TYPE_SPECIFICATIONS: dict[type, TypeSpecification] = {
    Int8: TypeSpecification("signed char", "i8", 8, "0"),
    Uint8: TypeSpecification("unsigned char", "u8", 8, "0u"),
    Int16: TypeSpecification("short", "i16", 16, "0"),
    Uint16: TypeSpecification("unsigned short", "u16", 16, "0u"),
    Int32: TypeSpecification("int", "i32", 32, "0"),
    Uint32: TypeSpecification("unsigned int", "u32", 32, "0u"),
    Int64: TypeSpecification("long long", "i64", 64, "0ll"),
    Uint64: TypeSpecification("unsigned long long", "u64", 64, "0ull"),
    Float16: TypeSpecification("__half", "f16", 16, "__half{}"),
    BFloat16: TypeSpecification("__nv_bfloat16", "bf16", 16, "__nv_bfloat16{}"),
    Float32: TypeSpecification("float", "f32", 32, "0.0f"),
    Float64: TypeSpecification("double", "f64", 64, "0.0"),
}
ALL_PROVIDER_TYPES = frozenset(TYPE_SPECIFICATIONS)
FLOAT_VALUE_TYPES = frozenset({Float16, BFloat16, Float32, Float64})
INTEGER_VALUE_TYPES = ALL_PROVIDER_TYPES - FLOAT_VALUE_TYPES
ORDINARY_PROVIDER_TYPES = {
    int: Int32,
    float: Float32,
    np.int8: Int8,
    np.uint8: Uint8,
    np.int16: Int16,
    np.uint16: Uint16,
    np.int32: Int32,
    np.uint32: Uint32,
    np.int64: Int64,
    np.uint64: Uint64,
    np.float16: Float16,
    np.float32: Float32,
    np.float64: Float64,
}
try:
    # NumPy has no bfloat16; the optional ml_dtypes package provides one.
    import ml_dtypes
except ImportError:
    pass
else:
    ORDINARY_PROVIDER_TYPES[ml_dtypes.bfloat16] = BFloat16
_NUMPY_PROVIDER_TYPES = {
    np.dtype(dtype): value_type
    for dtype, value_type in ORDINARY_PROVIDER_TYPES.items()
    if issubclass(dtype, np.generic)
}
PROVIDER_TYPE_NAMES = {
    value_type: value_type.__name__.lower()
    for value_type in TYPE_SPECIFICATIONS
}
_INTEGER_TYPE_TOKENS = frozenset(
    TYPE_SPECIFICATIONS[value_type].token for value_type in INTEGER_VALUE_TYPES
)
_FLOAT_TYPE_TOKENS = frozenset(
    TYPE_SPECIFICATIONS[value_type].token for value_type in FLOAT_VALUE_TYPES
)
_FLOAT_IR_TYPES = {
    TYPE_SPECIFICATIONS[value_type].token: value_type
    for value_type in FLOAT_VALUE_TYPES
}
# C++ passes __half and __nv_bfloat16 by value as two-byte aggregates, while
# CuTe passes Float16 and BFloat16 as scalars. The two calling conventions
# differ, so both sides of every extern call carry these types as Uint16 bit
# patterns. _rendering.py emits the matching C++ side.
BIT_CARRIED_TYPES = frozenset({Float16, BFloat16})


def abi_type(value_type: Any) -> Any:
    """Return the type an extern call uses for a provider parameter type."""

    return Uint16 if value_type in BIT_CARRIED_TYPES else value_type


def to_abi(value: Any, value_type: Any) -> Any:
    """Reinterpret a bit-carried value as its Uint16 pattern."""

    if value_type not in BIT_CARRIED_TYPES:
        return value
    from cutlass._mlir.dialects import arith

    scalar = value_type(value)
    # CuTe caches floating constants by value, so +0.0 and -0.0 share
    # a cache entry. Materialize a literal zero directly in the ABI type.
    if isinstance(scalar.value, float) and scalar.value == 0.0:
        return Uint16(0x8000 if math.copysign(1.0, scalar.value) < 0 else 0)
    bits = arith.bitcast(Uint16.mlir_type, scalar.ir_value())
    return Uint16(bits)


def from_abi(value: Any, value_type: Any) -> Any:
    """Reinterpret a Uint16 pattern as the bit-carried type."""

    if value_type not in BIT_CARRIED_TYPES:
        return value
    from cutlass._mlir.dialects import arith

    return value_type(
        arith.bitcast(value_type.mlir_type, Uint16(value).ir_value())
    )


def provider_ffi(
    *, name: str, params_types: list[Any], return_type: Any = None
) -> Callable[..., Any]:
    """Declare an extern wrapper call that bit-carries 16-bit floats.

    Parameter and return types that are not in ``BIT_CARRIED_TYPES``,
    including pointer IR types, pass through unchanged.
    """

    from cutlass.cute.ffi import ffi

    call = ffi(
        name=name,
        params_types=[abi_type(t) for t in params_types],
        return_type=abi_type(return_type),
    )

    def invoke(*arguments: Any) -> Any:
        result = call(
            *(
                to_abi(argument, value_type)
                for argument, value_type in zip(
                    arguments, params_types, strict=True
                )
            )
        )
        return from_abi(result, return_type)

    return invoke


# NumPy has no bfloat16; its largest finite value is (2 - 2**-7) * 2**127.
FLOAT_LIMITS = {
    Float16: float(np.finfo(np.float16).max),
    BFloat16: (2 - 2**-7) * 2.0**127,
    Float32: float(np.finfo(np.float32).max),
    Float64: float(np.finfo(np.float64).max),
}
_NOT_PLAIN_SCALAR = object()


def supported_names(types: frozenset[type]) -> str:
    return "/".join(sorted(t.__name__ for t in types))


def coerce_plain_scalar(
    value: Any,
    value_type: type,
    *,
    name: str,
    scope: str,
    allow_nonfinite: bool,
    convert: bool = True,
) -> Any:
    """Validate and optionally cast a Python or NumPy numeric literal.

    Lowerings call this before forming typed wrapper arguments. A Python
    literal has no fixed-width compiler dtype, so it must be checked against
    the destination type before conversion can discard high bits.

    Check the destination range and the requested nonfinite policy. Normal
    floating-point rounding can still occur. Return a sentinel for other
    scalar objects so their declared dtype can be checked separately.

    Parameters
    ----------
    value : object
        Candidate host literal. Exact Python int/float and NumPy numeric
        scalars matching the destination dtype enter this path. Other
        typed values use the separate dtype checks.
    value_type : type
        Supported CUTLASS scalar type required by the wrapper parameter.
    name : str
        Argument name or operation detail for a conversion diagnostic.
    scope : str
        Qualified operation prefix used in diagnostics.
    allow_nonfinite : bool
        Whether floating-point infinities and NaNs are accepted.
    convert : bool
        Whether to build the CUTLASS scalar after checking its range. False
        returns the original Python literal after the same checks.

    Returns
    -------
    object
        Converted scalar, validated original literal when convert is false,
        or ``_NOT_PLAIN_SCALAR`` when the input needs separate dtype checks.
    """

    if isinstance(value, (np.integer, np.floating)) or (
        isinstance(value, np.generic) and value.dtype in _NUMPY_PROVIDER_TYPES
    ):
        if canonical_dsl_type(value) is not value_type:
            return _NOT_PLAIN_SCALAR
        if (
            convert
            and value_type in BIT_CARRIED_TYPES
            and (allow_nonfinite or np.isfinite(value))
        ):
            # Going through a floating-point constant can quiet signaling
            # NaNs or conflate signed zeros. Preserve the bits in the IR.
            from ._state import _active_trace_module_op

            if _active_trace_module_op() is not None:
                return from_abi(int(value.view(np.uint16)), value_type)
        value = value.item()
    token = TYPE_SPECIFICATIONS[value_type].token
    if type(value) is int:
        if token in _FLOAT_TYPE_TOKENS:
            limit = FLOAT_LIMITS[value_type]
            if not -limit <= value <= limit:
                raise ValueError(
                    f"{scope}.{name}={value} is not representable in "
                    f"{value_type.__name__}"
                )
            return value_type(value) if convert else value
        if token not in _INTEGER_TYPE_TOKENS:
            raise TypeError(
                f"{scope}.{name} dtype does not match {value_type.__name__}"
            )
        bits = int(token.lstrip("iu"))
        lower = 0 if token.startswith("u") else -(1 << (bits - 1))
        upper = (
            (1 << bits) - 1 if token.startswith("u") else (1 << (bits - 1)) - 1
        )
        if not lower <= value <= upper:
            raise ValueError(
                f"{scope}.{name}={value} is not representable in "
                f"{value_type.__name__}"
            )
        return value_type(value) if convert else value
    if type(value) is float:
        if token not in _FLOAT_TYPE_TOKENS:
            raise TypeError(
                f"{scope}.{name} dtype does not match {value_type.__name__}"
            )
        if not allow_nonfinite and not math.isfinite(value):
            raise ValueError(f"{scope}.{name} must be finite")
        limit = FLOAT_LIMITS[value_type]
        if math.isfinite(value) and abs(value) > limit:
            raise ValueError(
                f"{scope}.{name}={value} is not representable in "
                f"{value_type.__name__}"
            )
        return value_type(value) if convert else value
    return _NOT_PLAIN_SCALAR


def as_provider_scalar(value: Any, value_type: type, *, name: str) -> Any:
    """Validate host scalars and wrap device values in their resolved type.

    Accept Python literals and matching NumPy scalars through
    ``coerce_plain_scalar``. CuTe values and raw IR operands use the
    caller's resolved provider type, which supplies signedness for raw IR.
    """
    plain = coerce_plain_scalar(
        value, value_type, name=name, scope=ROOT_SCOPE, allow_nonfinite=True
    )
    if plain is not _NOT_PLAIN_SCALAR:
        return plain
    if isinstance(value, (Number, np.generic)):
        raise TypeError(
            f"{ROOT_SCOPE}.{name} host scalar of type {type(value).__name__} "
            f"does not match {value_type.__name__}"
        )
    return value_type(value)


def as_valid_items_arg(value: Any, *, scope: str) -> Any:
    """Convert a runtime count to the provider's signed 32-bit ABI.

    Check wide DSL values before narrowing. An out-of-range value becomes -1
    so the generated provider trap rejects it instead of accepting a wrapped
    count. Reject invalid host integers directly. An omitted count has no
    extern argument, so callers should not pass None. If None does arrive,
    return -1 so the provider trap rejects it.
    """

    if value is None:
        return Int32(-1)
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{scope} valid_items must have an integer dtype")
    if isinstance(value, Integral):
        if not 0 <= int(value) <= (1 << 31) - 1:
            raise ValueError(
                f"{scope} valid_items must be between 0 and 2147483647"
            )
        return Int32(int(value))
    if isinstance(value, Int32):
        return value
    value_type = canonical_dsl_type(value)
    if value_type not in INTEGER_VALUE_TYPES:
        raise TypeError(f"{scope} valid_items must have an integer dtype")
    if value_type in {Int8, Uint8, Int16, Uint16}:
        return Int32(value)

    from cutlass._mlir.dialects import arith

    # Preserve the range check in the source width. The provider rejects -1;
    # otherwise a wide count could wrap into an apparently valid Int32 count.
    in_range = value <= value_type((1 << 31) - 1)
    if value_type is Int64:
        in_range = in_range & (value >= value_type(0))
    return Int32(
        arith.select(
            in_range.ir_value(),
            Int32(value).ir_value(),
            Int32(-1).ir_value(),
        )
    )


def resolve_thread_data_value_type(
    value: ThreadData,
    *,
    allowed: frozenset[type],
    feature: str,
    scope: str,
    resolve_type: Callable[..., type],
    supported_types: frozenset[type] = ALL_PROVIDER_TYPES,
) -> tuple[type, tuple[Any, ...]]:
    """Resolve initialized payload items to one supported provider dtype.

    With declared metadata, convert Python literals and require typed items
    to agree. The declared dtype can supply signedness for a raw integer IR
    value of matching width. Without metadata, infer from all items and
    require a homogeneous type.
    """

    values = value.values(feature)
    if value.dtype is not None:
        if not isinstance(value.dtype, (type, np.dtype)):
            raise TypeError(
                f"{scope}.{feature} ThreadData dtype must be a scalar type"
            )
        value_type = resolve_type(value.dtype, allowed=allowed, feature=feature)
        converted: list[Any] = []
        for idx, item in enumerate(values):
            plain_item = coerce_plain_scalar(
                item,
                value_type,
                name=f"{feature} ThreadData item {idx}",
                scope=scope,
                allow_nonfinite=True,
            )
            if plain_item is not _NOT_PLAIN_SCALAR:
                converted.append(plain_item)
                continue
            try:
                item_type = resolve_type(
                    item,
                    allowed=supported_types,
                    feature=feature,
                )
            except TypeError as exc:
                if _signless_integer_item_matches_dtype(item, value_type):
                    converted.append(item)
                    continue
                raise TypeError(
                    f"{scope}.{feature} ThreadData item {idx} type "
                    "cannot be reconciled with declared dtype"
                ) from exc
            except NotImplementedError as exc:
                raise TypeError(
                    f"{scope}.{feature} ThreadData item {idx} type "
                    "cannot be reconciled with declared dtype"
                ) from exc
            if item_type is not value_type:
                raise TypeError(
                    f"{scope}.{feature} ThreadData dtype does not match "
                    "initialized item types"
                )
            converted.append(item)
        return value_type, tuple(converted)

    value_type = resolve_type(values[0], allowed=allowed, feature=feature)
    for item in values[1:]:
        item_type = resolve_type(item, allowed=allowed, feature=feature)
        if item_type is not value_type:
            raise TypeError(
                f"{scope}.{feature} ThreadData requires homogeneous item types"
            )
    return value_type, values


def _signless_integer_item_matches_dtype(item: Any, value_type: type) -> bool:
    """Match raw IR width when dtype metadata supplies signedness."""

    if value_type not in INTEGER_VALUE_TYPES:
        return False
    if getattr(item, "signed", None) is not None:
        return False
    mlir_type = getattr(item, "type", None)
    if mlir_type is None:
        return False
    return str(mlir_type) == f"i{TYPE_SPECIFICATIONS[value_type].width_bits}"


def thread_data_output_dtype(value: ThreadData, value_type: type) -> Any:
    return value.dtype if value.dtype is not None else value_type


def canonical_dsl_type(
    value: Any,
    *,
    scope: str = ROOT_SCOPE,
    root_scope: str = ROOT_SCOPE,
) -> type:
    """Resolve values, dtype tokens, and typed IR to a CUTLASS type.

    Raise TypeError for raw i8/i16/i32/i64 values without signedness instead
    of guessing. Return the Python type of other unsupported values so the
    caller can issue an operation-specific diagnostic.
    """

    if isinstance(value, type) and value in TYPE_SPECIFICATIONS:
        return value

    if isinstance(value, np.dtype):
        ordinary_type = _NUMPY_PROVIDER_TYPES.get(value)
        if ordinary_type is not None:
            return ordinary_type

    if isinstance(value, np.generic) or (
        isinstance(value, type) and issubclass(value, np.generic)
    ):
        dtype = (
            value.dtype if isinstance(value, np.generic) else np.dtype(value)
        )
        ordinary_type = _NUMPY_PROVIDER_TYPES.get(dtype)
        if ordinary_type is not None:
            return ordinary_type

    if isinstance(value, type):
        ordinary_type = ORDINARY_PROVIDER_TYPES.get(value)
        if ordinary_type is not None:
            return ordinary_type

    value_type = type(value)
    ordinary_type = ORDINARY_PROVIDER_TYPES.get(value_type)
    if ordinary_type is not None:
        return ordinary_type
    if value_type in TYPE_SPECIFICATIONS:
        return value_type

    dsl_dtype = getattr(value, "dtype", None)
    if isinstance(dsl_dtype, type) and dsl_dtype in TYPE_SPECIFICATIONS:
        return dsl_dtype

    mlir_type = getattr(value, "type", None)
    if mlir_type is None:
        return value_type

    ty_str = str(mlir_type)
    signed = getattr(value, "signed", None)
    is_float = bool(getattr(value, "is_float", False))

    if is_float:
        return _FLOAT_IR_TYPES.get(ty_str, value_type)

    if ty_str in {"i8", "i16", "i32", "i64"} and signed is None:
        raise TypeError(
            f"{scope} provider cannot infer integer signedness; "
            f"pass a {root_scope}.ThreadData value, a CUDA DSL typing class, "
            "or a value with signed=True/False"
        )
    integer_types = {
        "i8": (Int8, Uint8),
        "i16": (Int16, Uint16),
        "i32": (Int32, Uint32),
        "i64": (Int64, Uint64),
    }
    if ty_str in integer_types and isinstance(signed, bool):
        return integer_types[ty_str][0 if signed else 1]
    return value_type


def resolve_provider_type(
    value: Any,
    *,
    allowed: frozenset[type],
    feature: str,
    root_scope: str,
    namespace: str,
    canonical_type: Callable[[Any], type],
) -> type:
    """Check the dtype against the operation's supported provider types."""

    value_type = canonical_type(value)
    if value_type not in TYPE_SPECIFICATIONS or value_type not in allowed:
        raise NotImplementedError(
            f"{root_scope}.{namespace} provider {feature} supports "
            f"{supported_names(allowed)} only"
        )
    return value_type


def make_provider_type_resolver(
    *,
    scope: str,
    root_scope: str,
    namespace: str,
) -> Callable[..., type]:
    """Bind operation names for consistent type diagnostics."""

    def resolve_type(
        value: Any,
        *,
        allowed: frozenset[type],
        feature: str,
    ) -> type:
        return resolve_provider_type(
            value,
            allowed=allowed,
            feature=feature,
            root_scope=root_scope,
            namespace=namespace,
            canonical_type=lambda value: canonical_dsl_type(
                value,
                scope=scope,
                root_scope=root_scope,
            ),
        )

    return resolve_type


__all__ = [
    "ALL_PROVIDER_TYPES",
    "BIT_CARRIED_TYPES",
    "FLOAT_LIMITS",
    "FLOAT_VALUE_TYPES",
    "INTEGER_VALUE_TYPES",
    "ORDINARY_PROVIDER_TYPES",
    "PROVIDER_TYPE_NAMES",
    "ROOT_SCOPE",
    "TYPE_SPECIFICATIONS",
    "_NOT_PLAIN_SCALAR",
    "BundleRenderer",
    "DeferredTempStorageBinding",
    "DeferredTempStorageEvent",
    "DeferredTempStoragePlan",
    "ScratchLayout",
    "ScratchLayoutProbe",
    "TypeSpecification",
    "Uint8",
    "Uint32",
    "Uint64",
    "abi_type",
    "as_provider_scalar",
    "as_valid_items_arg",
    "canonical_dsl_type",
    "coerce_plain_scalar",
    "from_abi",
    "make_provider_type_resolver",
    "provider_ffi",
    "resolve_provider_type",
    "resolve_thread_data_value_type",
    "supported_names",
    "thread_data_output_dtype",
    "to_abi",
]
