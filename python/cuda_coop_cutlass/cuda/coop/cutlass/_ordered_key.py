# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Ordered keys turn floating-point values into unsigned integers in key order.

Unsigned comparison on the result orders values from negative to positive:

.. list-table::
   :header-rows: 1
   :widths: 36 32 32

   * - Floating-point type
     - Ordered key type
     - ``dtype`` for ``from_ordered_key``
   * - ``Float16``
     - ``Uint16``
     - ``cutlass.Float16``
   * - ``BFloat16``
     - ``Uint16``
     - ``cutlass.BFloat16``
   * - ``Float32``
     - ``Uint32``
     - Optional
   * - ``Float64``
     - ``Uint64``
     - Optional

:func:`~cuda.coop.cutlass.to_ordered_key` flips the sign bit of a value whose
sign bit is clear, and flips every bit of a value whose sign bit is set.
:func:`~cuda.coop.cutlass.from_ordered_key` turns an ordered key back into its
floating-point value. Both take one scalar or a payload inside a kernel or a
``@cute.jit`` function.

This kernel ranks ``Float32`` keys by their high four ordered bits and restores
the original keys from their ordered form:

`Full example and test on GitHub
<https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_ordered_key_documentation.py>`__

.. literalinclude::
    ../../../python/cuda_coop_cutlass/tests/runtime/test_ordered_key_documentation.py
    :language: python
    :start-after: # cutlass-ordered-key-example-begin
    :end-before: # cutlass-ordered-key-example-end
    :dedent: 4
"""

# Implementation notes.
#
# Emit inline MLIR bitwise conversions between floating-point scalars or
# payloads and their unsigned bit-ordered keys.
#
# Pure integer operations preserve signaling-NaN payloads and signed zeros
# without generating an NVRTC provider wrapper. Because CuTe caches floating
# constants by numeric equality, literal +0.0 and -0.0 share an IR constant;
# _raw_float_bits materializes literal zero patterns directly as unsigned
# integers before bit-twiddling.

from __future__ import annotations

import math
from typing import Any, TypeVar

from cutlass.base_dsl.common import DSLRuntimeError
from cutlass.base_dsl.typing import (
    BFloat16,
    Float16,
    Float32,
    Float64,
    Uint16,
    Uint32,
    Uint64,
)

from ._compiler import _state, _types
from ._thread_data import ThreadData, _as_payload
from ._typing import CompilerScalarLike, _RegisterPayload
from ._validation import _is_dtype_selector

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None  # type: ignore[assignment]

_SCOPE = "cuda.coop.cutlass"
_ORDERED_UINT_TYPES = frozenset({Uint16, Uint32, Uint64})
_FLOAT_TO_UINT: dict[type, type] = {
    Float16: Uint16,
    BFloat16: Uint16,
    Float32: Uint32,
    Float64: Uint64,
}
_UINT_DEFAULT_FLOAT: dict[type, type | None] = {
    Uint16: None,
    Uint32: Float32,
    Uint64: Float64,
}
_NP_UINT_VIEWS = (
    {}
    if np is None
    else {
        16: np.uint16,
        32: np.uint32,
        64: np.uint64,
    }
)
_resolve_type = _types.make_provider_type_resolver(
    scope=_SCOPE, root_scope=_SCOPE, namespace="ordered_key"
)

_FloatScalarT = TypeVar(
    "_FloatScalarT",
    bound="float | np.float16 | np.float32 | np.float64 | CompilerScalarLike",
)
_UintKeyT = TypeVar(
    "_UintKeyT",
    bound="np.uint16 | np.uint32 | np.uint64 | CompilerScalarLike",
)


def _float32_to_bfloat16_bits(value: float) -> int:
    """Encode a Python float as IEEE round-to-nearest-even BFloat16 bits."""

    assert np is not None
    bits32 = int(np.float32(value).view(np.uint32))
    if (bits32 & 0x7FFFFFFF) > 0x7F800000:
        return ((bits32 >> 16) | 0x0040) & 0xFFFF
    lsb = (bits32 >> 16) & 1
    rounded = (bits32 + 0x7FFF + lsb) & 0xFFFFFFFF
    return (rounded >> 16) & 0xFFFF


def _raw_float_bits(item: Any, float_type: type, uint_type: type) -> Any:
    """Extract the raw unsigned IR bits of a validated floating-point item."""

    from cutlass._mlir.dialects import arith

    width = _types.TYPE_SPECIFICATIONS[float_type].width_bits
    high_bit = 1 << (width - 1)
    if np is not None and isinstance(item, np.generic):
        raw_int = int(item.view(_NP_UINT_VIEWS[width]))
        return uint_type(raw_int).ir_value()
    if type(item) is float:
        if float_type is BFloat16:
            raw_int = _float32_to_bfloat16_bits(item)
        elif float_type is Float16:
            raw_int = int(np.float16(item).view(np.uint16))
        elif float_type is Float32:
            raw_int = int(np.float32(item).view(np.uint32))
        else:
            raw_int = int(np.float64(item).view(np.uint64))
        return uint_type(raw_int).ir_value()
    scalar = float_type(item)
    literal = getattr(scalar, "value", None)
    if isinstance(literal, float) and literal == 0.0:
        raw_int = high_bit if math.copysign(1.0, literal) < 0 else 0
        return uint_type(raw_int).ir_value()
    return arith.bitcast(uint_type.mlir_type, scalar.ir_value())


def _raw_uint_bits(item: Any, uint_type: type) -> Any:
    """Extract the raw unsigned IR bits of a validated ordered-key item."""

    if np is not None and isinstance(item, np.generic):
        width = _types.TYPE_SPECIFICATIONS[uint_type].width_bits
        return uint_type(int(item.view(_NP_UINT_VIEWS[width]))).ir_value()
    return uint_type(item).ir_value()


def _encode_ordered_item(
    item: Any,
    *,
    float_type: type,
    uint_type: type,
    signed_zero: bool,
) -> Any:
    """Apply the IEEE-754 total-order bit transformation to one item."""

    from cutlass._mlir.dialects import arith

    width = _types.TYPE_SPECIFICATIONS[float_type].width_bits
    raw = _raw_float_bits(item, float_type, uint_type)
    if not signed_zero:
        mag_mask = uint_type((1 << (width - 1)) - 1).ir_value()
        zero = uint_type(0).ir_value()
        is_zero = arith.cmpi(
            arith.CmpIPredicate.eq, arith.andi(raw, mag_mask), zero
        )
        raw = arith.select(is_zero, zero, raw)
    shift = uint_type(width - 1).ir_value()
    high = uint_type(1 << (width - 1)).ir_value()
    sign_mask = arith.shrsi(raw, shift)
    flip_mask = arith.ori(sign_mask, high)
    return uint_type(arith.xori(raw, flip_mask))


def _decode_ordered_item(
    item: Any,
    *,
    uint_type: type,
    float_type: type,
) -> Any:
    """Invert the IEEE-754 total-order bit transformation on one item."""

    from cutlass._mlir.dialects import arith

    width = _types.TYPE_SPECIFICATIONS[uint_type].width_bits
    ordered = _raw_uint_bits(item, uint_type)
    ones = uint_type((1 << width) - 1).ir_value()
    shift = uint_type(width - 1).ir_value()
    high = uint_type(1 << (width - 1)).ir_value()
    inverted = arith.xori(ordered, ones)
    unflip_mask = arith.ori(arith.shrsi(inverted, shift), high)
    raw = arith.xori(ordered, unflip_mask)
    return float_type(arith.bitcast(float_type.mlir_type, raw))


def _validate_float_literal(item: Any, float_type: type, *, name: str) -> None:
    """Check representability without changing signed zeros or NaN bits."""

    _types.coerce_plain_scalar(
        item,
        float_type,
        name=name,
        scope=_SCOPE,
        allow_nonfinite=True,
        convert=False,
    )


def _resolve_float_items(
    value: Any,
) -> tuple[type, tuple[Any, ...], ThreadData[Any] | None]:
    """Validate a floating-point scalar or payload without quieting bits."""

    adapted = _as_payload(
        value, primitive="to_ordered_key", name="keys", allow_scalar=True
    )
    if isinstance(adapted, ThreadData):
        items = adapted.values("to_ordered_key")
        if adapted.dtype is not None:
            if not _is_dtype_selector(adapted.dtype):
                raise TypeError(
                    f"{_SCOPE}.to_ordered_key ThreadData dtype must be a "
                    "scalar type"
                )
            float_type = _resolve_type(
                adapted.dtype,
                allowed=_types.FLOAT_VALUE_TYPES,
                feature="to_ordered_key",
            )
            validated: list[Any] = []
            for idx, item in enumerate(items):
                if isinstance(item, bool) or (
                    np is not None and isinstance(item, np.bool_)
                ):
                    raise TypeError(
                        f"{_SCOPE}.to_ordered_key ThreadData item {idx} "
                        "cannot be reconciled with declared dtype"
                    )
                if type(item) in {int, float} or (
                    np is not None
                    and isinstance(item, np.generic)
                    and _types.canonical_dsl_type(item) is float_type
                ):
                    _validate_float_literal(
                        item,
                        float_type,
                        name=f"to_ordered_key ThreadData item {idx}",
                    )
                    validated.append(
                        float_type(item) if type(item) is int else item
                    )
                    continue
                item_type = _resolve_type(
                    item,
                    allowed=_types.ALL_PROVIDER_TYPES,
                    feature="to_ordered_key",
                )
                if item_type is not float_type:
                    raise TypeError(
                        f"{_SCOPE}.to_ordered_key ThreadData dtype does not "
                        "match initialized item types"
                    )
                validated.append(item)
            return float_type, tuple(validated), adapted

        float_type = _resolve_type(
            items[0],
            allowed=_types.FLOAT_VALUE_TYPES,
            feature="to_ordered_key",
        )
        for item in items[1:]:
            item_type = _resolve_type(
                item,
                allowed=_types.FLOAT_VALUE_TYPES,
                feature="to_ordered_key",
            )
            if item_type is not float_type:
                raise TypeError(
                    f"{_SCOPE}.to_ordered_key ThreadData requires homogeneous "
                    "item types"
                )
        for idx, item in enumerate(items):
            if type(item) is float:
                _validate_float_literal(
                    item,
                    float_type,
                    name=f"to_ordered_key ThreadData item {idx}",
                )
        return float_type, items, adapted

    if isinstance(adapted, bool) or (
        np is not None and isinstance(adapted, np.bool_)
    ):
        raise TypeError(
            f"{_SCOPE}.to_ordered_key keys must have a floating-point type"
        )
    float_type = _resolve_type(
        adapted,
        allowed=_types.FLOAT_VALUE_TYPES,
        feature="to_ordered_key",
    )
    if type(adapted) is float:
        _validate_float_literal(adapted, float_type, name="to_ordered_key keys")
    return float_type, (adapted,), None


def _resolve_target_float_dtype(dtype: Any) -> type | None:
    """Validate an optional target floating-point dtype selector."""

    if dtype is None:
        return None
    if not _is_dtype_selector(dtype):
        raise TypeError(
            f"{_SCOPE}.from_ordered_key dtype must be a floating-point "
            "scalar type"
        )
    resolved = _types.canonical_dsl_type(dtype, scope=_SCOPE, root_scope=_SCOPE)
    if resolved not in _types.FLOAT_VALUE_TYPES:
        raise TypeError(
            f"{_SCOPE}.from_ordered_key dtype must be Float16, BFloat16, "
            "Float32 or Float64"
        )
    return resolved


def _resolve_ordered_uint_items(
    value: Any,
) -> tuple[type, tuple[Any, ...], ThreadData[Any] | None]:
    """Validate a 16-, 32-, or 64-bit unsigned ordered-key scalar or payload."""

    adapted = _as_payload(
        value, primitive="from_ordered_key", name="keys", allow_scalar=True
    )
    if isinstance(adapted, ThreadData):
        uint_type, items = _types.resolve_thread_data_value_type(
            adapted,
            allowed=_ORDERED_UINT_TYPES,
            feature="from_ordered_key",
            scope=_SCOPE,
            resolve_type=_resolve_type,
        )
        return uint_type, items, adapted

    if (
        type(adapted) is int
        or isinstance(adapted, bool)
        or (np is not None and isinstance(adapted, np.bool_))
    ):
        raise TypeError(
            f"{_SCOPE}.from_ordered_key scalar keys must have type Uint16, "
            "Uint32 or Uint64"
        )
    uint_type = _resolve_type(
        adapted,
        allowed=_ORDERED_UINT_TYPES,
        feature="from_ordered_key",
    )
    return uint_type, (adapted,), None


def to_ordered_key(
    keys: ThreadData[_FloatScalarT] | _RegisterPayload | _FloatScalarT,
    /,
    *,
    signed_zero: bool = True,
) -> ThreadData | Any:
    """Convert floating-point keys to unsigned integers in total key order.

    Parameters
    ----------
    keys : scalar, ThreadData, CuTe register tensor or TensorSSA
        One floating-point key or a payload of keys, inside a kernel or a
        ``@cute.jit`` function. The element type is ``Float16``,
        ``BFloat16``, ``Float32`` or ``Float64``. For scalars and payloads
        with an inferred element type, Python ``float`` selects ``Float32``.
        A finite literal must fit the selected type. Integer scalars and
        payloads with an integer element type are rejected when the kernel
        is compiled.

        A register tensor or ``TensorSSA`` is read as a payload, and the
        result is a ``ThreadData``.
    signed_zero : bool, optional
        A Python ``bool``. ``True``, the default, keeps ``-0.0`` distinct
        from ``+0.0`` and orders ``-0.0`` right before ``+0.0``, so
        :func:`~cuda.coop.cutlass.from_ordered_key` restores the sign of
        zero. ``False`` maps ``-0.0`` to the ordered key of ``+0.0`` so the
        two zeros compare equal.

    Returns
    -------
    CuTe unsigned scalar or cuda.coop.cutlass.ThreadData
        ``Uint16`` for ``Float16`` and ``BFloat16``, ``Uint32`` for
        ``Float32``, and ``Uint64`` for ``Float64``. A scalar gives a scalar.
        A payload gives a new payload with the same item count and alignment,
        and ``keys`` keeps its values.

    Notes
    -----
    With ``signed_zero=True``, unsigned ``<`` on the result matches IEEE-754
    ``totalOrder``: negative NaNs come before negative infinity, negative
    finite values come before ``-0.0``, ``-0.0`` comes before ``+0.0``,
    positive finite values come before positive infinity, and positive NaNs
    come last. NaN sign and payload bits are preserved.

    Examples
    --------
    ``rank_ordered_floats`` converts ``Float32`` keys to ``Uint32`` so
    :func:`~cuda.coop.cutlass.radix_rank_keys` can rank them by their high
    four bits, then converts them back with
    :func:`~cuda.coop.cutlass.from_ordered_key`.

    `Full example and test on GitHub
    <https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_ordered_key_documentation.py>`__

    .. literalinclude::
        ../../../python/cuda_coop_cutlass/tests/runtime/test_ordered_key_documentation.py
        :language: python
        :start-after: # cutlass-ordered-key-example-begin
        :end-before: # cutlass-ordered-key-example-end
        :dedent: 4
    """

    if not isinstance(signed_zero, bool):
        raise TypeError(
            f"{_SCOPE}.to_ordered_key signed_zero must be a compile-time bool"
        )
    float_type, items, payload = _resolve_float_items(keys)
    if _state._active_trace_module_op() is None:
        raise DSLRuntimeError(
            f"{_SCOPE}.to_ordered_key requires an active CuTe trace"
        )
    uint_type = _FLOAT_TO_UINT[float_type]
    encoded = [
        _encode_ordered_item(
            item,
            float_type=float_type,
            uint_type=uint_type,
            signed_zero=signed_zero,
        )
        for item in items
    ]
    if payload is None:
        return encoded[0]
    return ThreadData(
        payload.items_per_thread,
        dtype=uint_type,
        values=encoded,
        alignment=payload.alignment,
    )


def from_ordered_key(
    keys: ThreadData[_UintKeyT] | _RegisterPayload | _UintKeyT,
    /,
    dtype: Any = None,
) -> ThreadData | Any:
    """Convert unsigned ordered keys back to floating-point values.

    Parameters
    ----------
    keys : scalar, ThreadData, CuTe register tensor or TensorSSA
        One unsigned ordered key or a payload of ordered keys, inside a
        kernel or a ``@cute.jit`` function. The element type is ``Uint16``,
        ``Uint32`` or ``Uint64``. Signed integers, ``Uint8`` and Python
        ``int`` scalars are rejected when the kernel is compiled.
    dtype : type, optional
        The floating-point type to produce: ``Float16``, ``BFloat16``,
        ``Float32`` or ``Float64``, or the matching NumPy or ``ml_dtypes``
        type. Pass ``dtype`` for ``Uint16`` keys to choose between
        ``Float16`` and ``BFloat16``. Leave it out for ``Uint32`` and
        ``Uint64`` keys, which decode to ``Float32`` and ``Float64``.

    Returns
    -------
    CuTe floating-point scalar or cuda.coop.cutlass.ThreadData
        The decoded ``Float16``, ``BFloat16``, ``Float32`` or ``Float64``
        value or payload. A scalar gives a scalar. A payload gives a new
        payload with the same item count and alignment, and ``keys`` keeps
        its values.

    Notes
    -----
    For keys produced by :func:`~cuda.coop.cutlass.to_ordered_key` with
    ``signed_zero=True``, every bit pattern round-trips unchanged, including
    ``-0.0`` and NaN payloads. Keys produced with ``signed_zero=False``
    decode both zeros as ``+0.0``.

    Examples
    --------
    ``restored`` below recovers the ``Float32`` keys from ``ordered``.

    `Full example and test on GitHub
    <https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_ordered_key_documentation.py>`__

    .. literalinclude::
        ../../../python/cuda_coop_cutlass/tests/runtime/test_ordered_key_documentation.py
        :language: python
        :start-after: # cutlass-ordered-key-example-begin
        :end-before: # cutlass-ordered-key-example-end
        :dedent: 4
    """

    requested_float = _resolve_target_float_dtype(dtype)
    uint_type, items, payload = _resolve_ordered_uint_items(keys)
    default_float = _UINT_DEFAULT_FLOAT[uint_type]
    if default_float is None:
        if requested_float is None:
            raise ValueError(
                f"{_SCOPE}.from_ordered_key requires dtype=Float16 or "
                "BFloat16 for 16-bit keys"
            )
        if requested_float not in {Float16, BFloat16}:
            raise ValueError(
                f"{_SCOPE}.from_ordered_key 16-bit keys require "
                "dtype=Float16 or BFloat16"
            )
        float_type = requested_float
    else:
        if requested_float is not None and requested_float is not default_float:
            width = _types.TYPE_SPECIFICATIONS[uint_type].width_bits
            raise ValueError(
                f"{_SCOPE}.from_ordered_key {width}-bit keys require "
                f"dtype={default_float.__name__}"
            )
        float_type = default_float
    if _state._active_trace_module_op() is None:
        raise DSLRuntimeError(
            f"{_SCOPE}.from_ordered_key requires an active CuTe trace"
        )
    decoded = [
        _decode_ordered_item(item, uint_type=uint_type, float_type=float_type)
        for item in items
    ]
    if payload is None:
        return decoded[0]
    return ThreadData(
        payload.items_per_thread,
        dtype=float_type,
        values=decoded,
        alignment=payload.alignment,
    )


__all__ = ["from_ordered_key", "to_ordered_key"]
