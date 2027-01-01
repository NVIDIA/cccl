# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check exact item types and scalar ranges at the native provider boundary.

NumPy types, DSL types and IR values must resolve to the same numeric profile.
Signless integer IR needs separate signedness evidence. Range checks must
inspect wide counts before conversion to the provider's int32 ABI, so an
invalid value cannot wrap into an apparently valid item count.
"""

from importlib import import_module
from types import SimpleNamespace

import cutlass.base_dsl.typing as typing
import ml_dtypes
import numpy as np
import pytest

ir = import_module("cutlass._mlir.ir")
_types = import_module("cuda.coop.cutlass._compiler._types")
ThreadData = import_module("cuda.coop.cutlass._thread_data").ThreadData

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]

_DTYPE_CASES = [
    (np.int8, typing.Int8),
    (np.uint8, typing.Uint8),
    (np.int16, typing.Int16),
    (np.uint16, typing.Uint16),
    (np.int32, typing.Int32),
    (np.uint32, typing.Uint32),
    (np.int64, typing.Int64),
    (np.uint64, typing.Uint64),
    (np.longlong, typing.Int64),
    (np.ulonglong, typing.Uint64),
    (np.float32, typing.Float32),
    (np.float64, typing.Float64),
    (np.float16, typing.Float16),
    (ml_dtypes.bfloat16, typing.BFloat16),
]
_RESOLVE_TYPE = _types.make_provider_type_resolver(
    scope="cuda.coop.cutlass",
    root_scope="cuda.coop.cutlass",
    namespace="thread_group",
)


@pytest.mark.parametrize(("numpy_type", "dsl_type"), _DTYPE_CASES)
def test_all_numeric_types(numpy_type, dsl_type):
    for value in (
        numpy_type,
        np.dtype(numpy_type),
        numpy_type(3),
        dsl_type,
        dsl_type(3),
    ):
        assert _types.canonical_dsl_type(value) is dsl_type
    assert (
        _types.TYPE_SPECIFICATIONS[dsl_type].width_bits
        == 8 * np.dtype(numpy_type).itemsize
    )


@pytest.mark.parametrize(("numpy_type", "dsl_type"), _DTYPE_CASES[:8])
def test_integer_literal_range_checks(numpy_type, dsl_type):
    limits = np.iinfo(numpy_type)
    for value in (int(limits.min), int(limits.max)):
        assert (
            _types.coerce_plain_scalar(
                value,
                dsl_type,
                name="item",
                scope="test",
                allow_nonfinite=False,
                convert=False,
            )
            == value
        )
    for value in (int(limits.min) - 1, int(limits.max) + 1):
        with pytest.raises(ValueError, match="representable"):
            _types.coerce_plain_scalar(
                value,
                dsl_type,
                name="item",
                scope="test",
                allow_nonfinite=False,
            )


@pytest.mark.parametrize(("numpy_type", "dsl_type"), _DTYPE_CASES[:8])
def test_integer_ir_requires_signedness_or_explicit_payload_dtype(
    numpy_type, dsl_type
):
    """Resolve signless IR only when another source supplies its signedness.

    A signed flag identifies a standalone IR value. Without that flag, an
    explicit ThreadData dtype supplies the missing interpretation. The width
    alone cannot distinguish signed and unsigned provider types.
    """

    width = 8 * np.dtype(numpy_type).itemsize
    signed = np.issubdtype(numpy_type, np.signedinteger)
    item = SimpleNamespace(type=f"i{width}", signed=bool(signed))
    assert _types.canonical_dsl_type(item) is dsl_type
    signless = SimpleNamespace(type=f"i{width}")
    with pytest.raises(TypeError, match="signedness"):
        _types.canonical_dsl_type(signless)
    data = ThreadData.from_values(signless, dtype=dsl_type)
    resolved, values = _types.resolve_thread_data_value_type(
        data,
        allowed=_types.ALL_PROVIDER_TYPES,
        feature="store",
        scope="cuda.coop.cutlass",
        resolve_type=_RESOLVE_TYPE,
    )
    assert resolved is dsl_type
    assert values == (signless,)


def test_payload_dtype():
    inferred = ThreadData.from_values(np.int16(2), np.int16(4))
    resolved, values = _types.resolve_thread_data_value_type(
        inferred,
        allowed=_types.ALL_PROVIDER_TYPES,
        feature="store",
        scope="cuda.coop.cutlass",
        resolve_type=_RESOLVE_TYPE,
    )
    assert resolved is typing.Int16
    assert values == (2, 4)
    for invalid in (
        ThreadData.from_values(np.int16(2), np.int32(4)),
        ThreadData.from_values(np.int32(2), dtype=np.int16),
    ):
        with pytest.raises(TypeError, match="homogeneous|does not match"):
            _types.resolve_thread_data_value_type(
                invalid,
                allowed=_types.ALL_PROVIDER_TYPES,
                feature="store",
                scope="cuda.coop.cutlass",
                resolve_type=_RESOLVE_TYPE,
            )


def test_float_literal_must_match_and_fit_dtype():
    for value in (float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite"):
            _types.coerce_plain_scalar(
                value,
                typing.Float32,
                name="item",
                scope="test",
                allow_nonfinite=False,
            )
    with pytest.raises(ValueError, match="representable"):
        _types.coerce_plain_scalar(
            1e100,
            typing.Float32,
            name="item",
            scope="test",
            allow_nonfinite=True,
        )
    with pytest.raises(TypeError, match="does not match"):
        _types.coerce_plain_scalar(
            1.0, typing.Int32, name="item", scope="test", allow_nonfinite=True
        )


@pytest.mark.parametrize(
    "dsl_type", (typing.Float16, typing.BFloat16, typing.Float32)
)
def test_float_ir_types(dsl_type):
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            raw = dsl_type(1.5).ir_value()
            assert _types.canonical_dsl_type(raw) is dsl_type


_BFLOAT16_MAX = float(ml_dtypes.finfo(ml_dtypes.bfloat16).max)


@pytest.mark.parametrize(
    ("value_type", "largest", "too_large"),
    (
        (typing.Float16, 65504.0, 65505.0),
        (typing.BFloat16, _BFLOAT16_MAX, 3.4e38),
    ),
)
def test_16_bit_float_literal_range(value_type, largest, too_large):
    """Bound Python literals by the 16-bit type, not by Float32."""

    for value in (largest, -largest, 2):
        assert (
            _types.coerce_plain_scalar(
                value,
                value_type,
                name="item",
                scope="test",
                allow_nonfinite=False,
                convert=False,
            )
            == value
        )
    for value in (too_large, -too_large, int(too_large)):
        with pytest.raises(ValueError, match="representable"):
            _types.coerce_plain_scalar(
                value,
                value_type,
                name="item",
                scope="test",
                allow_nonfinite=False,
            )


@pytest.mark.parametrize("value_type", (typing.Float16, typing.BFloat16))
def test_16_bit_floats_cross_the_provider_boundary_as_bits(value_type):
    assert _types.abi_type(value_type) is typing.Uint16
    assert _types.abi_type(typing.Float32) is typing.Float32
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            bits = _types.to_abi(value_type(1.5), value_type)
            assert type(bits) is typing.Uint16
            value = _types.from_abi(bits, value_type)
            assert type(value) is value_type


@pytest.mark.parametrize(
    "value_type",
    (typing.Float16, typing.BFloat16, typing.Float32, typing.Float64),
)
def test_integer_literal_float_target(value_type):
    assert (
        _types.coerce_plain_scalar(
            2,
            value_type,
            name="initial",
            scope="test",
            allow_nonfinite=False,
            convert=False,
        )
        == 2
    )
    with pytest.raises(ValueError, match="representable"):
        _types.coerce_plain_scalar(
            10**400,
            value_type,
            name="initial",
            scope="test",
            allow_nonfinite=False,
        )


@pytest.mark.parametrize("value", [-1, 1 << 31, np.uint64(1 << 32)])
def test_static_valid_items_cannot_wrap(value):
    with pytest.raises(ValueError, match="between"):
        _types.as_valid_items_arg(value, scope="test")


@pytest.mark.parametrize("value", [True, np.bool_(True), 1.5])
def test_valid_items_requires_integer(value):
    with pytest.raises(TypeError, match="integer"):
        _types.as_valid_items_arg(value, scope="test")


@pytest.mark.parametrize(
    ("dtype", "value", "valid"),
    [
        (typing.Int64, -1, False),
        (typing.Int64, 1 << 32, False),
        (typing.Int64, 4, True),
        (typing.Uint32, 1 << 31, False),
        (typing.Uint32, 4, True),
        (typing.Uint64, 1 << 32, False),
        (typing.Uint64, 4, True),
    ],
)
def test_wide_valid_items_retains_original_range(dtype, value, valid):
    """Inspect the range guard before a wide count reaches the int32 provider.

    Choose values whose low bits could look valid after narrowing. Read the
    emitted select's condition and rejected sentinel, then verify the MLIR
    module. This checks constructed IR; it does not launch a device trap.
    """

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            count = _types.as_valid_items_arg(dtype(value), scope="test")
        select = count.ir_value().owner
        condition = select.operands[0].owner.attributes["value"]
        assert bool(ir.IntegerAttr(condition).value) is valid
        # An invalid wide count reaches the provider as its rejected sentinel,
        # even when its low 32 bits would be a valid item count.
        fallback = select.operands[2].owner.attributes["value"]
        assert ir.IntegerAttr(fallback).value == -1
        assert module.operation.verify()


@pytest.mark.parametrize(
    "value,dtype",
    (
        (np.int64(1), typing.Int32),
        (np.float64(1.5), typing.Float32),
        (np.int32(1), typing.Float32),
    ),
)
def test_numpy_literals_retain_declared_dtype(value, dtype):
    assert (
        _types.coerce_plain_scalar(
            value, dtype, name="item", scope="test", allow_nonfinite=True
        )
        is _types._NOT_PLAIN_SCALAR
    )


class _PythonInt(int):
    pass


@pytest.mark.parametrize(
    "value,dtype",
    [
        (np.int64(1 << 40), typing.Int32),
        (np.uint32(0xFFFFFFFF), typing.Int32),
        (_PythonInt(-1), typing.Uint8),
        (np.float64(3.5), typing.Int32),
        (True, typing.Uint8),
        (np.bool_(True), typing.Uint8),
    ],
)
def test_provider_scalar_rejects_unchecked_host_numbers(value, dtype):
    with pytest.raises(
        TypeError, match=rf"item host scalar .* does not match {dtype.__name__}"
    ):
        _types.as_provider_scalar(value, dtype, name="item")


def test_provider_scalar_preserves_declared_raw_ir_dtype():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            raw = typing.Uint32(0xFFFFFFFF).ir_value()
            data = ThreadData.from_values(raw, dtype=typing.Uint32)
            dtype, (item,) = data._dynamic_values(feature="test")
            assert dtype is typing.Uint32
            assert isinstance(item, typing.Uint32)
            assert ir.Value.__eq__(item.ir_value(), raw)
        assert module.operation.verify()
