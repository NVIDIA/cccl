# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check ordered-key argument validation on the host without a GPU."""

import cutlass
import numpy as np
import pytest
from cutlass.base_dsl.common import DSLRuntimeError

import cuda.coop.cutlass as coop

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]


@pytest.mark.parametrize("bad_flag", (1, 0, "true", None))
def test_to_ordered_key_requires_compile_time_bool(bad_flag):
    with pytest.raises(TypeError, match="signed_zero must be a compile-time"):
        coop.to_ordered_key(1.0, signed_zero=bad_flag)


@pytest.mark.parametrize(
    "bad_input",
    (
        True,
        np.bool_(False),
        1,
        np.int32(3),
        np.uint32(3),
        coop.ThreadData(2, dtype=cutlass.Int32, values=[1, 2]),
        coop.ThreadData(2, values=[np.int32(1), np.int32(2)]),
    ),
)
def test_to_ordered_key_rejects_nonfloat_inputs(bad_input):
    with pytest.raises((TypeError, NotImplementedError)):
        coop.to_ordered_key(bad_input)


@pytest.mark.parametrize(
    "keys",
    (
        1e300,
        coop.ThreadData.from_values(1e300),
        coop.ThreadData.from_values(0.0, -1e300),
    ),
)
def test_to_ordered_key_checks_inferred_float32_range(keys):
    with pytest.raises(ValueError, match="not representable in Float32"):
        coop.to_ordered_key(keys)


@pytest.mark.parametrize(
    "items", [(np.float64(1.0), 1e300), (1e300, np.float64(1.0))]
)
def test_to_ordered_key_checks_inferred_types_before_range(items):
    with pytest.raises(TypeError, match="homogeneous item types"):
        coop.to_ordered_key(coop.ThreadData.from_values(*items))


@pytest.mark.parametrize(
    "keys",
    (1.5, coop.ThreadData.from_values(-0.0, float("inf"), float("nan"))),
)
def test_to_ordered_key_requires_active_trace(keys):
    with pytest.raises(DSLRuntimeError, match="active CuTe trace"):
        coop.to_ordered_key(keys)


@pytest.mark.parametrize(
    "bad_input",
    (
        True,
        1,
        1.5,
        np.int32(1),
        np.uint8(1),
        np.float32(1.0),
        coop.ThreadData(2, dtype=cutlass.Int32, values=[1, 2]),
        coop.ThreadData(2, dtype=cutlass.Uint8, values=[1, 2]),
    ),
)
def test_from_ordered_key_rejects_invalid_keys(bad_input):
    with pytest.raises((TypeError, NotImplementedError)):
        coop.from_ordered_key(bad_input)


@pytest.mark.parametrize("bad_dtype", ("float32", 32, cutlass.Int32, np.uint32))
def test_from_ordered_key_rejects_invalid_dtype_selector(bad_dtype):
    keys = coop.ThreadData(1, dtype=cutlass.Uint32, values=[0x80000000])
    with pytest.raises(TypeError, match="dtype"):
        coop.from_ordered_key(keys, dtype=bad_dtype)


def test_from_ordered_key_validates_width_matching():
    u16 = coop.ThreadData(1, dtype=cutlass.Uint16, values=[0x8000])
    u32 = coop.ThreadData(1, dtype=cutlass.Uint32, values=[0x80000000])
    u64 = coop.ThreadData(1, dtype=cutlass.Uint64, values=[1])
    with pytest.raises(ValueError, match="16-bit"):
        coop.from_ordered_key(u16)
    with pytest.raises(ValueError, match="16-bit"):
        coop.from_ordered_key(u16, dtype=cutlass.Float32)
    with pytest.raises(ValueError, match="32-bit"):
        coop.from_ordered_key(u32, dtype=cutlass.Float16)
    with pytest.raises(ValueError, match="64-bit"):
        coop.from_ordered_key(u64, dtype=cutlass.Float32)


def test_from_ordered_key_requires_active_trace():
    u16 = coop.ThreadData(1, dtype=cutlass.Uint16, values=[0x8000])
    u32 = coop.ThreadData(1, dtype=cutlass.Uint32, values=[0x80000000])
    with pytest.raises(DSLRuntimeError, match="active CuTe trace"):
        coop.from_ordered_key(u16, dtype=cutlass.Float16)
    with pytest.raises(DSLRuntimeError, match="active CuTe trace"):
        coop.from_ordered_key(u32)
