# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Strict consumer checks for IEEE-754 ordered-key conversion types."""

from __future__ import annotations

from typing import Any

import numpy as np
from cutlass import (
    BFloat16,
    Float16,
    Float32,
    Float64,
    Uint16,
    Uint32,
    Uint64,
)
from typing_extensions import assert_type

import cuda.coop.cutlass as coop


def check_cutlass_ordered_key_surface() -> None:
    """Preserve scalar versus payload form and exact bit-width mappings."""
    f16_td = coop.ThreadData(items_per_thread=2, dtype=Float16)
    bf16_td = coop.ThreadData(items_per_thread=2, dtype=BFloat16)
    f32_td = coop.ThreadData(items_per_thread=2, dtype=np.float32)
    f64_td = coop.ThreadData(items_per_thread=2, dtype=Float64)

    assert_type(coop.to_ordered_key(Float16(1.0)), Uint16)
    assert_type(coop.to_ordered_key(BFloat16(1.0)), Uint16)
    assert_type(coop.to_ordered_key(np.float16(-0.0)), Uint16)
    assert_type(coop.to_ordered_key(Float32(1.0)), Uint32)
    assert_type(coop.to_ordered_key(np.float32(1.0)), Uint32)
    assert_type(coop.to_ordered_key(1.5, signed_zero=False), Uint32)
    assert_type(coop.to_ordered_key(Float64(1.0)), Uint64)
    assert_type(coop.to_ordered_key(np.float64(1.0)), Uint64)

    u16_td = coop.to_ordered_key(f16_td)
    assert_type(u16_td, coop.ThreadData[Uint16])
    assert_type(coop.to_ordered_key(bf16_td), coop.ThreadData[Uint16])
    u32_td = coop.to_ordered_key(f32_td, signed_zero=False)
    assert_type(u32_td, coop.ThreadData[Uint32])
    u64_td = coop.to_ordered_key(f64_td)
    assert_type(u64_td, coop.ThreadData[Uint64])
    assert_type(
        coop.to_ordered_key(f32_td.to_register_tensor()),
        coop.ThreadData[Any],
    )
    assert_type(
        coop.to_ordered_key(f32_td.to_tensor_ssa()),
        coop.ThreadData[Any],
    )

    assert_type(coop.from_ordered_key(Uint16(0x8000), Float16), Float16)
    assert_type(coop.from_ordered_key(np.uint16(0x8000), np.float16), Float16)
    assert_type(coop.from_ordered_key(Uint16(0x8000), dtype=BFloat16), BFloat16)
    assert_type(coop.from_ordered_key(Uint32(0x80000000)), Float32)
    assert_type(
        coop.from_ordered_key(np.uint32(0x80000000), dtype=np.float32), Float32
    )
    assert_type(coop.from_ordered_key(Uint64(1)), Float64)
    assert_type(coop.from_ordered_key(np.uint64(1), Float64), Float64)

    assert_type(
        coop.from_ordered_key(u16_td, Float16), coop.ThreadData[Float16]
    )
    assert_type(
        coop.from_ordered_key(u16_td, dtype=BFloat16),
        coop.ThreadData[BFloat16],
    )
    assert_type(coop.from_ordered_key(u32_td), coop.ThreadData[Float32])
    assert_type(coop.from_ordered_key(u64_td), coop.ThreadData[Float64])
    assert_type(
        coop.from_ordered_key(u16_td.to_register_tensor(), Float16),
        coop.ThreadData[Float16],
    )
    assert_type(
        coop.from_ordered_key(u32_td.to_tensor_ssa()),
        coop.ThreadData[Any],
    )
