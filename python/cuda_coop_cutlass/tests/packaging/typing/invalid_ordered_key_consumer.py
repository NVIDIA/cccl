# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Reject unsupported ordered-key calls through stubs."""

from __future__ import annotations

import numpy as np
from cutlass import Float16, Float32, Float64, Int32, Uint8, Uint16, Uint32

import cuda.coop.cutlass as coop

int_td = coop.ThreadData(items_per_thread=2, dtype=Int32)
u16_td = coop.ThreadData(items_per_thread=2, dtype=Uint16)
u32_td = coop.ThreadData(items_per_thread=2, dtype=Uint32)
f32_td = coop.ThreadData(items_per_thread=2, dtype=Float32)

coop.to_ordered_key(1)  # expected-error: [arg-type]
coop.to_ordered_key(Int32(1))  # expected-error: [arg-type]
coop.to_ordered_key(np.uint32(1))  # expected-error: [arg-type]
coop.to_ordered_key(int_td)  # expected-error: [arg-type]
coop.to_ordered_key(keys=Float32(1.0))  # expected-error: [call-overload]
coop.to_ordered_key(  # expected-error: [call-overload]
    Float32(1.0),
    signed_zero=1,
)
coop.from_ordered_key(1)  # expected-error: [call-overload]
coop.from_ordered_key(Int32(1))  # expected-error: [call-overload]
coop.from_ordered_key(Uint8(1))  # expected-error: [call-overload]
coop.from_ordered_key(Float32(1.0))  # expected-error: [call-overload]
coop.from_ordered_key(f32_td)  # expected-error: [arg-type]
coop.from_ordered_key(Uint16(0x8000))  # expected-error: [call-overload]
coop.from_ordered_key(u16_td)  # expected-error: [arg-type]
coop.from_ordered_key(
    Uint16(0x8000),
    Float32,  # expected-error: [arg-type]
)
coop.from_ordered_key(
    Uint32(0x80000000),
    Float64,  # expected-error: [arg-type]
)
coop.from_ordered_key(
    u32_td,  # expected-error: [arg-type]
    dtype=Float16,
)
coop.from_ordered_key(  # expected-error: [call-overload]
    keys=Uint32(0x80000000)
)
