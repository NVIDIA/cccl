//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/cstdint>
#include <cuda/std/simd>

#include "conversion_helpers.h"

using cuda::std::int16_t;
using cuda::std::int32_t;
using cuda::std::int64_t;
using cuda::std::int8_t;
using cuda::std::uint16_t;
using cuda::std::uint32_t;
using cuda::std::uint64_t;
using cuda::std::uint8_t;
using cuda::std::simd::vec;

__device__ uint64_t test_i8_to_u8(uint64_t in)
{
  const auto src = unpack_lanes<vec<int8_t, 8>>(in);
  return pack_lanes<uint64_t>(vec<uint8_t, 8>(src));
}

__device__ uint64_t test_u16_to_i16(uint64_t in)
{
  const auto src = unpack_lanes<vec<uint16_t, 4>>(in);
  return pack_lanes<uint64_t>(vec<int16_t, 4>(src));
}

__device__ uint64_t test_i32_to_u32(uint64_t in)
{
  const auto src = unpack_lanes<vec<int32_t, 2>>(in);
  return pack_lanes<uint64_t>(vec<uint32_t, 2>(src));
}

__device__ uint64_t test_u64_to_i64(uint64_t in)
{
  const auto src = unpack_lanes<vec<uint64_t, 1>>(in);
  return pack_lanes<uint64_t>(vec<int64_t, 1>(src));
}

// Each cast returns the input registers immediately. Older architectures can emit a predicated-off prologue.
/*
; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_u64_to_i64.*}}
; SMXX-NOT: {{[*]/[[:space:]]+[A-Z]}}
; SMXX: {{.*RET\..*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_i32_to_u32.*}}
; SMXX-NOT: {{[*]/[[:space:]]+[A-Z]}}
; SMXX: {{.*RET\..*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_u16_to_i16.*}}
; SMXX-NOT: {{[*]/[[:space:]]+[A-Z]}}
; SMXX: {{.*RET\..*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_i8_to_u8.*}}
; SMXX-NOT: {{[*]/[[:space:]]+[A-Z]}}
; SMXX: {{.*RET\..*}}
*/
