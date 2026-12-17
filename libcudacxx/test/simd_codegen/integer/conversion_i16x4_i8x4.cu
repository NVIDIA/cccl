//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/array>
#include <cuda/std/cstdint>
#include <cuda/std/simd>

#include "conversion_helpers.h"

using i32x4 = cuda::std::simd::vec<cuda::std::int32_t, 4>;
using i16x4 = cuda::std::simd::vec<cuda::std::int16_t, 4>;
using i8x4  = cuda::std::simd::vec<cuda::std::int8_t, 4>;

__device__ ushort2 test_narrow_i16x4(uint2 in)
{
  return pack_lanes<ushort2>(i8x4(unpack_lanes<i16x4>(in)));
}

__device__ uint2 test_widen_i8x4(cuda::std::uint32_t in)
{
  return pack_halfwords(i16x4(unpack_lanes<i8x4>(in)));
}

__device__ i16x4 test_widen_constant_i8_halfwords()
{
  const cuda::std::array<cuda::std::int8_t, 4> lanes{-128, 37, -7, 94};
  return i16x4(i8x4(lanes));
}

__device__ i32x4 test_widen_constant_i8_words()
{
  const cuda::std::array<cuda::std::int8_t, 4> lanes{-128, 37, -7, 94};
  return i32x4(i8x4(lanes));
}

__device__ i16x4 test_widen_zero_i8x4()
{
  return i16x4(i8x4{});
}

/*

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_zero_i8x4.*}}
; SMXX-NOT: PRMT

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_constant_i8_words.*}}
; SMXX-NOT: PRMT

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_constant_i8_halfwords.*}}
; SMXX-NOT: PRMT

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_i8x4.*}}
; SMXX-DAG: {{.*PRMT.*0x9180.*}}
; SMXX-DAG: {{.*PRMT.*0xb3a2.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_narrow_i16x4.*}}
; SMXX: {{.*PRMT.*0x6420.*}}

*/
