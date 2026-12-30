//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/simd>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cstdint>

namespace simd = cuda::std::simd;

// Use packed arguments and a packed result to isolate the arithmetic instructions.
template <class T>
__device__ cuda::std::uint32_t packed_saturating_add(cuda::std::uint32_t lhs, cuda::std::uint32_t rhs)
{
  constexpr int size = sizeof(cuda::std::uint32_t) / sizeof(T);
  using lanes        = cuda::std::array<T, size>;
  using vec          = simd::basic_vec<T, simd::fixed_size<size>>;

  vec a{cuda::std::bit_cast<lanes>(lhs)};
  vec b{cuda::std::bit_cast<lanes>(rhs)};
  lanes result{};
  simd::unchecked_store(cuda::simd::saturating_add(a, b), result);
  return cuda::std::bit_cast<cuda::std::uint32_t>(result);
}

extern "C" __device__ cuda::std::uint32_t test_saturating_add_u16_x2(cuda::std::uint32_t lhs, cuda::std::uint32_t rhs)
{
  return packed_saturating_add<cuda::std::uint16_t>(lhs, rhs);
}

extern "C" __device__ cuda::std::uint32_t test_saturating_add_s16_x2(cuda::std::uint32_t lhs, cuda::std::uint32_t rhs)
{
  return packed_saturating_add<cuda::std::int16_t>(lhs, rhs);
}

extern "C" __device__ cuda::std::uint32_t test_saturating_add_u8_x4(cuda::std::uint32_t lhs, cuda::std::uint32_t rhs)
{
  return packed_saturating_add<cuda::std::uint8_t>(lhs, rhs);
}

extern "C" __device__ cuda::std::uint32_t test_saturating_add_s8_x4(cuda::std::uint32_t lhs, cuda::std::uint32_t rhs)
{
  return packed_saturating_add<cuda::std::int8_t>(lhs, rhs);
}

/*

; SMXX-LABEL: Function : test_saturating_add_s8_x4
; SM90: {{.*}} IMAD.IADD {{.*}}
; SM90-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM90-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM90-NEXT: {{.*}} PRMT {{.*}}
; SM100: {{.*}} PRMT {{.*}}
; SM100-NEXT: {{.*}} IMAD.IADD {{.*}}
; SM100-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM107f: {{.*}} VIADD.S8x4.ISAT {{.*}}
; SM120f: {{.*}} VIADD.S8x4.ISAT {{.*}}

; SMXX-LABEL: Function : test_saturating_add_u8_x4
; SM90: {{.*}} IMAD.IADD {{.*}}
; SM90-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM90-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM90-NEXT: {{.*}} PRMT {{.*}}
; SM100: {{.*}} IMAD.IADD {{.*}}
; SM100: {{.*}} PRMT {{.*}}
; SM100-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM107f: {{.*}} VIADD.U8x4.ISAT {{.*}}
; SM120f: {{.*}} VIADD.U8x4.ISAT {{.*}}

; SMXX-LABEL: Function : test_saturating_add_s16_x2
; SM90: {{.*}} VIADD.16x2 {{.*}}
; SM90-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM90-NEXT: {{.*}} PRMT {{.*}}
; SM100: {{.*}} VIADD.16x2 {{.*}}
; SM100-NEXT: {{.*}} PRMT {{.*}}
; SM100-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM107f: {{.*}} VIADD.S16x2.ISAT {{.*}}
; SM120f: {{.*}} VIADD.S16x2.ISAT {{.*}}

; SMXX-LABEL: Function : test_saturating_add_u16_x2
; SM90: {{.*}} LOP3.LUT {{.*}}
; SM90-NEXT: {{.*}} VIMNMX.U16x2 {{.*}}
; SM90-NEXT: {{.*}} VIADD.16x2 {{.*}}
; SM100: {{.*}} LOP3.LUT {{.*}}
; SM100-NEXT: {{.*}} VIMNMX.U16x2 {{.*}}
; SM100-NEXT: {{.*}} VIADD.16x2 {{.*}}
; SM107f: {{.*}} VIADD.16x2.ISAT {{.*}}
; SM120f: {{.*}} VIADD.16x2.ISAT {{.*}}

*/
