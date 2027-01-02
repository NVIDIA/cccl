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

using Vec_s16_x2 = simd::basic_vec<cuda::std::int16_t, simd::fixed_size<2>>;
using Vec_s8_x4  = simd::basic_vec<cuda::std::int8_t, simd::fixed_size<4>>;
using Vec_u16_x2 = simd::basic_vec<cuda::std::uint16_t, simd::fixed_size<2>>;
using Vec_u8_x4  = simd::basic_vec<cuda::std::uint8_t, simd::fixed_size<4>>;

// Pass packed words across the device function boundary to isolate the arithmetic instructions.
template <class Vec>
__device__ Vec from_word(cuda::std::uint32_t word)
{
  using lanes = cuda::std::array<typename Vec::value_type, Vec::size()>;
  return Vec{cuda::std::bit_cast<lanes>(word)};
}

template <class Vec>
__device__ cuda::std::uint32_t to_word(Vec v)
{
  cuda::std::array<typename Vec::value_type, Vec::size()> lanes{};
  simd::unchecked_store(v, lanes);
  return cuda::std::bit_cast<cuda::std::uint32_t>(lanes);
}

__device__ cuda::std::uint32_t test_saturating_sub_u16_x2(cuda::std::uint32_t lhs, cuda::std::uint32_t rhs)
{
  return to_word(cuda::simd::saturating_sub(from_word<Vec_u16_x2>(lhs), from_word<Vec_u16_x2>(rhs)));
}

__device__ cuda::std::uint32_t test_saturating_sub_s16_x2(cuda::std::uint32_t lhs, cuda::std::uint32_t rhs)
{
  return to_word(cuda::simd::saturating_sub(from_word<Vec_s16_x2>(lhs), from_word<Vec_s16_x2>(rhs)));
}

__device__ cuda::std::uint32_t test_saturating_sub_u8_x4(cuda::std::uint32_t lhs, cuda::std::uint32_t rhs)
{
  return to_word(cuda::simd::saturating_sub(from_word<Vec_u8_x4>(lhs), from_word<Vec_u8_x4>(rhs)));
}

__device__ cuda::std::uint32_t test_saturating_sub_s8_x4(cuda::std::uint32_t lhs, cuda::std::uint32_t rhs)
{
  return to_word(cuda::simd::saturating_sub(from_word<Vec_s8_x4>(lhs), from_word<Vec_s8_x4>(rhs)));
}

/*

; SMXX-LABEL: Function : {{.*}}test_saturating_sub_s8_x4{{.*}}
; SM90: {{.*}} IMAD.IADD {{.*}}
; SM90-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM90-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM90-NEXT: {{.*}} PRMT {{.*}}
; SM100: {{.*}} IMAD.IADD {{.*}}
; SM100-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM100-NEXT: {{.*}} PRMT {{.*}}
; SM107f: {{.*}} VIADD.S8x4.ISAT {{.*-R.*}}
; SM120f: {{.*}} VIADD.S8x4.ISAT {{.*-R.*}}

; SMXX-LABEL: Function : {{.*}}test_saturating_sub_u8_x4{{.*}}
; SM90: {{.*}} IMAD.IADD {{.*}}
; SM90-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM90-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM90-NEXT: {{.*}} PRMT {{.*}}
; SM100: {{/[*]00[1-8]0[*]/}} RET{{.*}}
; SM107f: {{/[*]0000[*]/}} VIADD.U8x4.ISAT {{.*-R.*}}
; SM107f-NEXT: {{.*}}RET{{.*}}
; SM120f: {{/[*]0000[*]/}} VIADD.U8x4.ISAT {{.*-R.*}}
; SM120f-NEXT: {{.*}}RET{{.*}}

; SMXX-LABEL: Function : {{.*}}test_saturating_sub_s16_x2{{.*}}
; SM90: {{.*}} VIADD.16x2 {{.*}}
; SM90-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM90-NEXT: {{.*}} PRMT {{.*}}
; SM100: {{.*}} VIADD.16x2 {{.*}}
; SM100-NEXT: {{.*}} PRMT {{.*}}
; SM100-NEXT: {{.*}} LOP3.LUT {{.*}}
; SM107f: {{.*}}LOP3.LUT {{.*0x33.*}}
; SM107f-NEXT: {{.*}}VIADD.S16x2.ISAT{{.*}}
; SM107f-NEXT: {{.*}}LOP3.LUT {{.*0x33.*}}
; SM120f: {{.*}}LOP3.LUT {{.*0x33.*}}
; SM120f-NEXT: {{.*}}VIADD.S16x2.ISAT{{.*}}
; SM120f-NEXT: {{.*}}LOP3.LUT {{.*0x33.*}}

; SMXX-LABEL: Function : {{.*}}test_saturating_sub_u16_x2{{.*}}
; SM90: {{.*}} VIMNMX.U16x2 {{.*}}
; SM90-NEXT: {{.*}} VIADD.16x2 {{.*}}
; SM100: {{.*}} VIMNMX.U16x2 {{.*}}
; SM100-NEXT: {{.*}} VIADD.16x2 {{.*}}
; SM107f: {{.*}} VIMNMX.U16x2 {{.*}}
; SM107f-NEXT: {{.*}} VIADD.16x2 {{.*}}
; SM120f: {{.*}} VIMNMX.U16x2 {{.*}}
; SM120f-NEXT: {{.*}} VIADD.16x2 {{.*}}

*/
