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
#include <cuda/std/cstdint>

namespace simd = cuda::std::simd;
using s8x4     = simd::vec<cuda::std::int8_t, 4>;
using u8x8     = simd::vec<cuda::std::uint8_t, 8>;
using s16x2    = simd::vec<cuda::std::int16_t, 2>;
using u16x4    = simd::vec<cuda::std::uint16_t, 4>;

extern "C" __device__ cuda::std::uint32_t test_sad_s8x4(s8x4 x, s8x4 y)
{
  return cuda::simd::sum_abs_diff(x, y);
}

extern "C" __device__ cuda::std::uint32_t test_sad_u8x8(u8x8 x, u8x8 y, cuda::std::uint32_t init)
{
  return cuda::simd::sum_abs_diff(x, y, init);
}

extern "C" __device__ cuda::std::uint32_t test_sad_s16x2(s16x2 x, s16x2 y)
{
  return cuda::simd::sum_abs_diff(x, y);
}

extern "C" __device__ cuda::std::uint32_t test_sad_u16x4(u16x4 x, u16x4 y, cuda::std::uint32_t init)
{
  return cuda::simd::sum_abs_diff(x, y, init);
}

/*

; SMXX-LABEL: {{.*}}Function : test_sad_u16x4
; SM90-COUNT-2: {{.*}}VIMNMX.U16x2 {{.*}}
; SM90-COUNT-2: {{.*}}IDP.2A.LO.U16.U8 {{.*}}
; SM100: {{.*}}VIADD.16x2 {{.*}}
; SM100-COUNT-2: {{.*}}IDP.2A.LO.U16.U8 {{.*}}
; SM107-COUNT-2: {{.*}}IDP.2A.LO.U16.U8 {{.*}}
; SM120-COUNT-2: {{.*}}IDP.2A.LO.U16.U8 {{.*}}
; SM107f-COUNT-2: {{.*}}IDP.2A.LO.U16.U8 {{.*}}
; SM120f-COUNT-2: {{.*}}IDP.2A.LO.U16.U8 {{.*}}

; SMXX-LABEL: {{.*}}Function : test_sad_s16x2
; SM90-COUNT-2: {{.*}}VIMNMX.S16x2 {{.*}}
; SM90: {{.*}}IDP.2A.LO.U16.U8 {{.*}}
; SM100: {{.*}}VIADD.16x2 {{.*}}
; SM100: {{.*}}IDP.2A.LO.U16.U8 {{.*}}
; SM107: {{.*}}IDP.2A.LO.U16.U8 {{.*}}
; SM120: {{.*}}IDP.2A.LO.U16.U8 {{.*}}
; SM107f: {{.*}}IDP.2A.LO.U16.U8 {{.*}}
; SM120f: {{.*}}IDP.2A.LO.U16.U8 {{.*}}

; SMXX-LABEL: {{.*}}Function : {{.*}}test_sad_u8x8{{.*}}
; SM80: {{.*}}VABSDIFF4.U8.ACC {{.*}}, R{{[0-9]+}} ;{{.*}}
; SM80: {{.*}}VABSDIFF4.U8.ACC {{.*}}, R{{[0-9]+}} ;{{.*}}
; SM90: {{.*}}VABSDIFF4.U8.ACC {{.*}}, R{{[0-9]+}} ;{{.*}}
; SM90: {{.*}}VABSDIFF4.U8.ACC {{.*}}, R{{[0-9]+}} ;{{.*}}
; SM100: {{.*}}VABSDIFF4.U8.ACC {{.*}}, R{{[0-9]+}} ;{{.*}}
; SM100: {{.*}}VABSDIFF4.U8.ACC {{.*}}, R{{[0-9]+}} ;{{.*}}
; SM107-COUNT-2: {{.*}}VIMNMX.U8x4{{.*}}
; SM107: {{.*}}VIADD.U8x4{{.*}}
; SM107-COUNT-2: {{.*}}IDP.4A.U8.U8{{.*}}
; SM120-COUNT-2: {{.*}}VIMNMX.U8x4{{.*}}
; SM120: {{.*}}VIADD.U8x4{{.*}}
; SM120-COUNT-2: {{.*}}IDP.4A.U8.U8{{.*}}
; SM107f-COUNT-2: {{.*}}IDP.4A.U8.U8{{.*}}
; SM120f-COUNT-2: {{.*}}IDP.4A.U8.U8{{.*}}

; SMXX-LABEL: {{.*}}Function : {{.*}}test_sad_s8x4{{.*}}
; SM80: {{.*}}VABSDIFF4.ACC {{R[0-9]+}}{{.*}}
; SM90: {{.*}}VABSDIFF4.ACC {{R[0-9]+}}{{.*}}
; SM100: {{.*}}VABSDIFF4.ACC {{R[0-9]+}}{{.*}}
; SM107-COUNT-2: {{.*}}VIMNMX.S8x4{{.*}}
; SM107: {{.*}}VIADD.S8x4{{.*}}
; SM107: {{.*}}IDP.4A.U8.U8{{.*}}
; SM120-COUNT-2: {{.*}}VIMNMX.S8x4{{.*}}
; SM120: {{.*}}VIADD.S8x4{{.*}}
; SM120: {{.*}}IDP.4A.U8.U8{{.*}}
; SM107f: {{.*}}IDP.4A.U8.U8{{.*}}
; SM120f: {{.*}}IDP.4A.U8.U8{{.*}}

*/
