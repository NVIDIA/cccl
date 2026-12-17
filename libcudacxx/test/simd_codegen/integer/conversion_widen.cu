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

using cuda::std::int16_t;
using cuda::std::int32_t;
using cuda::std::int64_t;
using cuda::std::int8_t;
using cuda::std::uint16_t;
using cuda::std::uint32_t;
using cuda::std::uint64_t;
using cuda::std::uint8_t;
using cuda::std::simd::vec;

__device__ uint2 test_widen_u8_u16(uint32_t in)
{
  return pack_halfwords(vec<uint16_t, 4>(unpack_lanes<vec<uint8_t, 4>>(in)));
}

__device__ vec<int32_t, 4> test_widen_i8_i32(uint32_t in)
{
  return vec<int32_t, 4>(unpack_lanes<vec<int8_t, 4>>(in));
}

__device__ vec<uint32_t, 4> test_widen_u8_u32(uint32_t in)
{
  return vec<uint32_t, 4>(unpack_lanes<vec<uint8_t, 4>>(in));
}

__device__ vec<int32_t, 2> test_widen_i16_i32(uint32_t in)
{
  return vec<int32_t, 2>(unpack_lanes<vec<int16_t, 2>>(in));
}

__device__ vec<uint32_t, 2> test_widen_u16_u32(uint32_t in)
{
  return vec<uint32_t, 2>(unpack_lanes<vec<uint16_t, 2>>(in));
}

__device__ vec<int64_t, 4> test_widen_i8_i64(uint32_t in)
{
  return vec<int64_t, 4>(unpack_lanes<vec<int8_t, 4>>(in));
}

__device__ vec<uint64_t, 2> test_widen_i16_u64(uint32_t in)
{
  return vec<uint64_t, 2>(unpack_lanes<vec<int16_t, 2>>(in));
}

__device__ vec<uint64_t, 4> test_widen_u8_u64(vec<uint8_t, 4> in)
{
  return vec<uint64_t, 4>(in);
}

__device__ vec<uint64_t, 2> test_widen_u16_u64(vec<uint16_t, 2> in)
{
  return vec<uint64_t, 2>(in);
}

__device__ vec<int64_t, 2> test_widen_i32_i64(vec<int32_t, 2> in)
{
  return vec<int64_t, 2>(in);
}

__device__ vec<uint64_t, 2> test_widen_u32_u64(vec<uint32_t, 2> in)
{
  return vec<uint64_t, 2>(in);
}

// Zero extension makes every high word zero.
__device__ uint32_t test_widen_u8_u64_high(uint32_t in)
{
  const vec<uint64_t, 4> wide(unpack_lanes<vec<uint8_t, 4>>(in));
  return static_cast<uint32_t>((wide[0] | wide[1] | wide[2] | wide[3]) >> 32);
}

__device__ uint32_t test_widen_u16_u64_high(uint32_t in)
{
  const vec<uint64_t, 2> wide(unpack_lanes<vec<uint16_t, 2>>(in));
  return static_cast<uint32_t>((wide[0] | wide[1]) >> 32);
}

__device__ vec<uint64_t, 2> test_widen_constant_i16_u64()
{
  const cuda::std::array<int16_t, 2> lanes{-129, 257};
  return vec<uint64_t, 2>(vec<int16_t, 2>(lanes));
}

/*
; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_constant_i16_u64.*}}
; SMXX-NOT: {{PRMT|SHF\.}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_u16_u64_high.*}}
; SMXX-NOT: {{PRMT|SHF\.}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_u8_u64_high.*}}
; SMXX-NOT: {{PRMT|SHF\.}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_u32_u64.*}}
; SMXX-NOT: {{PRMT|SHF\.|I2I}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_i32_i64.*}}
; SMXX-NOT: {{PRMT|SHF\.}}
; SMXX: {{.*SHF\.R\.S32\.HI .*0x1f,.*}}
; SMXX-NOT: {{PRMT|SHF\.}}
; SMXX: {{.*SHF\.R\.S32\.HI .*0x1f,.*}}
; SMXX-NOT: {{PRMT|SHF\.}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_u16_u64.*}}
; SMXX-COUNT-2: {{.*(PRMT |LOP3\.LUT ).*}}
; SMXX-NOT: {{PRMT|SHF\.|I2I}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_u8_u64.*}}
; SMXX-COUNT-4: {{.*(PRMT |LOP3\.LUT ).*}}
; SMXX-NOT: {{PRMT|SHF\.|I2I}}

; Each signed input lane takes one PRMT to extract and one shift to form the high word.
; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_i16_u64.*}}
; SMXX-COUNT-4: {{.*(PRMT |SHF\.R\.S32\.HI ).*}}
; SMXX-NOT: {{PRMT|SHF\.}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_i8_i64.*}}
; SMXX-COUNT-8: {{.*(PRMT |SHF\.R\.S32\.HI ).*}}
; SMXX-NOT: {{PRMT|SHF\.}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_u16_u32.*}}
; SMXX-COUNT-2: {{.*PRMT .*}}
; SMXX-NOT: {{PRMT|SHF\.}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_i16_i32.*}}
; SMXX-COUNT-2: {{.*PRMT .*}}
; SMXX-NOT: {{PRMT|SHF\.}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_u8_u32.*}}
; SMXX-COUNT-4: {{.*PRMT .*}}
; SMXX-NOT: {{PRMT|SHF\.}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_i8_i32.*}}
; SMXX-COUNT-4: {{.*PRMT .*}}
; SMXX-NOT: {{PRMT|SHF\.}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_widen_u8_u16.*}}
; SMXX-COUNT-2: {{.*PRMT .*}}
; SMXX-NOT: {{PRMT|SHF\.}}
*/
