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

__device__ ushort2 test_u16_to_i8(uint2 in)
{
  return pack_lanes<ushort2>(vec<int8_t, 4>(unpack_lanes<vec<uint16_t, 4>>(in)));
}

// Each permutation fills one output register. A wide multiply would repack bytes across the pair.
__device__ uint2 test_u16x8_to_i8x8(uint4 in)
{
  return pack_lanes<uint2>(vec<int8_t, 8>(unpack_lanes<vec<uint16_t, 8>>(in)));
}

__device__ uint32_t test_i32_to_u16(uint2 in)
{
  return pack_lanes<uint32_t>(vec<uint16_t, 2>(unpack_lanes<vec<int32_t, 2>>(in)));
}

__device__ uint32_t test_u32_to_i8(uint4 in)
{
  return pack_lanes<uint32_t>(vec<int8_t, 4>(unpack_lanes<vec<uint32_t, 4>>(in)));
}

__device__ vec<uint32_t, 4> test_i64_to_u32(vec<int64_t, 4> in)
{
  return vec<uint32_t, 4>(in);
}

__device__ uint2 test_u64_to_i16(vec<uint64_t, 4> in)
{
  return pack_halfwords(vec<int16_t, 4>(in));
}

__device__ uint32_t test_i64_to_u8(vec<int64_t, 4> in)
{
  return pack_lanes<uint32_t>(vec<uint8_t, 4>(in));
}

// Packing four independent low bytes takes at least three merges. Depending on the target,
// ptxas selects PRMT or shift-and-mask instructions. Bound the total using the return offset
// (each SASS instruction occupies 16 bytes). Neither sequence needs to sign-extend the inputs.
/*
; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_i64_to_u8.*}}
; SMXX-NOT: {{SHF\.R\.S32|I2I}}
; SMXX-COUNT-3: {{.*(PRMT |LOP3\.LUT ).*}}
; SMXX-NOT: {{SHF\.R\.S32|I2I}}
; SMXX: {{.*[/][*]00[0-8]0[*]/[[:space:]]+RET\..*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_u64_to_i16.*}}
; SMXX-NOT: PRMT
; SMXX: {{.*PRMT .*0x5410,.*}}
; SMXX-NOT: PRMT
; SMXX: {{.*PRMT .*0x5410,.*}}
; SMXX-NOT: PRMT

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_i64_to_u32.*}}
; SMXX-NOT: {{(PRMT|SHF|I2I)[. ]}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_u32_to_i8.*}}
; SMXX-NOT: {{SHF\.R\.S32|I2I}}
; SMXX-COUNT-3: {{.*(PRMT |LOP3\.LUT ).*}}
; SMXX-NOT: {{SHF\.R\.S32|I2I}}
; SMXX: {{.*[/][*]00[0-7]0[*]/[[:space:]]+RET\..*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_i32_to_u16.*}}
; SMXX-NOT: PRMT
; SMXX: {{.*PRMT .*0x5410,.*}}
; SMXX-NOT: PRMT

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_u16x8_to_i8x8.*}}
; SMXX-NOT: IMAD.WIDE
; SMXX: {{.*PRMT .*0x6420,.*}}
; SMXX-NOT: IMAD.WIDE
; SMXX: {{.*PRMT .*0x6420,.*}}
; SMXX-NOT: IMAD.WIDE

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*test_u16_to_i8.*}}
; SMXX-NOT: {{PRMT .*0x6420,}}
; SMXX: {{.*PRMT .*0x6420,.*}}
; SMXX-NOT: {{PRMT .*0x6420,}}
; SMXX: {{.*[/][*]00[0-4]0[*]/[[:space:]]+RET\..*}}
*/
