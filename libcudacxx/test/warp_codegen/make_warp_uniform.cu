//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__memcpy_async/elect_one.h> // IWYU pragma: keep
#include <cuda/std/cstdint> // IWYU pragma: keep

extern "C" __device__ __noinline__ uint32_t wrapper_make_warp_uniform_u32(uint32_t value)
{
  return cuda::device::__make_warp_uniform(value);
}

extern "C" __device__ __noinline__ int32_t wrapper_make_warp_uniform_i32(int32_t value)
{
  return cuda::device::__make_warp_uniform(value);
}

extern "C" __device__ __noinline__ uint64_t wrapper_make_warp_uniform_u64(uint64_t value)
{
  return cuda::device::__make_warp_uniform(value);
}

extern "C" __device__ __noinline__ void wrapper_warp_elect_one(int* ptr)
{
  if (cuda::device::__warp_elect_one())
  {
    *ptr = 42;
  }
}

extern "C" __device__ __noinline__ void wrapper_block_elect_one(int* ptr)
{
  if (cuda::device::__block_elect_one())
  {
    *ptr = 42;
  }
}

/*

Functions are listed in reverse order of their definition. The warp reduction is called REDUX or CREDUX depending on
the architecture. Its destination must be a uniform register (UR).

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_block_elect_one
; SMXX-NOT: {{.*SHFL.*}}
; SMXX: {{.*REDUX\.MIN UR[0-9]+, R[0-9]+ ;.*}}
; SMXX-NOT: {{.*SHFL.*}}
; SMXX: {{.*ELECT P[0-9]+, URZ, PT ;.*}}
; SMXX-NOT: {{.*SHFL.*}}
; SMXX: {{.*RET.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_warp_elect_one
; SMXX-NOT: {{.*(SHFL|REDUX).*}}
; SMXX: {{.*ELECT P[0-9]+, URZ, PT ;.*}}
; SMXX-NOT: {{.*(SHFL|REDUX).*}}
; SMXX: {{.*RET.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_make_warp_uniform_u64
; SMXX-NOT: {{.*REDUX.*}}
; SMXX-COUNT-2: {{.*SHFL\.IDX PT, R[0-9]+, R[0-9]+, RZ, 0x1f ;.*}}
; SMXX-NOT: {{.*REDUX.*}}
; SMXX: {{.*RET.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_make_warp_uniform_i32
; SMXX-NOT: {{.*SHFL.*}}
; SMXX: {{.*REDUX\.MIN\.S32 UR[0-9]+, R[0-9]+ ;.*}}
; SMXX-NOT: {{.*SHFL.*}}
; SMXX: {{.*RET.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_make_warp_uniform_u32
; SMXX-NOT: {{.*SHFL.*}}
; SMXX: {{.*REDUX\.MIN UR[0-9]+, R[0-9]+ ;.*}}
; SMXX-NOT: {{.*SHFL.*}}
; SMXX: {{.*RET.*}}

*/
