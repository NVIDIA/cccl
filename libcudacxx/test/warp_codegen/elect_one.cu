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

Functions are listed in reverse order of their definition. The warp index must be moved into a uniform register (UR) by
a warp reduction (REDUX or CREDUX, depending on the architecture) instead of a shuffle.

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

*/
