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

Functions are listed in reverse order of their definition. Whether a thread belongs to warp 0 must be made uniform by a
single vote, instead of a shuffle or a warp reduction of the warp index.

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_block_elect_one
; SMXX-NOT: {{.*(SHFL|REDUX).*}}
; SMXX: {{.* }}VOTE.ANY P{{[0-9]+}}, {{!?}}P{{[0-9]+}} ;{{.*}}
; SMXX-NOT: {{.*(SHFL|REDUX).*}}
; SMXX: {{.*ELECT P[0-9]+, URZ, PT ;.*}}
; SMXX-NOT: {{.*(SHFL|REDUX).*}}
; SMXX: {{.*RET.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_warp_elect_one
; SMXX-NOT: {{.*(SHFL|REDUX).*}}
; SMXX: {{.*ELECT P[0-9]+, URZ, PT ;.*}}
; SMXX-NOT: {{.*(SHFL|REDUX).*}}
; SMXX: {{.*RET.*}}

*/
