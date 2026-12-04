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

Functions are listed in reverse order of their definition. The warp index must be made uniform by the coupled CREDUX
warp reduction on SM100, SM103 and SM107, and by a vote on the other architectures, instead of a shuffle.

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_block_elect_one
; SMXX-NOT: {{.*SHFL.*}}
; SM90: {{.* }}VOTE.ANY R{{[0-9]+}}, PT, P{{[0-9]+}} ;{{.*}}
; SM100: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM103: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM107: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM110: {{.* }}VOTE.ANY R{{[0-9]+}}, PT, P{{[0-9]+}} ;{{.*}}
; SM120: {{.* }}VOTE.ANY R{{[0-9]+}}, PT, P{{[0-9]+}} ;{{.*}}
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
