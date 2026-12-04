//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__memcpy_async/make_warp_uniform.h> // IWYU pragma: keep
#include <cuda/std/cstdint> // IWYU pragma: keep

extern "C" __device__ __noinline__ uint32_t wrapper_u32(uint32_t value)
{
  return cuda::device::__make_warp_uniform(value);
}

extern "C" __device__ __noinline__ int32_t wrapper_i32(int32_t value)
{
  return cuda::device::__make_warp_uniform(value);
}

extern "C" __device__ __noinline__ uint64_t wrapper_u64(uint64_t value)
{
  return cuda::device::__make_warp_uniform(value);
}

/*

Functions are listed in reverse order of their definition. 32-bit values must be moved into a uniform register (UR) by
the coupled CREDUX warp reduction on SM100, SM103 and SM107. The other architectures only have the slower REDUX, so
each lane votes on its own bit of the value instead. 64-bit values are broadcast from lane 0 with two shuffles.

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_u64
; SMXX-NOT: {{.*REDUX.*}}
; SMXX-COUNT-2: {{.*SHFL\.IDX PT, R[0-9]+, R[0-9]+, RZ, 0x1f ;.*}}
; SMXX-NOT: {{.*REDUX.*}}
; SMXX: {{.*RET.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_i32
; SMXX-NOT: {{.*SHFL.*}}
; SM90-NOT: {{.*REDUX.*}}
; SM90: {{.* }}VOTE.ANY R{{[0-9]+}}, PT, P{{[0-9]+}} ;{{.*}}
; SM100: {{.* }}CREDUX.MIN.S32 UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM103: {{.* }}CREDUX.MIN.S32 UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM107: {{.* }}CREDUX.MIN.S32 UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM110-NOT: {{.*REDUX.*}}
; SM110: {{.* }}VOTE.ANY R{{[0-9]+}}, PT, P{{[0-9]+}} ;{{.*}}
; SM120-NOT: {{.*REDUX.*}}
; SM120: {{.* }}VOTE.ANY R{{[0-9]+}}, PT, P{{[0-9]+}} ;{{.*}}
; SMXX-NOT: {{.*SHFL.*}}
; SMXX: {{.*RET.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_u32
; SMXX-NOT: {{.*SHFL.*}}
; SM90-NOT: {{.*REDUX.*}}
; SM90: {{.* }}VOTE.ANY R{{[0-9]+}}, PT, P{{[0-9]+}} ;{{.*}}
; SM100: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM103: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM107: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM110-NOT: {{.*REDUX.*}}
; SM110: {{.* }}VOTE.ANY R{{[0-9]+}}, PT, P{{[0-9]+}} ;{{.*}}
; SM120-NOT: {{.*REDUX.*}}
; SM120: {{.* }}VOTE.ANY R{{[0-9]+}}, PT, P{{[0-9]+}} ;{{.*}}
; SMXX-NOT: {{.*SHFL.*}}
; SMXX: {{.*RET.*}}

*/
