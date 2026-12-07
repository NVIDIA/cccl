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
#include <cuda/ptxs/cp_async_bulk_prefetch.h> // IWYU pragma: keep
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

// The hint has to take effect downstream: a branch on the uniform value must not need divergence handling.
extern "C" __global__ void kernel_uniform_branch(const uint32_t* in, uint32_t* out)
{
  uint32_t value = 0;
  // the warp index is identical in all threads of a warp, which the compiler cannot know
  if (cuda::device::__make_warp_uniform(threadIdx.x / 32) != 0)
  {
    value = in[threadIdx.x];
  }
  out[threadIdx.x] = value;
}

// A bulk prefetch takes its operands from uniform registers, so it shows whether arithmetic on the uniform value is
// done in the uniform data path.
extern "C" __global__ void kernel_uniform_prefetch(const char* in, uint32_t size)
{
  // the warp index is identical in all threads of a warp, which the compiler cannot know
  const char* address = in + cuda::device::__make_warp_uniform(threadIdx.x / 32) * 4096;
  cuda::ptx::cp_async_bulk_prefetch(address, size);
}

/*

Functions are listed in reverse order of their definition. 32-bit values must be moved into a uniform register (UR) by
the coupled CREDUX warp reduction on SM100, SM103 and SM107. The other architectures only have the slower REDUX, so
the value is broadcast from lane 0 with a shuffle instead. 64-bit values are broadcast from lane 0 with two shuffles.

Without the hint, the compiler issues the bulk prefetch in a loop over the lanes of the warp (BRA.U.ANY), moving each
lane's address into a uniform register in turn. With the hint, the address is computed once with a uniform add and a
single prefetch is issued. The instructions from the hint to the uniform add are matched as an exact sequence. On SM107
the whole computation stays in uniform registers, and on SM120 everything after the shuffle does; on the other
architectures the multiplication is done in an ordinary register and its result is moved into a uniform one.

; SMXX-LABEL: {{[[:space:]]*}}Function : kernel_uniform_prefetch
; SMXX-NOT: {{.*BRA\.U\.ANY.*}}
; SM90: {{.* }}SHFL.IDX PT, R{{[0-9]+}}, R{{[0-9]+}}, RZ, 0x1f ;{{.*}}
; SM90-NEXT: {{.* }}IMAD.SHL.U32 R{{[0-9]+}}, R{{[0-9]+}}, 0x1000, RZ ;{{.*}}
; SM90-NEXT: {{.* }}R2UR UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM90-NEXT: {{.* }}UIADD3.64 UR{{[0-9]+}}, UR{{[0-9]+}}, UR{{[0-9]+}}, URZ ;{{.*}}
; SM100: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM100-NEXT: {{.* }}IMAD.U32 R{{[0-9]+}}, RZ, RZ, UR{{[0-9]+}} ;{{.*}}
; SM100-NEXT: {{.* }}IMAD.SHL.U32 R{{[0-9]+}}, R{{[0-9]+}}, 0x1000, RZ ;{{.*}}
; SM100-NEXT: {{.* }}R2UR UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM100-NEXT: {{.* }}UIADD3.64 UR{{[0-9]+}}, UPT, UPT, UR{{[0-9]+}}, UR{{[0-9]+}}, URZ ;{{.*}}
; SM103: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM103-NEXT: {{.* }}IMAD.U32 R{{[0-9]+}}, RZ, RZ, UR{{[0-9]+}} ;{{.*}}
; SM103-NEXT: {{.* }}IMAD.SHL.U32 R{{[0-9]+}}, R{{[0-9]+}}, 0x1000, RZ ;{{.*}}
; SM103-NEXT: {{.* }}R2UR UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM103-NEXT: {{.* }}UIADD3.64 UR{{[0-9]+}}, UPT, UPT, UR{{[0-9]+}}, UR{{[0-9]+}}, URZ ;{{.*}}
; SM107: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM107-NEXT: {{.* }}USHF.L.U32 UR{{[0-9]+}}, UR{{[0-9]+}}, 0xc, URZ ;{{.*}}
; SM107-NEXT: {{.* }}UIADD3.64 UR{{[0-9]+}}, UPT, UPT, UR{{[0-9]+}}, UR{{[0-9]+}}, URZ ;{{.*}}
; SM110: {{.* }}SHFL.IDX PT, R{{[0-9]+}}, R{{[0-9]+}}, RZ, 0x1f ;{{.*}}
; SM110-NEXT: {{.* }}IMAD.SHL.U32 R{{[0-9]+}}, R{{[0-9]+}}, 0x1000, RZ ;{{.*}}
; SM110-NEXT: {{.* }}R2UR UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM110-NEXT: {{.* }}UIADD3.64 UR{{[0-9]+}}, UPT, UPT, UR{{[0-9]+}}, UR{{[0-9]+}}, URZ ;{{.*}}
; SM120: {{.* }}SHFL.IDX PT, R{{[0-9]+}}, R{{[0-9]+}}, RZ, 0x1f ;{{.*}}
; SM120-NEXT: {{.* }}R2UR UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM120-NEXT: {{.* }}USHF.L.U32 UR{{[0-9]+}}, UR{{[0-9]+}}, 0xc, URZ ;{{.*}}
; SM120-NEXT: {{.* }}UIADD3.64 UR{{[0-9]+}}, UPT, UPT, UR{{[0-9]+}}, UR{{[0-9]+}}, URZ ;{{.*}}
; SMXX-NOT: {{.*BRA\.U\.ANY.*}}
; SMXX: {{.* }}UBLK{{(PF\.L2|L2CCTL\.PF)}} [UR{{[0-9]+}}], UR{{[0-9]+}}, desc[UR{{[0-9]+}}] ;{{.*}}
; SMXX-NOT: {{.*BRA\.U\.ANY.*}}

Without the hint, the compiler wraps the branch in divergence handling (BSSY before the branch and BSYNC where the
threads reconverge). With the hint it knows that the whole warp takes the same path, so the branch must come without it.

; SMXX-LABEL: {{[[:space:]]*}}Function : kernel_uniform_branch
; SMXX-NOT: {{.*(BSSY|BSYNC).*}}
; SMXX: {{.*}}@{{!?}}P{{[0-9]+}} BRA 0x{{.*}}
; SMXX-NOT: {{.*(BSSY|BSYNC).*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_u64
; SMXX-NOT: {{.*REDUX.*}}
; SMXX-COUNT-2: {{.*SHFL\.IDX PT, R[0-9]+, R[0-9]+, RZ, 0x1f ;.*}}
; SMXX-NOT: {{.*REDUX.*}}
; SMXX: {{.*RET.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_i32
; SM90-NOT: {{.*REDUX.*}}
; SM90: {{.* }}SHFL.IDX PT, R{{[0-9]+}}, R{{[0-9]+}}, RZ, 0x1f ;{{.*}}
; SM90-NOT: {{.*REDUX.*}}
; SM110-NOT: {{.*REDUX.*}}
; SM110: {{.* }}SHFL.IDX PT, R{{[0-9]+}}, R{{[0-9]+}}, RZ, 0x1f ;{{.*}}
; SM110-NOT: {{.*REDUX.*}}
; SM120-NOT: {{.*REDUX.*}}
; SM120: {{.* }}SHFL.IDX PT, R{{[0-9]+}}, R{{[0-9]+}}, RZ, 0x1f ;{{.*}}
; SM120-NOT: {{.*REDUX.*}}
; SM100-NOT: {{.*SHFL.*}}
; SM100: {{.* }}CREDUX.MIN.S32 UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM100-NOT: {{.*SHFL.*}}
; SM103-NOT: {{.*SHFL.*}}
; SM103: {{.* }}CREDUX.MIN.S32 UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM103-NOT: {{.*SHFL.*}}
; SM107-NOT: {{.*SHFL.*}}
; SM107: {{.* }}CREDUX.MIN.S32 UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM107-NOT: {{.*SHFL.*}}
; SMXX: {{.*RET.*}}

; SMXX-LABEL: {{[[:space:]]*}}Function : wrapper_u32
; SM90-NOT: {{.*REDUX.*}}
; SM90: {{.* }}SHFL.IDX PT, R{{[0-9]+}}, R{{[0-9]+}}, RZ, 0x1f ;{{.*}}
; SM90-NOT: {{.*REDUX.*}}
; SM110-NOT: {{.*REDUX.*}}
; SM110: {{.* }}SHFL.IDX PT, R{{[0-9]+}}, R{{[0-9]+}}, RZ, 0x1f ;{{.*}}
; SM110-NOT: {{.*REDUX.*}}
; SM120-NOT: {{.*REDUX.*}}
; SM120: {{.* }}SHFL.IDX PT, R{{[0-9]+}}, R{{[0-9]+}}, RZ, 0x1f ;{{.*}}
; SM120-NOT: {{.*REDUX.*}}
; SM100-NOT: {{.*SHFL.*}}
; SM100: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM100-NOT: {{.*SHFL.*}}
; SM103-NOT: {{.*SHFL.*}}
; SM103: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM103-NOT: {{.*SHFL.*}}
; SM107-NOT: {{.*SHFL.*}}
; SM107: {{.* }}CREDUX.MIN UR{{[0-9]+}}, R{{[0-9]+}} ;{{.*}}
; SM107-NOT: {{.*SHFL.*}}
; SMXX: {{.*RET.*}}

*/
