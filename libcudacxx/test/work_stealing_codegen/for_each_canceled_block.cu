//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/work_stealing>

// The function reads the kernel parameters in each invocation.
__global__ void for_each_canceled_block_copy(const int* in, int* out, int n)
{
  cuda::device::for_each_canceled_block<1>([=](dim3 block_idx) {
    const int idx = static_cast<int>(threadIdx.x + block_idx.x * blockDim.x);
    if (idx < n)
    {
      out[idx] = in[idx] + 1;
    }
  });
}

/*

The loop starts at the first BAR.SYNC and ends at the second BAR.SYNC.
The loop must not load a kernel parameter (LDC, LDCU) or compute a shared memory address (S2UR) again.

; SMXX-LABEL: {{[[:space:]]*}}Function : {{.*}}for_each_canceled_block_copy{{.*}}
; SMXX: {{.*}}SYNCS.EXCH{{.*}}
; SMXX: {{.*}}BAR.SYNC{{.*}}
; SMXX-NOT: {{.*(LDC|S2UR|BAR\.SYNC|CCTL).*}}
; SMXX: {{.*}}MEMBAR.ALL.CTA{{.*}}
; SMXX-NEXT: {{.*}}FENCE.VIEW.ASYNC.S{{.*}}
; SMXX-NOT: {{.*(LDC|S2UR|BAR\.SYNC|CCTL).*}}
; SMXX: {{.*}}UGETNEXTWORKID{{.*}}
; SMXX-NOT: {{.*(LDC|S2UR|BAR\.SYNC|CCTL).*}}
; SMXX: {{.*}}SYNCS.ARRIVE{{.*}}
; SMXX-NOT: {{.*(LDC|S2UR|BAR\.SYNC|CCTL).*}}
; SMXX: {{.*}}STG{{.*}}
; SMXX-NOT: {{.*(LDC|S2UR|BAR\.SYNC|CCTL).*}}
; SMXX: {{.*}}SYNCS.PHASECHK.TRANS64.TRYWAIT{{.*}}
; SMXX-NOT: {{.*(LDC|S2UR|BAR\.SYNC|CCTL).*}}
; SMXX: {{.*}}LDS{{.*}}
; SMXX-NOT: {{.*(LDC|S2UR|BAR\.SYNC|CCTL).*}}
; SMXX: {{.*}}BAR.SYNC{{.*}}
; SMXX-NOT: {{.*}}BAR.SYNC{{.*}}
; SMXX: {{.*}}EXIT{{.*}}

*/
