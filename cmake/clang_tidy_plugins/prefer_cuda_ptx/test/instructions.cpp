// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// clang-format off
// CLANG_TIDY_CONFIG_BEGIN
// Checks: cccl-prefer-cuda-ptx
// ExtraArgs: -Wno-asm-operand-widths
// CLANG_TIDY_CONFIG_END

void instructions()
{
  asm("{ .reg .pred p; .reg .b32 r; // trap;\n"
      "setp.eq.u32 p, r, 0; @!p bfind.u32 r, r; /* trap; */ }");
  // CHECK-MESSAGES: :[[@LINE-2]]:7: warning: Prefer cuda::ptx wrappers for 'bfind.u32'. Note candidate(s): cuda::ptx::bfind() [cccl-prefer-cuda-ptx]{{$}}
  // CHECK-MESSAGES-NOT: warning:

  asm(".pragma \"enable_smem_spilling\";");
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: Prefer cuda::ptx wrappers for '.pragma "enable_smem_spilling"'. Note candidate(s): cuda::ptx::enable_smem_spilling() [cccl-prefer-cuda-ptx]{{$}}
  // CHECK-MESSAGES-NOT: warning:

  asm("tcgen05.mma.cta_group::1.kind::f16 [d], a, b, desc, {m0, m1, m2, m3}, p, scale;");
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: Prefer cuda::ptx wrappers for 'tcgen05.mma.cta_group::1.kind::f16'. Note candidate(s): cuda::ptx::tcgen05_mma(), cuda::ptx::tcgen05_mma_tmem_a() [cccl-prefer-cuda-ptx]{{$}}
  // CHECK-MESSAGES-NEXT: {{[0-9]+}} | asm("tcgen05.mma.
  // CHECK-MESSAGES-NEXT: | ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~{{$}}
  // CHECK-MESSAGES-NOT: warning:
  asm(".pragma \"unknown; trap; pragma\";");
}

unsigned numbered_operands(unsigned value)
{
  unsigned result;
  asm("bfind.u32 %0, %1;" : "=r"(result) : "r"(value));
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: Prefer cuda::ptx wrappers for 'bfind.u32'. Note candidate(s): cuda::ptx::bfind() [cccl-prefer-cuda-ptx]
  return result;
}

unsigned named_operands(unsigned value)
{
  unsigned result;
  asm("bfind.u32 %[dst], %[src];" : [dst] "=r"(result) : [src] "r"(value));
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: Prefer cuda::ptx wrappers for 'bfind.u32'. Note candidate(s): cuda::ptx::bfind() [cccl-prefer-cuda-ptx]
  return result;
}

void instructions_in_one_block()
{
  // The label and branch operand both spell a catalog opcode.
  asm volatile("{ .reg .b32 r; bra trap; trap: bfind.u32 r, 1; bfind.shiftamt.u32 r, r; }");
  // CHECK-MESSAGES-DAG: :[[@LINE-1]]:16: warning: Prefer cuda::ptx wrappers for 'bfind.u32'. Note candidate(s): cuda::ptx::bfind() [cccl-prefer-cuda-ptx]{{$}}
  // CHECK-MESSAGES-DAG: :[[@LINE-2]]:16: warning: Prefer cuda::ptx wrappers for 'bfind.shiftamt.u32'. Note candidate(s): cuda::ptx::bfind_shiftamt() [cccl-prefer-cuda-ptx]{{$}}
  // CHECK-MESSAGES-NOT: warning:
}

void read_special_register()
{
  asm volatile("{ .reg .u32 tid; mov.u32 tid, %tid.x; }");
}

void repeated_fence()
{
  asm volatile("fence.sc.gpu; fence.sc.gpu;" ::: "memory");
  // CHECK-MESSAGES: :[[@LINE-1]]:16: warning: Prefer cuda::ptx wrappers for 'fence.sc.gpu'. Note candidate(s): cuda::ptx::fence() [cccl-prefer-cuda-ptx]
}

// CHECK-FIXES-COUNT-8: DiagnosticName: cccl-prefer-cuda-ptx
// CHECK-FIXES: Replacements: []
// CHECK-FIXES-NOT: DiagnosticName:
// clang-format on
