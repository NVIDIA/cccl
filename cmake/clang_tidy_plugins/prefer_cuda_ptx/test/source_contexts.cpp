// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// clang-format off
// CLANG_TIDY_CONFIG_BEGIN
// Checks: cccl-prefer-cuda-ptx
// CLANG_TIDY_CONFIG_END

// CHECK-MESSAGES: {{^}}4 warnings generated.
// CHECK-MESSAGES-NOT: warning:
namespace cuda::ptx
{
void wrapper() { asm("trap;"); }
}

namespace cuda::ptx::detail
{
void wrapper_implementation() { asm("trap;"); }
}

namespace cuda::detail
{
void outside_ptx() { asm("trap;"); }
// CHECK-MESSAGES: :[[@LINE-1]]:26: warning: Prefer cuda::ptx wrappers for 'trap'. Note candidate(s): cuda::ptx::trap() [cccl-prefer-cuda-ptx]{{$}}
// CHECK-MESSAGES-NOT: warning:
}

namespace unrelated::cuda::ptx
{
void same_namespace_suffix() { asm("trap;"); }
// CHECK-MESSAGES: :[[@LINE-1]]:36: warning: Prefer cuda::ptx wrappers for 'trap'. Note candidate(s): cuda::ptx::trap() [cccl-prefer-cuda-ptx]{{$}}
// CHECK-MESSAGES-NOT: warning:
}

#define PTX_TRAP() asm("trap;")

void trap_from_macro()
{
  PTX_TRAP();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: Prefer cuda::ptx wrappers for 'trap'. Note candidate(s): cuda::ptx::trap() [cccl-prefer-cuda-ptx]
  // CHECK-MESSAGES: note: expanded from macro 'PTX_TRAP'
}

template <class T>
void trap_if_zero(T value)
{
  if (value == 0)
  {
    asm("trap;");
    // CHECK-MESSAGES: :[[@LINE-1]]:9: warning: Prefer cuda::ptx wrappers for 'trap'. Note candidate(s): cuda::ptx::trap() [cccl-prefer-cuda-ptx]
  }
}

template void trap_if_zero(int);
template void trap_if_zero(long);

// CHECK-FIXES-COUNT-4: DiagnosticName: cccl-prefer-cuda-ptx
// CHECK-FIXES-NOT: DiagnosticName:
// clang-format on
