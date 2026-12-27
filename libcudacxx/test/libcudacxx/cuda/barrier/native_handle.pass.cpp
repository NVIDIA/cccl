//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: pre-sm-80

// UNSUPPORTED: force-tile
// error: asm statement is unsupported in tile code

#include <cuda/barrier>
#include <cuda/std/cstdint>

#include <nv/target>

#include "cuda_space_selector.h"
#include "test_macros.h"

TEST_NV_DIAG_SUPPRESS(static_var_with_dynamic_init)
TEST_NV_DIAG_SUPPRESS(set_but_not_used)

TEST_DEVICE_FUNC void test()
{
  __shared__ cuda::barrier<cuda::thread_scope_block>* b;
  shared_memory_selector<cuda::barrier<cuda::thread_scope_block>, constructor_initializer> sel;
  b = sel.construct(2);

  [[maybe_unused]] uint64_t token;
  asm volatile("mbarrier.arrive.b64 %0, [%1];" : "=l"(token) : "l"(cuda::device::barrier_native_handle(*b)) : "memory");

  b->arrive_and_wait();
}

int main(int argc, char** argv)
{
  NV_IF_TARGET(NV_PROVIDES_SM_80, test();)

  return 0;
}
