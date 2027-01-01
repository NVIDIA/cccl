//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: asm statement is unsupported in tile code

#include <cuda/annotated_ptr>
#include <cuda/std/cassert>

#include <nv/target>

#include "test_macros.h"
#include "utils.h"

template <typename T, typename U>
TEST_DEVICE_FUNC __noinline__ void shared_mem_test_dev()
{
  T* smem  = shared_alloc<T, 128>();
  smem[10] = 42;

  cuda::annotated_ptr<U, cuda::access_property::shared> p{smem + 10};

  assert(*p == 42);
}

TEST_DEVICE_FUNC __noinline__ void test_all()
{
  shared_mem_test_dev<int, int>();
  shared_mem_test_dev<int, const int>();
  shared_mem_test_dev<int, volatile int>();
  shared_mem_test_dev<int, const volatile int>();
}

int main(int argc, char** argv)
{
  NV_IF_TARGET(NV_IS_DEVICE, (test_all();))
  return 0;
}
