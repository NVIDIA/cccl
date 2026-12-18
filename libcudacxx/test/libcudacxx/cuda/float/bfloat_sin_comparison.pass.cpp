//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//
// UNSUPPORTED: nvrtc, nvcc-11, nvcc-12.0, nvcc-12.1
// Fast device intrinsics do not produce bit-identical results to host math over every input.
// UNSUPPORTED: fast-math

#include <cuda/std/cmath>

#include <nv/target>

#include "host_device_comparison.h"
#include "test_macros.h"

struct func
{
  TEST_HOST_DEVICE_FUNC __nv_bfloat16 operator()(cuda::std::size_t i) const
  {
    auto raw = __nv_bfloat16_raw();
    raw.x    = (unsigned short) i;
    return cuda::std::sin(__nv_bfloat16(raw));
  }
};

void test()
{
  compare_host_device<__nv_bfloat16>(func());
}

int main(int argc, char** argv)
{
  NV_IF_TARGET(NV_IS_HOST, { test(); })

  return 0;
}
