//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/__cmath/is_ftz_enabled.h>
#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

#include <nv/target>

int main(int, char**)
{
  // Multiplication produces a subnormal unless the device flushes the result to zero.
  NV_IF_TARGET(NV_IS_DEVICE,
               (volatile float min_normal = cuda::std::numeric_limits<float>::min();
                assert(cuda::std::__is_ftz_enabled() == (cuda::std::bit_cast<uint32_t>(min_normal * 0.5f) == 0));))
  return 0;
}
