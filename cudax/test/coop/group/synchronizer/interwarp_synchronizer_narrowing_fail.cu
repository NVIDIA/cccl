//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/array>

#include <cuda/experimental/coop/group>

struct FractionalBarrierIds
{
  static constexpr cuda::std::array<double, 2> value{0.0, 1.5};
};

__device__ void test_narrowing()
{
  // expected-error {{"static range elements must be representable in the target type without narrowing"}}
  [[maybe_unused]] const cuda::experimental::coop::interwarp_synchronizer synchronizer{FractionalBarrierIds{}};
}

int main() {}
