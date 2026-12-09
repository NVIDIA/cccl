//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/utility>

#include <cuda/experimental/coop/group>

__device__ void test_negative_id()
{
  // expected-error {{"Invalid native warp barrier id"}}
  [[maybe_unused]] const cuda::experimental::coop::interwarp_synchronizer synchronizer{
    cuda::std::integer_sequence<int, -1>{}};
}

int main() {}
