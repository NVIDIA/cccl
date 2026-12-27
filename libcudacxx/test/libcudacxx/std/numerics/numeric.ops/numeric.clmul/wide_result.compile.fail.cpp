//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// [numeric.clmul], wide_result requires an unsigned integer type

#include <cuda/std/numeric>

int main(int, char**)
{
  // expected-error@*:* {{wide_result requires an unsigned integer type}}
  (void) sizeof(cuda::std::wide_result<int>);
  return 0;
}
