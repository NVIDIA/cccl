//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: no_execute
// This test exercises the ordering precondition at runtime.
// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_ENABLE_ASSERTIONS

#include <cuda/iterator>

#include "test_macros.h"

int main(int, char**)
{
  int buffer[8]{};
  cuda::strided_iterator backward{buffer + 7, -2};
  cuda::strided_iterator forward{buffer + 1, 2};

  unused(backward < forward);
  return 0;
}
