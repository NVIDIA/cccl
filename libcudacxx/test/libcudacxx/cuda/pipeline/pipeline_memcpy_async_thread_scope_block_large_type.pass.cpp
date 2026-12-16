//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: pre-sm-70

// UNSUPPORTED: force-tile
// error: asm statement unsupported in tile mode

#include <cuda/std/atomic>

#include "pipeline_memcpy_async_thread_scope_generic.h"

int main(int argc, char** argv)
{
  test_select_source<cuda::thread_scope_block, large_type>();
  test_select_source<cuda::thread_scope_block, aligned_large_type>();

  return 0;
}
