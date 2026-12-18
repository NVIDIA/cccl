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
  // 16-byte aligned copy from global to shared memory with a shared memory pipeline, which uses cp.async.bulk on SM90+.
  // We only test this single combination, since testing all combinations again would blow up the compile time.
  NV_IF_TARGET(
    NV_IS_DEVICE,
    (test_fully_specialized<cuda::thread_scope_block,
                            aligned_large_type,
                            global_memory_selector,
                            shared_memory_selector,
                            shared_memory_selector,
                            2>();))

  return 0;
}
