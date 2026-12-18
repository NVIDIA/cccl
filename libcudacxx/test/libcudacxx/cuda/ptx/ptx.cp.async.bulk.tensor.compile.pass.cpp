//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: asm statement is unsupported in tile code

// UNSUPPORTED: libcpp-has-no-threads

// Suppress warning for using .shared::cluster.global on non-arch-specific SM versions
// ADDITIONAL_COMPILE_OPTIONS_CUDA: -Xptxas=--suppress-async-bulk-multicast-advisory-warning

// <cuda/ptxs/cp_async_bulk_tensor.h>

#include <cuda/ptxs/cp_async_bulk_tensor.h>

#include "generated/cp_async_bulk_tensor.h"
#include "generated/cp_async_bulk_tensor_gather_scatter.h"

int main(int, char**)
{
  return 0;
}
