//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/memory>

#include <test_macros.h>

int main(int, char**)
{
// the alignment check is disabled when it is not possible to evaluate the alignment at compile time
#ifdef _CCCL_BUILTIN_IS_CONSTANT_EVALUATED
  auto ptr                  = cuda::std::bit_cast<int*>(uintptr_t{0x4});
  volatile auto aligned_ptr = cuda::std::assume_aligned<64>(ptr);
  assert(ptr + 1 == aligned_ptr);
  unused(aligned_ptr);
  return 0;
#else
  return 1;
#endif // _CCCL_BUILTIN_IS_CONSTANT_EVALUATED
}
