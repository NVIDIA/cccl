//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function from a __host__ __device__ __tile__ function is not allowed

// fma for __half and __nv_bfloat16 rounds once, on the host as well as on the device. The triples below round
// differently when x * y + z is first rounded to float and then to the 16-bit type; the expected results are the
// correctly rounded ones, computed with binary128.

#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>

#include "test_macros.h"

#if _LIBCUDACXX_HAS_NVFP16()
#  include <cuda_fp16.h>
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
#  include <cuda_bf16.h>
#endif // _LIBCUDACXX_HAS_NVBF16()

struct fma_case
{
  cuda::std::uint16_t x, y, z, expected;
};

template <class T, cuda::std::size_t N>
TEST_HOST_DEVICE_FUNC void test_cases(const fma_case (&cases)[N])
{
  for (const auto& c : cases)
  {
    const T r = cuda::std::fma(cuda::std::bit_cast<T>(c.x), cuda::std::bit_cast<T>(c.y), cuda::std::bit_cast<T>(c.z));
    assert(cuda::std::bit_cast<cuda::std::uint16_t>(r) == c.expected);
  }
}

TEST_HOST_DEVICE_FUNC void test()
{
#if _LIBCUDACXX_HAS_NVFP16()
  const fma_case half_cases[] = {
    {0x61c0, 0x5578, 0x10a0, 0x7bdd}, // 64400.0005646: float rounds to the midpoint 64400
    {0x4c20, 0x65b0, 0x8b8a, 0x75dd},
    {0xe008, 0xac40, 0x0002, 0x5049},
    {0x05dc, 0x2f2b, 0x1657, 0x1661},
    {0x9c8b, 0x8e46, 0x840c, 0x83ef}, // subnormal result
    {0x8000, 0x3c00, 0x8000, 0x8000}, // -0 * 1 + -0 = -0
    {0x8000, 0x3c00, 0x0000, 0x0000}, // -0 * 1 + +0 = +0
  };
  test_cases<__half>(half_cases);
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  const fma_case bf16_cases[] = {
    {0x6f20, 0xc1ca, 0xd864, 0xf17d},
    {0xa850, 0x4768, 0x9d9e, 0xb03d},
    {0xc630, 0x9b68, 0x86bf, 0x221f},
    {0x42e8, 0x62d0, 0x010a, 0x663d}, // x * y is a midpoint, the tiny z decides the direction
    {0xbe40, 0xed3a, 0x9edc, 0x6c0b},
    {0x8000, 0x3f80, 0x8000, 0x8000},
  };
  test_cases<__nv_bfloat16>(bf16_cases);
#endif // _LIBCUDACXX_HAS_NVBF16()
}

int main(int, char**)
{
  test();
  return 0;
}
