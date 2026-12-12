//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// basic_vec's converting constructors are host/device functions.

// <cuda/std/simd>
// [simd.ctor], converting constructors between integer vectors

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/simd>
#include <cuda/std/type_traits>

#include "test_macros.h"

template <typename From, typename To, int N>
TEST_HOST_DEVICE_FUNC constexpr void test_conversion(cuda::std::uint64_t seed)
{
  cuda::std::array<From, N> values{};
  for (int i = 0; i < N; ++i)
  {
    // Make each byte lane-dependent and alternate the sign bit at every element width.
    const auto pattern   = seed + (i * 0x0101010101010101ULL);
    const auto magnitude = static_cast<From>(pattern & cuda::std::numeric_limits<From>::max());
    values[i]            = i % 2 == 0 ? magnitude : static_cast<From>(~magnitude);
  }

  const cuda::std::simd::vec<From, N> src(values);
  const cuda::std::simd::vec<To, N> dst(src);
  for (int i = 0; i < N; ++i)
  {
    auto value = dst[i];
    if (!cuda::std::__cccl_default_is_constant_evaluated())
    {
      // Observe the actual result even if the conversion told the optimizer its expected value.
      const volatile To observed = value;
      value                      = observed;
    }
    assert(value == static_cast<To>(values[i]));
  }
}

TEST_HOST_DEVICE_FUNC constexpr bool test(cuda::std::uint64_t seed)
{
  using namespace cuda::std;
  test_conversion<int8_t, uint8_t, 7>(seed);
  test_conversion<uint16_t, int16_t, 5>(seed);
  test_conversion<int32_t, uint32_t, 4>(seed);
  test_conversion<int16_t, uint8_t, 5>(seed);
  test_conversion<uint16_t, int8_t, 8>(seed);
  test_conversion<uint32_t, int8_t, 7>(seed);
  test_conversion<int64_t, uint8_t, 8>(seed);
  test_conversion<int32_t, uint16_t, 7>(seed);
  test_conversion<uint64_t, int16_t, 8>(seed);

  test_conversion<int8_t, uint16_t, 8>(seed);
  test_conversion<uint8_t, int16_t, 7>(seed);
  test_conversion<int8_t, uint64_t, 8>(seed);
  test_conversion<int16_t, uint32_t, 7>(seed);
  test_conversion<uint8_t, int32_t, 5>(seed);
  test_conversion<uint16_t, int32_t, 7>(seed);
#if _CCCL_HAS_INT128()
  test_conversion<__uint128_t, int16_t, 5>(seed);
  test_conversion<int16_t, __uint128_t, 7>(seed);
#endif // _CCCL_HAS_INT128()
  return true;
}

int main(int, char**)
{
  constexpr cuda::std::uint64_t seed = 0x1021324354657607ULL;
  const volatile auto runtime_seed   = seed;
  assert(test(runtime_seed));
  static_assert(test(seed));
  return 0;
}
