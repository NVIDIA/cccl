//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef TEST_SIMD_CODEGEN_INTEGER_CONVERSION_HELPERS_H
#define TEST_SIMD_CODEGEN_INTEGER_CONVERSION_HELPERS_H

#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/std/cstring>
#include <cuda/std/simd>

// Pass packed values through the device ABI. Copy only the active lane bytes of a short vector.
template <class V, class Packed>
__device__ V unpack_lanes(Packed in)
{
  static_assert(sizeof(in) == sizeof(typename V::value_type) * V::size());
  if constexpr (sizeof(V) == sizeof(in))
  {
    return cuda::std::bit_cast<V>(in);
  }
  else
  {
    V value{};
    cuda::std::memcpy(&value, &in, sizeof(in));
    return value;
  }
}

template <class Packed, class V>
__device__ Packed pack_lanes(const V& value)
{
  cuda::std::array<typename V::value_type, V::size()> lanes{};
  cuda::std::simd::unchecked_store(value, lanes);
  return cuda::std::bit_cast<Packed>(lanes);
}

// Make each pair of halfwords observable as one output register.
template <class T>
__device__ uint2 pack_halfwords(cuda::std::simd::vec<T, 4> value)
{
  const auto lo = static_cast<cuda::std::uint16_t>(value[0]) | (static_cast<cuda::std::uint32_t>(value[1]) << 16);
  const auto hi = static_cast<cuda::std::uint16_t>(value[2]) | (static_cast<cuda::std::uint32_t>(value[3]) << 16);
  return {lo, hi};
}

#endif // TEST_SIMD_CODEGEN_INTEGER_CONVERSION_HELPERS_H
