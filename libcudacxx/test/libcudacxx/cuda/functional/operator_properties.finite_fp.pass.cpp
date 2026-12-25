//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//

#include <cuda/functional>
#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include "cuda_fp_types.h"
#include "test_macros.h"

template <class Op, class T>
TEST_FUNC void test_elements(unsigned char expected_identity, unsigned char expected_absorbing)
{
  static_assert(cuda::has_identity_element_v<Op, T>);
  static_assert(cuda::has_absorbing_element_v<Op, T>);

  static_assert(cuda::std::is_same_v<decltype(cuda::identity_element<Op, T>()), T>);
  static_assert(cuda::std::is_same_v<decltype(cuda::absorbing_element<Op, T>()), T>);

  constexpr T identity = cuda::identity_element<Op, T>();

  constexpr T absorbing = cuda::absorbing_element<Op, T>();

  assert(cuda::std::bit_cast<unsigned char>(identity) == expected_identity);

  assert(cuda::std::bit_cast<unsigned char>(absorbing) == expected_absorbing);
}

template <class T>
TEST_FUNC void test_finite_type(unsigned char upper_bits, unsigned char lower_bits)
{
  static_assert(cuda::is_floating_point_v<T>);
  static_assert(cuda::is_pseudo_associative_v<cuda::std::plus<>, T>);
  static_assert(cuda::is_pseudo_associative_v<cuda::std::multiplies<T>, T>);
  static_assert(!cuda::std::numeric_limits<T>::has_infinity);

  test_elements<cuda::minimum<>, T>(upper_bits, lower_bits);

  test_elements<cuda::maximum<>, T>(lower_bits, upper_bits);

  test_elements<cuda::minimum<T>, T>(upper_bits, lower_bits);

  test_elements<cuda::maximum<T>, T>(lower_bits, upper_bits);
}

TEST_FUNC void test()
{
#if _CCCL_HAS_NVFP8_E4M3()
  test_finite_type<__nv_fp8_e4m3>(0x7e, 0xfe);
#endif // _CCCL_HAS_NVFP8_E4M3()

#if _CCCL_HAS_NVFP8_UE5M3()
  test_finite_type<__nv_fp8_ue5m3>(0xfe, 0x00);
#endif // _CCCL_HAS_NVFP8_UE5M3()

#if _CCCL_HAS_NVFP8_E8M0()
  test_finite_type<__nv_fp8_e8m0>(0xfe, 0x00);
#endif // _CCCL_HAS_NVFP8_E8M0()

#if _CCCL_HAS_NVFP6_E2M3()
  test_finite_type<__nv_fp6_e2m3>(0x1f, 0x3f);
#endif // _CCCL_HAS_NVFP6_E2M3()

#if _CCCL_HAS_NVFP6_E3M2()
  test_finite_type<__nv_fp6_e3m2>(0x1f, 0x3f);
#endif // _CCCL_HAS_NVFP6_E3M2()

#if _CCCL_HAS_NVFP4_E2M1()
  test_finite_type<__nv_fp4_e2m1>(0x07, 0x0f);
#endif // _CCCL_HAS_NVFP4_E2M1()
}

int main(int, char**)
{
  test();
  return 0;
}
