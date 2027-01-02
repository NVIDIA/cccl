//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__complex_>
#include <cuda/functional>
#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
#include <cuda/type_traits>

#if _CCCL_HOSTED()
#  include <complex>
#endif // _CCCL_HOSTED()

#include <nv/target>

#include "cuda_fp_types.h"
#include "test_macros.h"

// Compile-time checks

template <class Op, class C, bool Associative, bool Commutative, bool Identity, bool Absorbing>
TEST_FUNC constexpr void test_properties()
{
  static_assert(cuda::is_associative_v<Op, C> == Associative);
  static_assert(cuda::is_commutative_v<Op, C> == Commutative);
  static_assert(cuda::has_identity_element_v<Op, C> == Identity);
  static_assert(cuda::has_absorbing_element_v<Op, C> == Absorbing);
}

template <class C, class OpArg>
TEST_FUNC constexpr bool test_operator_properties()
{
  using U                 = cuda::std::remove_cv_t<C>;
  using T                 = typename U::value_type;
  using Add               = cuda::std::plus<OpArg>;
  using Mul               = cuda::std::multiplies<OpArg>;
  constexpr bool integral = cuda::std::is_integral_v<T>;

  test_properties<Add, C, integral, true, true, false>();
  test_properties<Mul, C, integral, true, integral, integral>();

  // false properties
  test_properties<cuda::std::minus<OpArg>, C, false, false, false, false>();
  test_properties<cuda::std::divides<OpArg>, C, false, false, false, false>();
  test_properties<cuda::std::bit_and<OpArg>, C, false, false, false, false>();
  test_properties<cuda::std::plus<int>, C, false, false, false, false>();
  test_properties<cuda::std::multiplies<int>, C, false, false, false, false>();

  test_properties<cuda::std::plus<>, cuda::std::complex<int>, false, false, false, false>();
  test_properties<cuda::std::multiplies<>, cuda::std::complex<int>, false, false, false, false>();
  test_properties<cuda::std::plus<>, cuda::complex<bool>, false, false, false, false>();
  test_properties<cuda::std::multiplies<>, cuda::complex<bool>, false, false, false, false>();

  static_assert(cuda::std::is_same_v<decltype(cuda::identity_element<Add, C>()), U>);
  if constexpr (integral)
  {
    static_assert(cuda::std::is_same_v<decltype(cuda::identity_element<Mul, C>()), U>);
    static_assert(cuda::std::is_same_v<decltype(cuda::absorbing_element<Mul, C>()), U>);
  }
  return true;
}

// Compile-time and runtime checks

template <class C, class OpArg>
TEST_FUNC constexpr bool test_identity_absorbing_elements()
{
  using U   = cuda::std::remove_cv_t<C>;
  using T   = typename U::value_type;
  auto zero = cuda::identity_element<cuda::std::plus<OpArg>, C>();
  if constexpr (cuda::std::is_integral_v<T>)
  {
    auto one       = cuda::identity_element<cuda::std::multiplies<OpArg>, C>();
    auto absorbing = cuda::absorbing_element<cuda::std::multiplies<OpArg>, C>();
    return zero.real() == T{0} && zero.imag() == T{0} && one.real() == T{1} && one.imag() == T{0}
        && absorbing.real() == T{0} && absorbing.imag() == T{0};
  }
  else if constexpr (cuda::std::__is_nvfp16_v<T>)
  {
    // Both 16-bit formats encode negative zero as 0x8000. Their comparison operators are not constexpr.
    return cuda::std::bit_cast<cuda::std::uint16_t>(zero.real()) == 0x8000
        && cuda::std::bit_cast<cuda::std::uint16_t>(zero.imag()) == 0x8000;
  }
  else
  {
    static_assert(cuda::is_floating_point_v<T>);
    return zero.real() == T{0} && zero.imag() == T{0} && cuda::std::signbit(zero.real())
        && cuda::std::signbit(zero.imag());
  }
}

template <class C, class OpArg>
TEST_FUNC void test_operators()
{
  using U = cuda::std::remove_cv_t<C>;
  using T = typename U::value_type;
  test_operator_properties<C, OpArg>();

  // signbit needs constexpr bit_cast. Clang rejects the padding bits in x86 extended precision.
  constexpr bool constexpr_signbit =
    _CCCL_HAS_CONSTEXPR_BIT_CAST()
    && !(_CCCL_COMPILER(CLANG) && cuda::std::__fp_format_of_v<T> == cuda::std::__fp_format::__fp80_x86);
  if constexpr (cuda::std::is_integral_v<T> || constexpr_signbit)
  {
    static_assert(test_identity_absorbing_elements<C, OpArg>());
  }
  assert((test_identity_absorbing_elements<C, OpArg>()));

  // cuda::complex has no arithmetic operators
  if constexpr (!cuda::std::is_same_v<U, cuda::complex<T>>)
  {
    const auto zero = cuda::identity_element<cuda::std::plus<OpArg>, C>();
    const U value{T{3}, T{-4}};
    assert(value + zero == value && zero + value == value);
  }
}

// Test dispatch

template <class C>
TEST_FUNC void test_complex()
{
  test_operators<C, C>();
  test_operators<C, void>();
  test_operators<const C, C>();
  test_operators<volatile C, void>();
  test_operators<const volatile C, C>();
}

template <class T>
TEST_FUNC void test_std_floating_point()
{
  test_complex<cuda::std::complex<T>>();
  test_complex<cuda::complex<T>>();
#if _CCCL_HOSTED()
  NV_IF_TARGET(NV_IS_HOST, (test_complex<std::complex<T>>();))
#endif // _CCCL_HOSTED()
}

TEST_FUNC bool test()
{
  // test cuda::std::complex, cuda::complex, and std::complex
  test_std_floating_point<float>();
  test_std_floating_point<double>();
#if _CCCL_HAS_LONG_DOUBLE()
  test_std_floating_point<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()

// __half and __nv_bfloat16 are supported only by cuda::std::complex
#if _LIBCUDACXX_HAS_NVFP16()
  test_complex<cuda::std::complex<__half>>();
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  test_complex<cuda::std::complex<__nv_bfloat16>>();
#endif // _LIBCUDACXX_HAS_NVBF16()

  // integers and __float128 are supported only by cuda::complex
  test_complex<cuda::complex<int>>();
  test_complex<cuda::complex<unsigned long long>>();
#if _CCCL_HAS_FLOAT128()
  test_complex<cuda::complex<__float128>>();
#endif // _CCCL_HAS_FLOAT128()
  return true;
}

int main(int, char**)
{
  assert(test());
  return 0;
}
