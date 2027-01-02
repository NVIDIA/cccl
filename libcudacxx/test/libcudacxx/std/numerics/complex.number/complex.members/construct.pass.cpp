//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/complex>

// constexpr complex(const T& re = T(), const T& im = T());

#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <cuda/std/limits>
#include <cuda/std/utility>

#include "cuda_fp_types.h"
#include "test_macros.h"

template <class T>
TEST_FUNC constexpr void test_constexpr()
{
  {
    constexpr cuda::std::complex<T> c;
    static_assert(c.real() == 0);
    static_assert(c.imag() == 0);
  }
  {
    constexpr cuda::std::complex<T> c = 7.5;
    static_assert(c.real() == 7.5);
    static_assert(c.imag() == 0);
  }
  {
    constexpr cuda::std::complex<T> c(8.5);
    static_assert(c.real() == 8.5);
    static_assert(c.imag() == 0);
  }
  {
    constexpr cuda::std::complex<T> c(10.5, -9.5);
    static_assert(c.real() == 10.5);
    static_assert(c.imag() == -9.5);
  }
}

template <class T>
TEST_FUNC constexpr bool test_copy_move()
{
  using C = cuda::std::complex<T>;
  const C original{cuda::std::numeric_limits<T>::quiet_NaN(), cuda::std::numeric_limits<T>::infinity()};
  C copy        = original;
  const C moved = cuda::std::move(copy);
  return cuda::std::isnan(moved.real()) && cuda::std::isinf(moved.imag());
}

template <class T>
TEST_FUNC constexpr void test_nonconstexpr()
{
  {
    const cuda::std::complex<T> c;
    assert(c.real() == T(0));
    assert(c.imag() == T(0));
  }
  {
    const cuda::std::complex<T> c = T(7.5);
    assert(c.real() == T(7.5));
    assert(c.imag() == T(0));
  }
  {
    const cuda::std::complex<T> c(8.5);
    assert(c.real() == T(8.5));
    assert(c.imag() == T(0));
  }
  {
    const cuda::std::complex<T> c(10.5, -9.5);
    assert(c.real() == T(10.5));
    assert(c.imag() == T(-9.5));
  }
}

template <class T>
TEST_FUNC void test()
{
  test_nonconstexpr<T>();
  if constexpr (!cuda::std::__is_nvfp16_v<T>)
  {
    test_constexpr<T>();
  }
  assert(test_copy_move<T>());
#ifdef _CCCL_BUILTIN_IS_CONSTANT_EVALUATED
  static_assert(test_copy_move<T>());
#endif // _CCCL_BUILTIN_IS_CONSTANT_EVALUATED
}

int main(int, char**)
{
  test<float>();
  test<double>();
#if _CCCL_HAS_LONG_DOUBLE()
  test<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()
#if _LIBCUDACXX_HAS_NVFP16()
  test<__half>();
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  test<__nv_bfloat16>();
#endif // _LIBCUDACXX_HAS_NVBF16()

  return 0;
}
