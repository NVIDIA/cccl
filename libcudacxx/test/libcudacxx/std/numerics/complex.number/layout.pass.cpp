//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/complex>

#include <cuda/std/cassert>
#include <cuda/std/complex>
#include <cuda/std/cstddef>
#include <cuda/std/type_traits>

#include "cuda_fp_types.h"
#include "test_macros.h"

// complex<T> must keep the layout of two adjacent values of type T and its documented alignment
template <class T>
TEST_FUNC constexpr bool has_layout(cuda::std::size_t alignment)
{
  return sizeof(cuda::std::complex<T>) == 2 * sizeof(T) && alignof(cuda::std::complex<T>) == alignment
      && cuda::std::is_standard_layout_v<cuda::std::complex<T>>
      && cuda::std::tuple_size<cuda::std::complex<T>>::value == 2;
}

static_assert(has_layout<float>(2 * sizeof(float)));
static_assert(has_layout<double>(2 * sizeof(double)));
static_assert(cuda::std::is_trivially_copyable_v<cuda::std::complex<float>>);
static_assert(cuda::std::is_trivially_copyable_v<cuda::std::complex<double>>);
#if _LIBCUDACXX_HAS_NVFP16()
static_assert(has_layout<__half>(alignof(__half2)));
static_assert(sizeof(cuda::std::complex<__half>) == sizeof(__half2));
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
static_assert(has_layout<__nv_bfloat16>(alignof(__nv_bfloat162)));
static_assert(sizeof(cuda::std::complex<__nv_bfloat16>) == sizeof(__nv_bfloat162));
#endif // _LIBCUDACXX_HAS_NVBF16()

template <class T>
TEST_FUNC void test()
{
  cuda::std::complex<T> z;
  T* a = (T*) &z;
  assert(T(0) == z.real());
  assert(T(0) == z.imag());
  assert(a[0] == z.real());
  assert(a[1] == z.imag());
  a[0] = 5;
  a[1] = 6;
  assert(a[0] == z.real());
  assert(a[1] == z.imag());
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
