//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// The complex math functions are not available in tile code
// UNSUPPORTED: force-tile

// <cuda/std/complex> does not include <cuda_fp16.h> and <cuda_bf16.h>. libcu++ only forward declares __half and
// __nv_bfloat16, so everything that does not require those types to be complete must work without the two headers.

#include <cuda/std/complex>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include "test_macros.h"

#if defined(__CUDA_FP16_H__) || defined(__CUDA_BF16_H__)
#  error "<cuda/std/complex> must not include <cuda_fp16.h> or <cuda_bf16.h>"
#endif // defined(__CUDA_FP16_H__) || defined(__CUDA_BF16_H__)

// Naming a specialization of complex does not instantiate it
template <class T>
TEST_FUNC void test_incomplete()
{
  static_assert(cuda::std::tuple_size<cuda::std::complex<T>>::value == 2);
  static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<0, cuda::std::complex<T>>, T>);
  static_assert(cuda::std::is_same_v<cuda::std::tuple_element_t<1, cuda::std::complex<T>>, T>);
}

// The overloads for __half and __nv_bfloat16 take part in the overload resolution of the calls below
template <class T>
TEST_FUNC void test_complete()
{
  cuda::std::complex<T> z{T(1), T(2)};
  z += cuda::std::complex<T>{T(3), T(4)};
  z *= T(2);
  z = cuda::std::pow(cuda::std::exp(z), cuda::std::sqrt(z));
  unused(z == cuda::std::log(z));
}

int main(int, char**)
{
#if _LIBCUDACXX_HAS_NVFP16()
  test_incomplete<__half>();
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  test_incomplete<__nv_bfloat16>();
#endif // _LIBCUDACXX_HAS_NVBF16()

  test_complete<float>();
  test_complete<double>();

  return 0;
}
