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

// conj-if-needed uses the conj found by argument-dependent lookup ([linalg.helpers.concepts]), so conjugated()
// conjugates any complex type with an ADL-visible conj, and leaves real types, including the extended floating-point
// types, unchanged.

#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <cuda/std/linalg>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>

#include "test_macros.h"

#if _LIBCUDACXX_HAS_NVFP16()
#  include <cuda_fp16.h>
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
#  include <cuda_bf16.h>
#endif // _LIBCUDACXX_HAS_NVBF16()

namespace user
{
struct cplx
{
  double re;
  double im;
};

TEST_HOST_DEVICE_FUNC constexpr cplx conj(const cplx& z) noexcept
{
  return cplx{z.re, -z.im};
}
} // namespace user

TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 bool test_user_complex()
{
  user::cplx data[2] = {{1.0, 2.0}, {3.0, -4.0}};
  cuda::std::mdspan<user::cplx, cuda::std::dextents<int, 2>> a(data, 1, 2);

  auto c = cuda::std::linalg::conjugated(a);
  static_assert(cuda::std::is_same_v<typename decltype(c)::element_type, const user::cplx>);
  assert(c(0, 0).re == 1.0 && c(0, 0).im == -2.0);
  assert(c(0, 1).re == 3.0 && c(0, 1).im == 4.0);

  auto h = cuda::std::linalg::conjugate_transposed(a);
  assert(h(1, 0).re == 3.0 && h(1, 0).im == 4.0);

  // conjugating twice gives back the original accessor
  auto cc = cuda::std::linalg::conjugated(c);
  static_assert(cuda::std::is_same_v<decltype(cc), decltype(a)>);
  assert(cc(0, 0).im == 2.0);
  return true;
}

TEST_HOST_DEVICE_FUNC void test_std_complex()
{
  cuda::std::complex<float> data[1] = {{1.0f, 2.0f}};
  cuda::std::mdspan<cuda::std::complex<float>, cuda::std::dextents<int, 1>> a(data, 1);
  auto c = cuda::std::linalg::conjugated(a);
  assert(c(0) == cuda::std::complex<float>(1.0f, -2.0f));
}

template <class T>
TEST_HOST_DEVICE_FUNC void test_real()
{
  T data[1] = {T(1)};
  cuda::std::mdspan<T, cuda::std::dextents<int, 1>> a(data, 1);
  auto c = cuda::std::linalg::conjugated(a);
  static_assert(cuda::std::is_same_v<decltype(c), decltype(a)>);
}

TEST_HOST_DEVICE_FUNC void test()
{
  test_user_complex();
  test_std_complex();
  test_real<float>();
  test_real<double>();
  test_real<int>();
#if _LIBCUDACXX_HAS_NVFP16()
  test_real<__half>();
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  test_real<__nv_bfloat16>();
#endif // _LIBCUDACXX_HAS_NVBF16()
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020
  static_assert(test_user_complex());
#endif // TEST_STD_VER >= 2020
  return 0;
}
