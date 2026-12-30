//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: nvrtc
// The host standard library is not available

// clang-format off
#include <disable_nvfp_conversions_and_operators.h>
// clang-format on

#include <cuda/std/cassert>
#include <cuda/std/complex>

#include <nv/target>

#include <complex>

#include "cuda_fp_types.h"
#include "test_macros.h"

// The operators of T are disabled, so the values are compared after a conversion back to U
template <class T, class U>
void test_std_complex()
{
  std::complex<U> real_imag{static_cast<U>(42.0), static_cast<U>(112.0)};

  cuda::std::complex<T> converting{real_imag};
  assert(cuda::std::complex<U>{converting} == real_imag);

  cuda::std::complex<T> assigning{};
  assigning = real_imag;
  assert(cuda::std::complex<U>{assigning} == real_imag);

  std::complex<U> twice{static_cast<U>(84.0), static_cast<U>(224.0)};
  assigning += real_imag;
  assert(cuda::std::complex<U>{assigning} == twice);

  assigning -= real_imag;
  assert(cuda::std::complex<U>{assigning} == real_imag);
}

void test()
{
#if _LIBCUDACXX_HAS_NVFP16()
  test_std_complex<__half, float>();
  test_std_complex<__half, double>();
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  test_std_complex<__nv_bfloat16, float>();
  test_std_complex<__nv_bfloat16, double>();
#endif // _LIBCUDACXX_HAS_NVBF16()
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (test();));

  return 0;
}
