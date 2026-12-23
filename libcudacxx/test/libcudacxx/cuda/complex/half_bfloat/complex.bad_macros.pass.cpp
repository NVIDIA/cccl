//===----------------------------------------------------------------------===//
//
// Part of the libcu++ Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

// clang-format off
#include <disable_nvfp_conversions_and_operators.h>
// clang-format on

#include <cuda/std/cassert>
#include <cuda/std/complex>

#include "cuda_fp_types.h"
#include "test_macros.h"

template <class T, class U>
TEST_HOST_DEVICE_FUNC void test_assignment(cuda::std::complex<U> v = {})
{
  cuda::std::complex<T> converting(v);

  cuda::std::complex<T> assigning{};
  assigning = v;
  assigning += v;
  assigning -= v;
}

#if _LIBCUDACXX_HAS_NVFP16()
TEST_HOST_DEVICE_FUNC __half from_float(float value, __half)
{
  return __float2half(value);
}

TEST_HOST_DEVICE_FUNC float to_float(__half value)
{
  return __half2float(value);
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
TEST_HOST_DEVICE_FUNC __nv_bfloat16 from_float(float value, __nv_bfloat16)
{
  return __float2bfloat16(value);
}

TEST_HOST_DEVICE_FUNC float to_float(__nv_bfloat16 value)
{
  return __bfloat162float(value);
}
#endif // _LIBCUDACXX_HAS_NVBF16()

// The members that only read, write, compare or combine the parts with a value of the same type
template <class T>
TEST_HOST_DEVICE_FUNC void test_members()
{
  T re = from_float(42.0f, T{});
  T im = from_float(112.0f, T{});

  cuda::std::complex<T> value{};
  value.real(re);
  value.imag(im);
  assert(to_float(value.real()) == 42.0f);
  assert(to_float(value.imag()) == 112.0f);

  volatile cuda::std::complex<T> volatile_value{};
  volatile_value.real(re);
  volatile_value.imag(im);
  assert(to_float(volatile_value.real()) == 42.0f);
  assert(to_float(volatile_value.imag()) == 112.0f);

  cuda::std::complex<T> same{re, im};
  assert(value == same);
  assert(!(value != same));

  value = re;
  assert(to_float(value.real()) == 42.0f);
  assert(to_float(value.imag()) == 0.0f);
  assert(value != same);

  value.imag(re);
  value += im;
  assert(to_float(value.real()) == 154.0f);
  assert(to_float(value.imag()) == 42.0f);

  value -= re;
  assert(to_float(value.real()) == 112.0f);
  assert(to_float(value.imag()) == 42.0f);

  T two = from_float(2.0f, T{});
  value *= two;
  assert(to_float(value.real()) == 224.0f);
  assert(to_float(value.imag()) == 84.0f);

  value /= two;
  assert(to_float(value.real()) == 112.0f);
  assert(to_float(value.imag()) == 42.0f);

  // A braced list converts to a complex of the same type
  value += {re, im};
  assert(to_float(value.real()) == 154.0f);
  assert(to_float(value.imag()) == 154.0f);

  value -= {re, im};
  assert(to_float(value.real()) == 112.0f);
  assert(to_float(value.imag()) == 42.0f);
}

TEST_HOST_DEVICE_FUNC void test()
{
#if _LIBCUDACXX_HAS_NVFP16()
  test_assignment<__half, float>();
  test_assignment<__half, double>();
  test_assignment<float, __half>();
  test_assignment<double, __half>();
  test_members<__half>();
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  test_assignment<__nv_bfloat16, float>();
  test_assignment<__nv_bfloat16, double>();
  test_assignment<float, __nv_bfloat16>();
  test_assignment<double, __nv_bfloat16>();
  test_members<__nv_bfloat16>();
#endif // _LIBCUDACXX_HAS_NVBF16()
}

int main(int arg, char** argv)
{
  test();
  return 0;
}
