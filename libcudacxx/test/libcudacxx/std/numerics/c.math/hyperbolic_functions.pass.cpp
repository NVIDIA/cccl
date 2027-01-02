//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error calling a __host__ __device__ function from a __host__ __device__ __tile__ function is not allowed

// ADDITIONAL_COMPILE_OPTIONS_HOST: -fext-numeric-literals
// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_GCC_HAS_EXTENDED_NUMERIC_LITERALS

// <cmath>

#include <cuda/numeric>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include <nv/target>

#include "comparison.h"
#include "test_macros.h"

TEST_DIAG_SUPPRESS_MSVC(4244) // conversion from 'double' to 'float', possible loss of data
TEST_DIAG_SUPPRESS_MSVC(4305) // 'argument': truncation from 'T' to 'float'
TEST_DIAG_SUPPRESS_MSVC(4146) // unary minus operator applied to unsigned type, result still unsigned

template <typename T>
TEST_HOST_DEVICE_FUNC bool is_about_tanh(T val, T expected)
{
  if constexpr (TEST_HAS_CUDA_FAST_MATH && cuda::std::is_same_v<T, float>)
  {
    // __tanhf has a maximum relative error of 2^-11; keep the ordinary tolerance on the host.
    NV_IF_TARGET(NV_IS_DEVICE, (return cuda::isclose(val, expected, 1.0f / 2048.0f);))
  }
  return is_about(val, expected);
}

// __float128 needs more digits than a double literal can hold
template <typename T>
TEST_HOST_DEVICE_FUNC constexpr T cosh_one()
{
#if _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
  if constexpr (cuda::std::is_same_v<T, __float128>)
  {
    return 1.5430806348152437784779056207570616826q;
  }
  else
#endif // _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
  {
    return T(1.543080634815243712409937870688736);
  }
}

template <typename T>
TEST_HOST_DEVICE_FUNC constexpr T sinh_one()
{
#if _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
  if constexpr (cuda::std::is_same_v<T, __float128>)
  {
    return 1.1752011936438014568823818505956008152q;
  }
  else
#endif // _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
  {
    return T(1.175201193643801378385660427738912);
  }
}

template <typename T>
TEST_HOST_DEVICE_FUNC void test_cosh(T val)
{
  using ret = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::cosh(T{})), ret>);

  // 0 is returned unmodified
  assert(eq(cuda::std::cosh(val), T(1.0)));
  assert(eq(cuda::std::cosh(-val), T(1.0)));
  if constexpr (!cuda::std::is_integral_v<T>)
  {
    assert(cuda::std::isinf(cuda::std::cosh(cuda::std::numeric_limits<T>::infinity())));
    assert(cuda::std::isinf(cuda::std::cosh(-cuda::std::numeric_limits<T>::infinity())));
    assert(cuda::std::isnan(cuda::std::cosh(-cuda::std::numeric_limits<T>::signaling_NaN())));
    assert(cuda::std::isnan(cuda::std::cosh(-cuda::std::numeric_limits<T>::quiet_NaN())));

    const T expected = cosh_one<T>();
    assert(is_about(cuda::std::cosh(T(1.0)), expected));
    assert(is_about(cuda::std::cosh(T(-1.0)), expected));
  }

  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(cuda::std::isinf(cuda::std::coshf(cuda::std::numeric_limits<T>::infinity())));
    assert(cuda::std::isinf(cuda::std::coshf(-cuda::std::numeric_limits<T>::infinity())));
    assert(cuda::std::isnan(cuda::std::coshf(-cuda::std::numeric_limits<T>::signaling_NaN())));
    assert(cuda::std::isnan(cuda::std::coshf(-cuda::std::numeric_limits<T>::quiet_NaN())));

    const T expected = T(1.543080634815243712409937870688736);
    assert(is_about(cuda::std::coshf(T(1.0)), expected));
    assert(is_about(cuda::std::coshf(T(-1.0)), expected));
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(cuda::std::isinf(cuda::std::coshl(cuda::std::numeric_limits<T>::infinity())));
    assert(cuda::std::isinf(cuda::std::coshl(-cuda::std::numeric_limits<T>::infinity())));
    assert(cuda::std::isnan(cuda::std::coshl(-cuda::std::numeric_limits<T>::signaling_NaN())));
    assert(cuda::std::isnan(cuda::std::coshl(-cuda::std::numeric_limits<T>::quiet_NaN())));

    const T expected = T(1.543080634815243712409937870688736);
    assert(is_about(cuda::std::coshl(T(1.0)), expected));
    assert(is_about(cuda::std::coshl(T(-1.0)), expected));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
#if _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
  else if constexpr (cuda::std::is_same_v<T, __float128>)
  {
    // the x^4 term is below the precision of binary128
    constexpr T x = T(1.0) / T(1ull << 30);
    assert(is_about(cuda::std::cosh(x), T(1.0) + x * x / T(2.0)));

    // cosh(11357) is finite although exp(11357) overflows. Scaled by 1/4 because is_about adds its arguments
    constexpr T large = 2.3951956167824282074820918523553876244e+4931q;
    assert(is_about(cuda::std::cosh(T(11357.0)) / T(4.0), large));
    assert(is_about(cuda::std::cosh(T(-11357.0)) / T(4.0), large));
    assert(cuda::std::isinf(cuda::std::cosh(T(11358.0))));
    assert(cuda::std::isinf(cuda::std::cosh(T(-11358.0))));
  }
#endif // _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
}

template <typename T>
TEST_HOST_DEVICE_FUNC void test_sinh(T val)
{
  using ret = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::sinh(T{})), ret>);

  // 0 is returned unmodified
  assert(eq(cuda::std::sinh(val), val));
  assert(eq(cuda::std::sinh(-val), -val));
  if constexpr (!cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::sinh(cuda::std::numeric_limits<T>::infinity()), cuda::std::numeric_limits<T>::infinity()));
    assert(eq(cuda::std::sinh(-cuda::std::numeric_limits<T>::infinity()), -cuda::std::numeric_limits<T>::infinity()));
    assert(cuda::std::isnan(cuda::std::sinh(-cuda::std::numeric_limits<T>::signaling_NaN())));
    assert(cuda::std::isnan(cuda::std::sinh(-cuda::std::numeric_limits<T>::quiet_NaN())));

    const T expected = sinh_one<T>();
    assert(is_about(cuda::std::sinh(T(1.0)), expected));
    assert(is_about(cuda::std::sinh(T(-1.0)), -expected));
  }

  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::sinhf(cuda::std::numeric_limits<T>::infinity()), cuda::std::numeric_limits<T>::infinity()));
    assert(eq(cuda::std::sinhf(-cuda::std::numeric_limits<T>::infinity()), -cuda::std::numeric_limits<T>::infinity()));
    assert(cuda::std::isnan(cuda::std::sinhf(-cuda::std::numeric_limits<T>::signaling_NaN())));
    assert(cuda::std::isnan(cuda::std::sinhf(-cuda::std::numeric_limits<T>::quiet_NaN())));

    const T expected = T(1.175201193643801378385660427738912);
    assert(is_about(cuda::std::sinhf(T(1.0)), expected));
    assert(is_about(cuda::std::sinhf(T(-1.0)), -expected));
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(eq(cuda::std::sinhl(cuda::std::numeric_limits<T>::infinity()), cuda::std::numeric_limits<T>::infinity()));
    assert(eq(cuda::std::sinhl(-cuda::std::numeric_limits<T>::infinity()), -cuda::std::numeric_limits<T>::infinity()));
    assert(cuda::std::isnan(cuda::std::sinhl(-cuda::std::numeric_limits<T>::signaling_NaN())));
    assert(cuda::std::isnan(cuda::std::sinhl(-cuda::std::numeric_limits<T>::quiet_NaN())));

    const T expected = T(1.175201193643801378385660427738912);
    assert(is_about(cuda::std::sinhl(T(1.0)), expected));
    assert(is_about(cuda::std::sinhl(T(-1.0)), -expected));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
#if _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
  else if constexpr (cuda::std::is_same_v<T, __float128>)
  {
    // the cubic term is lost in double
    constexpr T x = T(1.0) / T(1ull << 30);
    assert(is_about(cuda::std::sinh(x), x + x * x * x / T(6.0)));

    // subnormals and the sign of zero are preserved
    constexpr T denorm = cuda::std::numeric_limits<T>::denorm_min();
    assert(eq(cuda::std::sinh(denorm), denorm));
    assert(eq(cuda::std::sinh(-denorm), -denorm));
    assert(!cuda::std::signbit(cuda::std::sinh(val)));
    assert(cuda::std::signbit(cuda::std::sinh(-val)));

    // sinh(11357) is finite although exp(11357) overflows. Scaled by 1/4 because is_about adds its arguments
    constexpr T large = 2.3951956167824282074820918523553876244e+4931q;
    assert(is_about(cuda::std::sinh(T(11357.0)) / T(4.0), large));
    assert(is_about(cuda::std::sinh(T(-11357.0)) / T(4.0), -large));
    assert(eq(cuda::std::sinh(T(11358.0)), cuda::std::numeric_limits<T>::infinity()));
    assert(eq(cuda::std::sinh(T(-11358.0)), -cuda::std::numeric_limits<T>::infinity()));
  }
#endif // _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
}

template <typename T>
TEST_HOST_DEVICE_FUNC void test_tanh(T val)
{
  using ret = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::tanh(T{})), ret>);

  // 0 is returned unmodified
  assert(eq(cuda::std::tanh(val), val));
  assert(eq(cuda::std::tanh(-val), -val));
  if constexpr (!cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::tanh(cuda::std::numeric_limits<T>::infinity()), T(1.0)));
    assert(eq(cuda::std::tanh(-cuda::std::numeric_limits<T>::infinity()), T(-1.0)));
    assert(cuda::std::isnan(cuda::std::tanh(-cuda::std::numeric_limits<T>::signaling_NaN())));
    assert(cuda::std::isnan(cuda::std::tanh(-cuda::std::numeric_limits<T>::quiet_NaN())));

    // We have precision issues with tanh because ... its tanh
    if constexpr (cuda::std::is_same_v<T, double>)
    {
      const T expected = T(0.7615941559557648510292438004398718);
      assert(is_about_tanh(cuda::std::tanh(T(1.0)), expected));
      assert(is_about_tanh(cuda::std::tanh(T(-1.0)), -expected));
    }
#if _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
    else if constexpr (cuda::std::is_same_v<T, __float128>)
    {
      constexpr T expected = 0.76159415595576488811945828260479359041q;
      assert(is_about(cuda::std::tanh(T(1.0)), expected));
      assert(is_about(cuda::std::tanh(T(-1.0)), -expected));
    }
#endif // _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
    else
    {
      const T expected = T(0.76159417629241943359375);
      assert(is_about_tanh(cuda::std::tanh(T(1.0)), expected));
      assert(is_about_tanh(cuda::std::tanh(T(-1.0)), -expected));
    }
  }

  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::tanhf(cuda::std::numeric_limits<T>::infinity()), T(1.0)));
    assert(eq(cuda::std::tanhf(-cuda::std::numeric_limits<T>::infinity()), T(-1.0)));
    assert(cuda::std::isnan(cuda::std::tanhf(-cuda::std::numeric_limits<T>::signaling_NaN())));
    assert(cuda::std::isnan(cuda::std::tanhf(-cuda::std::numeric_limits<T>::quiet_NaN())));

    const T expected = T(0.76159417629241943359375);
    assert(is_about_tanh(cuda::std::tanhf(T(1.0)), expected));
    assert(is_about_tanh(cuda::std::tanhf(T(-1.0)), -expected));
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(eq(cuda::std::tanhl(cuda::std::numeric_limits<T>::infinity()), T(1.0)));
    assert(eq(cuda::std::tanhl(-cuda::std::numeric_limits<T>::infinity()), T(-1.0)));
    assert(cuda::std::isnan(cuda::std::tanhl(-cuda::std::numeric_limits<T>::signaling_NaN())));
    assert(cuda::std::isnan(cuda::std::tanhl(-cuda::std::numeric_limits<T>::quiet_NaN())));

    const T expected = T(0.7615941559557648510292438004398718);
    assert(is_about(cuda::std::tanhl(T(1.0)), expected));
    assert(is_about(cuda::std::tanhl(T(-1.0)), expected));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
#if _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
  else if constexpr (cuda::std::is_same_v<T, __float128>)
  {
    // the cubic term is lost in double
    constexpr T x = T(1.0) / T(1ull << 30);
    assert(is_about(cuda::std::tanh(x), x - x * x * x / T(3.0)));

    // subnormals and the sign of zero are preserved
    constexpr T denorm = cuda::std::numeric_limits<T>::denorm_min();
    assert(eq(cuda::std::tanh(denorm), denorm));
    assert(eq(cuda::std::tanh(-denorm), -denorm));
    assert(!cuda::std::signbit(cuda::std::tanh(val)));
    assert(cuda::std::signbit(cuda::std::tanh(-val)));

    // tanh(30) rounds to one in double, but not in binary128
    assert(cuda::std::tanh(T(30.0)) < T(1.0));
    assert(cuda::std::tanh(T(-30.0)) > T(-1.0));
    assert(eq(cuda::std::tanh(T(100.0)), T(1.0)));
    assert(eq(cuda::std::tanh(T(-100.0)), T(-1.0)));
  }
#endif // _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
}

template <typename T>
TEST_HOST_DEVICE_FUNC void test(const T val)
{
  test_cosh<T>(val);
  test_sinh<T>(val);
  test_tanh<T>(val);
}

TEST_HOST_DEVICE_FUNC void test(const float val)
{
  test<float>(val);
  test<double>(val);
#if _CCCL_HAS_LONG_DOUBLE()
  test<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
  test<__half>(val);
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  test<__nv_bfloat16>(val);
#endif // _LIBCUDACXX_HAS_NVBF16()
#if _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
  test<__float128>(val);
#endif // _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()

  test<unsigned short>(static_cast<unsigned short>(val));
  test<int>(static_cast<int>(val));
  test<unsigned int>(static_cast<unsigned int>(val));
  test<long>(static_cast<long>(val));
  test<unsigned long>(static_cast<unsigned long>(val));
  test<long long>(static_cast<long long>(val));
  test<unsigned long long>(static_cast<unsigned long long>(val));
}

__global__ void test_global_kernel(float* val)
{
  test(*val);
}

int main(int, char**)
{
  volatile float val = 0.0f;
  test(val);
  return 0;
}
