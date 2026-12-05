// SPDX-FileCopyrightText: Copyright (c) 2008-2021, NVIDIA Corporation
// SPDX-FileCopyrightText: Copyright (c) 2013, Filipe RNC Maia
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <thrust/detail/config.h>

#include <thrust/complex.h>

#include <cuda/std/__cmath/abs.h>
#include <cuda/std/__cmath/hypot.h>
#include <cuda/std/__cmath/inverse_trigonometric_functions.h>
#include <cuda/std/__cmath/isfinite.h>
#include <cuda/std/__cmath/isinf.h>
#include <cuda/std/__cmath/roots.h>
#include <cuda/std/__cmath/trigonometric_functions.h>
#include <cuda/std/__type_traits/common_type.h>
#include <cuda/std/__type_traits/is_floating_point.h>
#include <cuda/std/complex>
#include <cuda/std/limits>

THRUST_NAMESPACE_BEGIN

/* --- Binary Arithmetic Operators --- */

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator+(const complex<T0>& x, const complex<T1>& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(x.real() + y.real(), x.imag() + y.imag());
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator+(const complex<T0>& x, const T1& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(x.real() + y, x.imag());
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator+(const T0& x, const complex<T1>& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(x + y.real(), y.imag());
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator-(const complex<T0>& x, const complex<T1>& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(x.real() - y.real(), x.imag() - y.imag());
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator-(const complex<T0>& x, const T1& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(x.real() - y, x.imag());
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator-(const T0& x, const complex<T1>& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(x - y.real(), -y.imag());
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator*(const complex<T0>& x, const complex<T1>& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(x.real() * y.real() - x.imag() * y.imag(), x.real() * y.imag() + x.imag() * y.real());
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator*(const complex<T0>& x, const T1& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(x.real() * y, x.imag() * y);
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator*(const T0& x, const complex<T1>& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(x * y.real(), x * y.imag());
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator/(const complex<T0>& x, const complex<T1>& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  T a     = x.real();
  T b     = x.imag();
  T c     = y.real();
  T d     = y.imag();
  T abs_c = ::cuda::std::abs(c);
  T abs_d = ::cuda::std::abs(d);

  if constexpr (::cuda::std::is_floating_point_v<T>)
  {
    using limits          = ::cuda::std::numeric_limits<T>;
    constexpr T threshold = limits::max() * T(0.125);
    if ((abs_c > threshold || abs_d > threshold) && ::cuda::std::isfinite(c) && ::cuda::std::isfinite(d))
    {
      // Scale both operands by the same power of two before adding the
      // magnitudes. This keeps the sum finite and its reciprocal normal.
      a *= T(0.125);
      b *= T(0.125);
      c *= T(0.125);
      d *= T(0.125);
      abs_c *= T(0.125);
      abs_d *= T(0.125);
    }
    else if (!(abs_c + abs_d >= limits::min()) || !::cuda::std::isfinite(c) || !::cuda::std::isfinite(d))
    {
      if ((::cuda::std::isinf(c) || ::cuda::std::isinf(d)) && ::cuda::std::isfinite(a) && ::cuda::std::isfinite(b)
          && ::cuda::std::isinf(::cuda::std::abs(a) + ::cuda::std::abs(b)))
      {
        // The zero quotient depends only on the signs of the recovered
        // components. Prevent overflow in libcu++'s recovery expressions.
        a *= T(0.5);
        b *= T(0.5);
      }

      const T divisor_size = abs_c + abs_d;
      if (T(0) < divisor_size && divisor_size < limits::min() && ::cuda::std::abs(a) < T(0.125)
          && ::cuda::std::abs(b) < T(0.125))
      {
        // libcu++ scales only the divisor first, so a subnormal numerator
        // can round to zero before it applies the final exponent adjustment.
        // Lift both operands by the same power of two, leaving enough
        // headroom for products with the normalized divisor and their sum.
        constexpr T scale = T(1) / limits::min();
        a *= scale;
        b *= scale;
        c *= scale;
        d *= scale;
      }

      // libcu++ scales tiny divisors by exponent and handles infinities
      // without taking the reciprocal of a zero, subnormal, or infinite sum.
      const auto quot = ::cuda::std::complex<T>(a, b) / ::cuda::std::complex<T>(c, d);
      return complex<T>(quot.real(), quot.imag());
    }
  }

  T oos = T(1.0) / (abs_c + abs_d);

  const T ars = a * oos;
  const T ais = b * oos;
  const T brs = c * oos;
  const T bis = d * oos;

  const T s = (brs * brs) + (bis * bis);

  oos = T(1.0) / s;

  const complex<T> quot(((ars * brs) + (ais * bis)) * oos, ((ais * brs) - (ars * bis)) * oos);
  return quot;
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator/(const complex<T0>& x, const T1& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(x.real() / y, x.imag() / y);
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> operator/(const T0& x, const complex<T1>& y)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(x) / y;
}

/* --- Unary Arithmetic Operators --- */

template <typename T>
_CCCL_HOST_DEVICE_API complex<T> operator+(const complex<T>& y)
{
  return y;
}

template <typename T>
_CCCL_HOST_DEVICE_API complex<T> operator-(const complex<T>& y)
{
  return y * -T(1);
}

/* --- Other Basic Arithmetic Functions --- */

// As std::hypot is only C++11 we have to use the C interface
template <typename T>
_CCCL_HOST_DEVICE_API T abs(const complex<T>& z)
{
  return ::cuda::std::hypot(z.real(), z.imag());
}

template <typename T>
_CCCL_HOST_DEVICE_API T arg(const complex<T>& z)
{
  return ::cuda::std::atan2(z.imag(), z.real());
}

template <typename T>
_CCCL_HOST_DEVICE_API complex<T> conj(const complex<T>& z)
{
  return complex<T>(z.real(), -z.imag());
}

template <typename T>
_CCCL_HOST_DEVICE_API T norm(const complex<T>& z)
{
  return z.real() * z.real() + z.imag() * z.imag();
}

// XXX Why specialize these, we could just rely on ADL.
template <>
_CCCL_HOST_DEVICE_API inline float norm(const complex<float>& z)
{
  if (::cuda::std::abs(z.real()) < ::cuda::std::sqrt(FLT_MIN)
      && ::cuda::std::abs(z.imag()) < ::cuda::std::sqrt(FLT_MIN))
  {
    const float a = z.real() * 4.0f;
    const float b = z.imag() * 4.0f;
    return ((a * a) + (b * b)) / 16.0f;
  }

  return (z.real() * z.real()) + (z.imag() * z.imag());
}

template <>
_CCCL_HOST_DEVICE_API inline double norm(const complex<double>& z)
{
  if (::cuda::std::abs(z.real()) < ::cuda::std::sqrt(DBL_MIN)
      && ::cuda::std::abs(z.imag()) < ::cuda::std::sqrt(DBL_MIN))
  {
    const double a = z.real() * 4.0;
    const double b = z.imag() * 4.0;
    return ((a * a) + (b * b)) / 16.0;
  }

  return (z.real() * z.real()) + (z.imag() * z.imag());
}

template <typename T0, typename T1>
_CCCL_HOST_DEVICE_API complex<::cuda::std::common_type_t<T0, T1>> polar(const T0& m, const T1& theta)
{
  using T = ::cuda::std::common_type_t<T0, T1>;
  return complex<T>(m * ::cuda::std::cos(theta), m * ::cuda::std::sin(theta));
}

THRUST_NAMESPACE_END
