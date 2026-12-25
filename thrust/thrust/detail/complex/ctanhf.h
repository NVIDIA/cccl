// SPDX-FileCopyrightText: Copyright (c) 2008-2013, NVIDIA Corporation
// SPDX-FileCopyrightText: Copyright (c) 2013, Filipe RNC Maia
// SPDX-License-Identifier: Apache-2.0

/*-
 * Copyright (c) 2011 David Schultz
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice unmodified, this list of conditions, and the following
 *    disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
 * IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
 * OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
 * IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
 * NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
 * THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/*
 * Adapted from FreeBSD by Filipe Maia, filipe.c.maia@gmail.com:
 *    freebsd/lib/msun/src/s_ctanhf.c
 */

/*
 * Hyperbolic tangent of a complex argument z.  See ctanh.c for details.
 */

#pragma once

#include <thrust/detail/config.h>

#include <thrust/complex.h>
#include <thrust/detail/complex/math_private.h>

#include <cuda/std/__cmath/abs.h>
#include <cuda/std/__cmath/copysign.h>
#include <cuda/std/__cmath/exponential_functions.h>
#include <cuda/std/__cmath/hyperbolic_functions.h>
#include <cuda/std/__cmath/isfinite.h>
#include <cuda/std/__cmath/isinf.h>
#include <cuda/std/__cmath/roots.h>
#include <cuda/std/__cmath/trigonometric_functions.h>
#include <cuda/std/cstdint>

THRUST_NAMESPACE_BEGIN
namespace detail::complex
{
using thrust::complex;

// `y - y` is a deliberate IEEE-754 idiom, not a redundant expression: it yields +0.0 for a
// finite y and propagates a NaN or raises invalid for an infinite y. C99 Annex G specifies
// the complex functions in these terms.
// NOLINTBEGIN(misc-redundant-expression)
_CCCL_HOST_DEVICE_API inline complex<float> ctanhf(const complex<float>& z)
{
  float x;
  float y;
  float t;
  float beta;
  float s;
  float rho;
  float denom;
  uint32_t hx;
  uint32_t ix;

  x = z.real();
  y = z.imag();

  get_float_word(hx, x);
  ix = hx & 0x7fffffff;

  if (ix >= 0x7f800000)
  {
    if (ix & 0x7fffff)
    {
      return (complex<float>(x, (y == 0.0f ? y : x * y)));
    }
    set_float_word(x, hx - 0x40000000);
    return (complex<float>(
      x, ::cuda::std::copysignf(0, ::cuda::std::isinf(y) ? y : ::cuda::std::sinf(y) * ::cuda::std::cosf(y))));
  }

  /*
   * ctanhf(+-0 + i NaN) = +-0 + i NaN (C11 DR471)
   * ctanhf(+-0 +- i Inf) = +-0 + i NaN (C11 DR471)
   * ctanhf(x + i NaN) = NaN + i NaN     for nonzero finite x
   * ctanhf(x +- i Inf) = NaN + i NaN    for nonzero finite x
   */
  if (!::cuda::std::isfinite(y))
  {
    // Test magnitude bits rather than `x == 0.0f` so nonzero subnormals are not treated as zero under -ftz=true.
    if (ix == 0)
    {
      return (complex<float>(x, y - y));
    }
    return (complex<float>(y - y, y - y));
  }

  if (ix >= 0x41300000)
  { /* x >= 11 */
    const float exp_mx = ::cuda::std::expf(-::cuda::std::fabsf(x));
    return (complex<float>(::cuda::std::copysignf(1.0f, x),
                           4.0f * ::cuda::std::sinf(y) * ::cuda::std::cosf(y) * exp_mx * exp_mx));
  }

  t     = ::cuda::std::tanf(y);
  beta  = 1.0f + (t * t);
  s     = ::cuda::std::sinhf(x);
  rho   = ::cuda::std::sqrtf(1.0f + (s * s));
  denom = 1.0f + (beta * s * s);
  return (complex<float>((beta * rho * s) / denom, t / denom));
}

_CCCL_HOST_DEVICE_API inline complex<float> ctanf(complex<float> z)
{
  // Handle non-finite real parts before negating `z.imag()` because -ftz=true lowers
  // both `-y` and sign-bit xor bitcasts to `neg.ftz.f32`, flushing subnormals to +-0.0f.
  const float x = z.real();
  const float y = z.imag();
  if (!::cuda::std::isfinite(x) && ::cuda::std::isfinite(y))
  {
    uint32_t hy;
    get_float_word(hy, y);
    const float nan = x - x;
    if ((hy & 0x7fffffff) == 0)
    {
      return (complex<float>(nan, y));
    }
    return (complex<float>(nan, nan));
  }
  z = ctanhf(complex<float>(-y, x));
  return (complex<float>(z.imag(), -z.real()));
}
// NOLINTEND(misc-redundant-expression)
} // namespace detail::complex

template <>
_CCCL_HOST_DEVICE_API inline complex<float> tan(const complex<float>& z)
{
  return detail::complex::ctanf(z);
}

template <>
_CCCL_HOST_DEVICE_API inline complex<float> tanh(const complex<float>& z)
{
  return detail::complex::ctanhf(z);
}

THRUST_NAMESPACE_END
