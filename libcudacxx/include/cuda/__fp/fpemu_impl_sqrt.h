//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FP_FPEMU_IMPL_SQRT_H
#define _CUDA___FP_FPEMU_IMPL_SQRT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

//! @file fpemu_dsqrt_impl.hpp
//! @brief Implementation of double-precision square root operations for FPEMU floating point emulation library
//!
//! This header provides the implementation of double-precision square root operations for the FPEMU library.
//! It includes:
//!
//! - Square root functions for fpemu
//! - Square root operators for fpemu
//! - Square root functions to other types
//!
//! The square root functions are designed to work across both host and device code
//! through appropriate decorators and provide bit-exact results matching hardware
//! floating point units.

#include <cuda/__cmath/mul_hi.h>
#include <cuda/__fp/fpemu_impl.h>
#include <cuda/__fp/fpemu_impl_unpack.h>
#include <cuda/std/__bit/countl.h>
// The ::sqrt and ::sqrtf host seeds from the platform's <math.h>, which no hand-written
// declaration can portably match, plus the cuda::std::sqrt the end of this file extends.
#include <cuda/std/__cmath/roots.h>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
// ========================================================================
// Native fp64 square root.
//
// Split sign/exp/mantissa, normalize subnormals, and form a fixed-point
// root estimate. On the device, a cubic MUFU step (rsqrt.approx.ftz.f32)
// produces a Q60 estimate; high and directed modes finish with an exact
// mod-2^64 remainder check (and 9-bit clamped guard bits for unpacked high),
// while rn mid/low round the estimate directly (within 1 ULP). On the host,
// 1/sqrtf + one Newton step + trim feeds the integer remainder refinement
// and returns correctly-rounded results for every accuracy level.
// ========================================================================

#if _CCCL_CUDA_COMPILATION()

//! @brief Device-side cubic MUFU sqrt estimate in Q60 ([2^60, 2^61]) for normalized
//!        53-bit significand mant_x in [2^52, 2^53) and unbiased exponent parity odd in {0, 1}.
//!        Uses rsqrt.approx.ftz.f32 + one cubic residual step (zero loops, zero I2F/F2I).
//!        Relies on the PTX ISA relative-error bound of 2^-22.9 for rsqrt.approx.f32
//!        (remains valid up to 2^-22.0 relative seed error; breaks at 2^-21.5).
_CCCL_DEVICE_API _CCCL_FORCEINLINE int64_t
__internal_fp64emu_sqrt_est_q60_dev(uint64_t __mant_x, uint32_t __odd) noexcept
{
  const uint64_t __a_q60 = __mant_x << 8;
  const uint32_t __m_hi  = static_cast<uint32_t>(__mant_x >> 24);
  const float __xf       = ::cuda::std::bit_cast<float>(((__m_hi + 16u) >> 5) + (0x3F000000u | (__odd << 23)));
  float __y0f{};
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(__y0f) : "f"(__xf));
  // Keep y0f in [0.5, 1.0] and s0f in [1.0, 2.0] so the exponent-subtraction Q30 decode
  // stays exact for any PTX-ISA-compliant rsqrt.approx.ftz.f32 implementation.
  __y0f                   = (__y0f > 1.0f) ? 1.0f : ((__y0f < 0.5f) ? 0.5f : __y0f);
  const float __y0p1      = ::__fadd_rn(__y0f, 1.0f);
  __y0f                   = ::__fsub_rn(__y0p1, 1.0f);
  float __s0f             = ::__fmul_rn(__xf, __y0f);
  __s0f                   = (__s0f < 1.0f) ? 1.0f : ((__s0f > 2.0f) ? 2.0f : __s0f);
  const uint32_t __y0_q30 = (::cuda::std::bit_cast<uint32_t>(__y0p1) - 0x3F800000u) << 7;
  const uint32_t __s0_q30 = (::cuda::std::bit_cast<uint32_t>(__s0f) - 0x3F000000u) << 7;

  const uint64_t __s2_q60 = static_cast<uint64_t>(__s0_q30) * static_cast<uint64_t>(__s0_q30);
  const int64_t __r_q60   = static_cast<int64_t>((__a_q60 << __odd) - __s2_q60);

  // Second-order FP32 correction term using magic-bias int<->float (zero I2F/F2I).
  const float __magic       = 12582912.0f; // 1.5 * 2^23 (0x4B400000)
  const uint32_t __r_biased = static_cast<uint32_t>(static_cast<int32_t>(__r_q60 >> 20) + 0x4B400000);
  const float __rf          = ::__fsub_rn(::cuda::std::bit_cast<float>(__r_biased), __magic);
  const float __tf          = ::__fmul_rn(__rf, __y0f);
  const float __eps         = ::__fmaf_rn(__s0f, __y0f, -1.0f);
  const float __corr        = ::__fmaf_rn(::__fmul_rn(__tf, 0x1p-42f), __y0f, __eps);
  const float __second      = ::__fmaf_rn(::__fmul_rn(__tf, -0x1p19f), __corr, __magic);

  const uint32_t __lo = ::cuda::mul_hi(static_cast<uint32_t>(__r_q60), __y0_q30 + __y0_q30);
  int64_t __p = static_cast<int64_t>(__lo)
              + static_cast<int64_t>(static_cast<int32_t>(::cuda::std::bit_cast<uint32_t>(__second)) - 0x4B400000);
  __p += static_cast<int64_t>(static_cast<uint64_t>(__s0_q30) * static_cast<uint64_t>(1u << 30));
  __p += static_cast<int64_t>(static_cast<int32_t>(__r_q60 >> 32) * 2) * static_cast<int64_t>(__y0_q30);
  return __p;
} // __internal_fp64emu_sqrt_est_q60_dev

#endif // _CCCL_CUDA_COMPILATION()

//! @brief Approximation of 2^47 / sqrt(a / 2^odd_exp), a in [2^31, 2^32),
//!        in [2^31, 2^32). Seeded by the fp32 rsqrt builtin, refined by one
//!        Newton step, then trimmed to a strict underestimate so that the
//!        derived root stays a lower bound (keeps the remainder unsigned).
_CCCL_TRIVIAL_HOST_DEVICE_API uint32_t __internal_fp64emu_sqrt_recip_sqrt32(uint32_t __odd_exp, uint32_t __a) noexcept
{
  // Seed: r ~ 2^47 * rsqrt(a / 2^odd_exp). Halving the radicand for the
  // odd-exponent case folds the sqrt(2) factor into the same 2^47 scale.
  float __af = __odd_exp ? (float) __a * 0.5f : (float) __a;
  float __rf{};
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, ({ asm("rsqrt.approx.ftz.f32 %0, %1;"
                                         : "=f"(__rf)
                                         : "f"(__af)); }), ({
                      __rf = 1.0f / ::sqrtf(__af);
                    }))
  uint64_t __r = (uint64_t) (__rf * 140737488355328.0f); // * 2^47

  if (__r < 0x80000000ULL)
  {
    __r = 0x80000000ULL;
  }
  if (__r > 0xFFFFFFFFULL)
  {
    __r = 0xFFFFFFFFULL;
  }

  // One Newton step (reciprocal-sqrt): r <- r*(3K - a*r^2)/(2K), K = 2^(94+odd).
  uint64_t __r2      = __r * __r; // < 2^64
  uint64_t __a_r2_hi = ::cuda::mul_hi((uint64_t) __a, __r2); // a*r^2 >> 64
  uint64_t __a_r2_lo = (uint64_t) __a * __r2; // low 64 bits (wraps)
  uint64_t __k3_hi   = 3ULL << (30 + __odd_exp); // (3 * 2^(94+odd)) >> 64
  uint64_t __t_lo    = 0ULL - __a_r2_lo;
  uint64_t __borrow  = (__a_r2_lo != 0) ? 1u : 0u;
  uint64_t __t_hi    = __k3_hi - __a_r2_hi - __borrow; // t = 3K - a*r^2 (128-bit)
  // r' = (r * t) >> (95 + odd); pre-shift t by 33 so the product fits 128 bits.
  uint64_t __t_s   = (__t_hi << 31) | (__t_lo >> 33);
  uint64_t __pr_hi = ::cuda::mul_hi(__r, __t_s);
  uint64_t __pr_lo = __r * __t_s;
  __r              = (__pr_hi << (2 - __odd_exp)) | (__pr_lo >> (62 + __odd_exp));
  if (__r < 0x80000000ULL)
  {
    __r = 0x80000000ULL;
  }
  if (__r > 0xFFFFFFFFULL)
  {
    __r = 0xFFFFFFFFULL;
  }

  // Trim to a strict underestimate of 2^47*2^(odd/2)/sqrt(a): a*r^2 <= 2^(94+odd).
  while (__r > 0x80000000ULL)
  {
    uint64_t __rr2 = __r * __r;
    uint64_t __hi  = ::cuda::mul_hi((uint64_t) __a, __rr2);
    uint64_t __lo  = (uint64_t) __a * __rr2;
    uint64_t __thr = 1ULL << (30 + __odd_exp);
    if ((__hi > __thr) || (__hi == __thr && __lo != 0))
    {
      --__r;
    }
    else
    {
      break;
    }
  }

  return (uint32_t) __r;
} // __internal_fp64emu_sqrt_recip_sqrt32

// Forward declaration: the unpacked sqrt core is defined below, but the packed
// wrapper references it for the packed-via-unpacked (testing) path.
template <fpemu_accuracy _Acc>
_CCCL_TRIVIAL_HOST_DEVICE_API __fpbits64_unpacked __internal_fp64emu_dsqrt_unpacked(__fpbits64_unpacked __x) noexcept;

//! @brief Square root of a double-precision floating point number
//!
//! This function computes the square root of a double-precision floating point number.
//! It works by splitting the number into sign, exponent, and mantissa, normalizing the mantissa,
//! and then computing the square root of the mantissa.
//!
//! @param __x The double-precision floating point number to compute the square root of
//! @return The square root of the double-precision floating point number
template <__fpemu_rounding _Rm = __fpemu_rounding::def, fpemu_accuracy _Acc = fpemu_accuracy::def>
_CCCL_TRIVIAL_HOST_DEVICE_API __fpbits64 __internal_fp64emu_dsqrt(__fpbits64 __x) noexcept
{
#if (_CCCL_FPEMU_PACKED_VIA_UNPACKED == 1)
  // Packed-via-unpacked (testing): pack(dsqrt_unpacked(unpack(x))). The
  // dsqrt_unpacked core handles special operands and method selection; the
  // universal unpack/pack are the shared prologue/epilogue. Rounding is
  // applied only at pack, preserving the packed builtins' per-mode behavior.
  {
    __fpbits64_unpacked __a = ::cuda::__internal_fp64emu_unpack(__x);
    __fpbits64_unpacked __r = ::cuda::__internal_fp64emu_dsqrt_unpacked<_Acc>(__a);
    return ::cuda::__internal_fp64emu_pack<_Rm>(__r);
  }
#else

  const uint64_t __ui64_x = (uint64_t) __x;

  bool __sign_x     = (__ui64_x >> 63) != 0;
  int32_t __exp_x   = (int32_t) ((__ui64_x >> 52) & 0x7FF);
  uint64_t __mant_x = __ui64_x & _CCCL_FPEMU_MANT_64;

  // -------- special operands (NaN / Inf / negative / zero) & subnormals --------
  if (__sign_x || (static_cast<uint32_t>(__exp_x - 1) >= 0x7FEu))
  {
    if (__exp_x == 0x7FF)
    {
      if (__mant_x)
      {
        return (__fpbits64) (__ui64_x | _CCCL_FPEMU_QNAN_BIT_64); // NaN -> quiet NaN
      }
      if (!__sign_x)
      {
        return (__fpbits64) __ui64_x; // +inf -> +inf
      }
      return (__fpbits64) _CCCL_FPEMU_DEFNAN_64; // sqrt(-inf) -> NaN
    }
    if (__sign_x)
    {
      if (!(__exp_x | (int32_t) (__mant_x != 0)))
      {
        return (__fpbits64) __ui64_x; // -0 -> -0
      }
      return (__fpbits64) _CCCL_FPEMU_DEFNAN_64; // sqrt(negative) -> NaN
    }
    if (!__mant_x)
    {
      return (__fpbits64) __ui64_x; // +0 -> +0
    }
    int __mant_shft = ::cuda::std::countl_zero(__mant_x) - 11;
    __exp_x         = 1 - __mant_shft;
    __mant_x        = __mant_x << __mant_shft;
  }

  // -------- fixed-point reciprocal-sqrt root --------
  const int32_t __unbiased = __exp_x - 0x3FF;
  const uint32_t __odd     = static_cast<uint32_t>(__unbiased) & 1u;
  int32_t __exp_z          = ((__unbiased - static_cast<int32_t>(__odd)) / 2) + 0x3FE;
  __mant_x |= _CCCL_FPEMU_HIDDEN_64;

  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    ({
      const int64_t __p_q60 = ::cuda::__internal_fp64emu_sqrt_est_q60_dev(__mant_x, __odd);
      if constexpr (_Acc != fpemu_accuracy::high && _Rm == __fpemu_rounding::rn)
      {
        // Cubic estimate is accurate to < 0.05 ULP; skip residual multiply for mid/low.
        const uint64_t __q = static_cast<uint64_t>(__p_q60 + 0x80LL) >> 8;
        return (__fpbits64) (((uint64_t) (uint32_t) __exp_z << 52) + __q);
      }
      else if constexpr (_Rm == __fpemu_rounding::rn)
      {
        // Midpoint residual mod 2^64: since |p_q60/256 - sqrt(X)| < 0.5 and a square root never
        // hits a midpoint, sign(4*X - (2*q + 1)^2) picks q vs q+1 directly with zero branches.
        const uint64_t __q      = static_cast<uint64_t>(__p_q60) >> 8;
        const uint64_t __mid54  = (__q << 1) | 1ULL;
        const int64_t __rem_mid = static_cast<int64_t>((__mant_x << (54u + __odd)) - (__mid54 * __mid54));
        const uint64_t __q_rnd  = __q + ((__rem_mid > 0) ? 1ULL : 0ULL);
        return (__fpbits64) (((uint64_t) (uint32_t) __exp_z << 52) + __q_rnd);
      }
      else
      {
        // Directed rounding (_rz / _ru / _rd): exact floor + remainder mod 2^64.
        uint64_t __q  = static_cast<uint64_t>(__p_q60) >> 8;
        int64_t __rem = static_cast<int64_t>((__mant_x << (52u + __odd)) - (__q * __q));
        if (__rem < 0)
        {
          --__q;
          __rem += static_cast<int64_t>((__q << 1) + 1ULL);
        }
        else if (static_cast<uint64_t>(__rem) >= ((__q << 1) + 1ULL))
        {
          __rem -= static_cast<int64_t>((__q << 1) + 1ULL);
          ++__q;
        }
        if constexpr (_Rm == __fpemu_rounding::ru)
        {
          __q += (__rem != 0) ? 1ULL : 0ULL;
        }
        return (__fpbits64) (((uint64_t) (uint32_t) __exp_z << 52) + __q);
      }
    }),
    ({
      __exp_x &= 1;
      uint32_t __mant32_x = (uint32_t) (__mant_x >> 21);
      uint32_t __rcp32    = ::cuda::__internal_fp64emu_sqrt_recip_sqrt32((uint32_t) __exp_x, __mant32_x);
      uint32_t __mant32_z = (uint32_t) (((uint64_t) __mant32_x * __rcp32) >> 32);

      if (__exp_x)
      {
        __mant_x <<= 8;
        __mant32_z >>= 1;
      }
      else
      {
        __mant_x <<= 9;
      }

      uint64_t __rem64 = __mant_x - (uint64_t) __mant32_z * __mant32_z;
      uint32_t __q32   = (uint32_t) (((uint32_t) (__rem64 >> 2) * (uint64_t) __rcp32) >> 32);
      // form mantissa: (1 << 52) + (mant32_z << 21) + (q32 << 3)
      uint64_t __mant64_z = ((uint64_t) __mant32_z << 32 | (1u << 5)) + ((uint64_t) __q32 << 3);

      // Refine if the root is close to a rounding boundary (exact remainder).
      if ((__mant64_z & 0x1FF) < 0x22)
      {
        __mant64_z &= ~(uint64_t) 0x3F;
        uint64_t __mant64_z_shftd = __mant64_z >> 6;
        __rem64                   = (__mant_x << 52) - __mant64_z_shftd * __mant64_z_shftd;

        if (__rem64 & _CCCL_FPEMU_SIGN_64)
        {
          --__mant64_z;
        }
        else if (__rem64)
        {
          __mant64_z |= 1;
        }
      }

      return ::cuda::__internal_fp64emu_round_pack<_Rm>(false, __exp_z, __mant64_z);
    }))
#endif // _CCCL_FPEMU_PACKED_VIA_UNPACKED
} // __internal_fp64emu_dsqrt

//! @brief Square root of a double-precision floating point number
//!
//! This function computes the square root of a double-precision floating point number.
//! It works by splitting the number into sign, exponent, and mantissa, normalizing the mantissa,
//! and then computing the square root of the mantissa.
//!
//! @param __x The double-precision floating point number to compute the square root of
//! @return The square root of the double-precision floating point number
template <fpemu_accuracy _Acc = fpemu_accuracy::def>
_CCCL_TRIVIAL_HOST_DEVICE_API __fpbits64_unpacked __internal_fp64emu_dsqrt_unpacked(__fpbits64_unpacked __x) noexcept
{
  constexpr int32_t __nan_band = 0x0007f28d;
  constexpr int32_t __inf_band = 0x00002000;

  const int32_t __exp_x = (int32_t) __x.exponent;
  const bool __sign_x   = (__x.sign != 0);
  const bool __zero_x   = (__x.mantissa == 0);

  // Special operands (canonical packed result, then unpack -- rare path;
  // range checks handle drifted Inf/NaN sentinels).
  if (__sign_x || (__exp_x >= __inf_band) || __zero_x)
  {
    if (__exp_x >= __nan_band)
    {
      return ::cuda::__internal_fp64emu_unpack((__fpbits64) _CCCL_FPEMU_DEFNAN_64);
    }
    if (__exp_x >= __inf_band)
    {
      if (!__sign_x)
      {
        return ::cuda::__internal_fp64emu_unpack((__fpbits64) _CCCL_FPEMU_INF_64); // +inf -> +inf
      }
      return ::cuda::__internal_fp64emu_unpack((__fpbits64) _CCCL_FPEMU_DEFNAN_64); // sqrt(-inf) -> NaN
    }
    if (__sign_x)
    {
      if (__zero_x)
      {
        return ::cuda::__internal_fp64emu_unpack((__fpbits64) _CCCL_FPEMU_SIGN_64); // -0 -> -0
      }
      return ::cuda::__internal_fp64emu_unpack((__fpbits64) _CCCL_FPEMU_DEFNAN_64); // sqrt(negative) -> NaN
    }
    return ::cuda::__internal_fp64emu_unpack((__fpbits64) 0); // +0 -> +0
  }

  // ---- finite positive : fixed-point reciprocal-sqrt root -------------
  const int32_t __unbiased = __exp_x - 0x3FF;
  const uint32_t __odd     = static_cast<uint32_t>(__unbiased) & 1u;
  int32_t __exp_z          = ((__unbiased - static_cast<int32_t>(__odd)) / 2) + 0x3FE;
  uint64_t __mant_x        = __x.mantissa >> _CCCL_FPEMU_EXTRA_BITS; // 53-bit significand, implicit bit at 52

  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    ({
      const int64_t __p_q60 = ::cuda::__internal_fp64emu_sqrt_est_q60_dev(__mant_x, __odd);
      __fpbits64_unpacked __r{};
      __r.sign     = 0u;
      __r.exponent = static_cast<uint32_t>(__exp_z + 1);
      if constexpr (_Acc != fpemu_accuracy::high)
      {
        int64_t __clamped = (__p_q60 < (int64_t{1} << 60)) ? (int64_t{1} << 60) : __p_q60;
        if (__clamped >= (int64_t{1} << 61))
        {
          __clamped = (int64_t{1} << 61) - 1;
        }
        // Sticky bit prevents pack from treating the truncated estimate as a halfway tie.
        __r.mantissa = (static_cast<uint64_t>(__clamped) << 1) | 1ULL;
      }
      else
      {
        uint64_t __q  = static_cast<uint64_t>(__p_q60) >> 8;
        int64_t __rem = static_cast<int64_t>((__mant_x << (52u + __odd)) - (__q * __q));
        if (__rem < 0)
        {
          --__q;
          __rem += static_cast<int64_t>((__q << 1) + 1ULL);
        }
        else if (static_cast<uint64_t>(__rem) >= ((__q << 1) + 1ULL))
        {
          __rem -= static_cast<int64_t>((__q << 1) + 1ULL);
          ++__q;
        }
        // Guard bits: the fraction of the Q8 estimate relative to the exact floor, kept on the exact
        // side of one half and nonzero for an inexact root.
        // |p_q60 - (q << 8)| < 2^10: 32-bit arithmetic is exact. An exact root keeps no residue.
        int32_t __g = static_cast<int32_t>((static_cast<uint32_t>(__p_q60) - (static_cast<uint32_t>(__q) << 8)) << 1);
        const int32_t __g_lo = (static_cast<uint64_t>(__rem) > __q) ? 0x101 : 0x001;
        __g                  = (__g < __g_lo) ? __g_lo : __g;
        __g                  = (__g > (__g_lo | 0xFE)) ? (__g_lo | 0xFE) : __g;
        __r.mantissa         = (__q << 9) | ((__rem != 0) ? static_cast<uint32_t>(__g) : 0u);
      }
      return __r;
    }),
    ({
      int32_t __odd_host  = __exp_x & 1; // host helper expects biased parity
      uint32_t __mant32_x = (uint32_t) (__mant_x >> 21);
      uint32_t __rcp32    = ::cuda::__internal_fp64emu_sqrt_recip_sqrt32((uint32_t) __odd_host, __mant32_x);
      uint32_t __mant32_z = (uint32_t) (((uint64_t) __mant32_x * __rcp32) >> 32);

      if (__odd_host)
      {
        __mant_x <<= 8;
        __mant32_z >>= 1;
      }
      else
      {
        __mant_x <<= 9;
      }

      uint64_t __rem64    = __mant_x - (uint64_t) __mant32_z * __mant32_z;
      uint32_t __q32      = (uint32_t) (((uint32_t) (__rem64 >> 2) * (uint64_t) __rcp32) >> 32);
      uint64_t __mant64_z = ((uint64_t) __mant32_z << 32 | (1u << 5)) + ((uint64_t) __q32 << 3);

      // Refine if the root is close to a rounding boundary (exact remainder).
      if ((__mant64_z & 0x1FF) < 0x22)
      {
        __mant64_z &= ~(uint64_t) 0x3F;
        uint64_t __mant64_z_shftd = __mant64_z >> 6;
        __rem64                   = (__mant_x << 52) - __mant64_z_shftd * __mant64_z_shftd;
        if (__rem64 & _CCCL_FPEMU_SIGN_64)
        {
          --__mant64_z;
        }
        else if (__rem64)
        {
          __mant64_z |= 1;
        }
      }

      // Same conversion as the unpacked divide: leading bit 62 -> 61 (sticky
      // preserved), exponent biased-1 -> IEEE-biased; full pack rounds.
      __fpbits64_unpacked __r{};
      __r.sign     = 0u; // sqrt result is non-negative
      __r.exponent = (uint32_t) (__exp_z + 1);
      __r.mantissa = (__mant64_z >> 1) | (__mant64_z & 1);
      return __r;
    }))
} // __internal_fp64emu_dsqrt_unpacked

// ============================================================================
// Builtin declarations/implementations for sqrt operations
// ============================================================================
#ifdef _CCCL_FPEMU_INLINE
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_rn(__fpbits64 __x) noexcept
{
  return ::cuda::__internal_fp64emu_dsqrt<__fpemu_rounding::rn, fpemu_accuracy::high>(__x);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_rz(__fpbits64 __x) noexcept
{
  return ::cuda::__internal_fp64emu_dsqrt<__fpemu_rounding::rz, fpemu_accuracy::high>(__x);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_ru(__fpbits64 __x) noexcept
{
  return ::cuda::__internal_fp64emu_dsqrt<__fpemu_rounding::ru, fpemu_accuracy::high>(__x);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_rd(__fpbits64 __x) noexcept
{
  return ::cuda::__internal_fp64emu_dsqrt<__fpemu_rounding::rd, fpemu_accuracy::high>(__x);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_dsqrt_rn(__fpbits64 __x) noexcept
{
  return ::cuda::__internal_fp64emu_dsqrt<__fpemu_rounding::rn, fpemu_accuracy::high>(__x);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dsqrt_rn(__fpbits64 __x) noexcept
{
  return ::cuda::__internal_fp64emu_dsqrt<__fpemu_rounding::rn, fpemu_accuracy::mid>(__x);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dsqrt_rn(__fpbits64 __x) noexcept
{
  return ::cuda::__internal_fp64emu_dsqrt<__fpemu_rounding::rn, fpemu_accuracy::low>(__x);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_dsqrt(__fpbits64_unpacked __x) noexcept
{
  return ::cuda::__internal_fp64emu_dsqrt_unpacked<fpemu_accuracy::high>(__x);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_high_dsqrt(__fpbits64_unpacked __x) noexcept
{
  return ::cuda::__internal_fp64emu_dsqrt_unpacked<fpemu_accuracy::high>(__x);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_mid_dsqrt(__fpbits64_unpacked __x) noexcept
{
  return ::cuda::__internal_fp64emu_dsqrt_unpacked<fpemu_accuracy::mid>(__x);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_low_dsqrt(__fpbits64_unpacked __x) noexcept
{
  return ::cuda::__internal_fp64emu_dsqrt_unpacked<fpemu_accuracy::low>(__x);
}
#else
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_rn(__fpbits64 x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_rz(__fpbits64 x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_ru(__fpbits64 x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_rd(__fpbits64 x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_dsqrt_rn(__fpbits64 x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dsqrt_rn(__fpbits64 x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dsqrt_rn(__fpbits64 x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_dsqrt(__fpbits64_unpacked x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_high_dsqrt(__fpbits64_unpacked x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_mid_dsqrt(__fpbits64_unpacked x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_low_dsqrt(__fpbits64_unpacked x) noexcept;
#endif // _CCCL_FPEMU_INLINE
_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>
#endif // _CUDA___FP_FPEMU_IMPL_SQRT_H (builtins)

#if defined(_CCCL_FPEMU_API_CLASSES_DEFINED) && !defined(_CCCL_FPEMU_DSQRT_API_MERGED)
#define _CCCL_FPEMU_DSQRT_API_MERGED
#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
// ============================================================================
// API (merged from fp64emu_dsqrt_api.hpp)
// ============================================================================

template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc> sqrt(const fpemu<double, _Acc>& __x) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
      ::cuda::__fp64emu_high_dsqrt_rn(::cuda::std::bit_cast<__fpbits64>(__x)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
      ::cuda::__fp64emu_low_dsqrt_rn(::cuda::std::bit_cast<__fpbits64>(__x)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
      ::cuda::__fp64emu_mid_dsqrt_rn(::cuda::std::bit_cast<__fpbits64>(__x)));
  }
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc> __dsqrt_rn(const fpemu<double, _Acc>& __x) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
      ::cuda::__fp64emu_high_dsqrt_rn(::cuda::std::bit_cast<__fpbits64>(__x)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
      ::cuda::__fp64emu_low_dsqrt_rn(::cuda::std::bit_cast<__fpbits64>(__x)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
      ::cuda::__fp64emu_mid_dsqrt_rn(::cuda::std::bit_cast<__fpbits64>(__x)));
  }
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc> __dsqrt_rz(const fpemu<double, _Acc>& __x) noexcept
{
  return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_dsqrt_rz(::cuda::std::bit_cast<__fpbits64>(__x)));
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc> __dsqrt_ru(const fpemu<double, _Acc>& __x) noexcept
{
  return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_dsqrt_ru(::cuda::std::bit_cast<__fpbits64>(__x)));
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc> __dsqrt_rd(const fpemu<double, _Acc>& __x) noexcept
{
  return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_dsqrt_rd(::cuda::std::bit_cast<__fpbits64>(__x)));
}

template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu_unpacked<double, _Acc> sqrt(const fpemu_unpacked<double, _Acc>& __x) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(
      ::cuda::__fp64emu_unpacked_high_dsqrt(::cuda::std::bit_cast<__fpbits64_unpacked>(__x)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(
      ::cuda::__fp64emu_unpacked_low_dsqrt(::cuda::std::bit_cast<__fpbits64_unpacked>(__x)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(
      ::cuda::__fp64emu_unpacked_mid_dsqrt(::cuda::std::bit_cast<__fpbits64_unpacked>(__x)));
  }
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu_unpacked<double, _Acc> __dsqrt_rn(const fpemu_unpacked<double, _Acc>& __x) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(
      ::cuda::__fp64emu_unpacked_high_dsqrt(::cuda::std::bit_cast<__fpbits64_unpacked>(__x)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(
      ::cuda::__fp64emu_unpacked_low_dsqrt(::cuda::std::bit_cast<__fpbits64_unpacked>(__x)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(
      ::cuda::__fp64emu_unpacked_mid_dsqrt(::cuda::std::bit_cast<__fpbits64_unpacked>(__x)));
  }
}
_CCCL_END_NAMESPACE_CUDA

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// Overloads of sqrt for the emulated double types so the standard spelling
// cuda::std::sqrt selects the emulated implementation instead of silently
// narrowing fpemu -> double (a qualified call suppresses ADL). These forward to
// cuda::sqrt, which unqualified/ADL calls already resolve to.
template <::cuda::fpemu_accuracy _Acc>
[[nodiscard]] _CCCL_HOST_DEVICE_API ::cuda::fpemu<double, _Acc> sqrt(const ::cuda::fpemu<double, _Acc>& __x) noexcept
{
  return ::cuda::sqrt(__x);
}
template <::cuda::fpemu_accuracy _Acc>
[[nodiscard]] _CCCL_HOST_DEVICE_API ::cuda::fpemu_unpacked<double, _Acc>
sqrt(const ::cuda::fpemu_unpacked<double, _Acc>& __x) noexcept
{
  return ::cuda::sqrt(__x);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>
#endif // _CUDA___FP_FPEMU_IMPL_SQRT_H
