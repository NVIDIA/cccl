//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FP_FPEMU_IMPL_DIV_H
#define _CUDA___FP_FPEMU_IMPL_DIV_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

//! @file fpemu_ddiv_impl.hpp
//! @brief Implementation of double-precision division operations for FPEMU floating point emulation library
//!
//! This header provides the implementation of double-precision division operations for the FPEMU library.
//! It includes:
//!
//! - Division functions for fpemu
//! - Division operators for fpemu
//! - Division functions to other types
//!
//! The division functions are designed to work across both host and device code
//! through appropriate decorators and provide bit-exact results matching hardware
//! floating point units.

#include <cuda/__cmath/mul_hi.h>
#include <cuda/__fp/fpemu_impl.h>
#include <cuda/__fp/fpemu_impl_unpack.h>
#include <cuda/std/__bit/countl.h>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
// ========================================================================
// Native fp64 division.
//
// Split sign/exp/mantissa, normalize subnormals, and form a fixed-point
// reciprocal of the divisor significand. On the device, a cubic MUFU step
// (rcp.approx.ftz.f32) produces a Q60 reciprocal; high and directed modes
// finish with an exact mod-2^64 remainder check (and 9-bit clamped guard
// bits for unpacked high), while rn mid/low round the estimate directly
// (within 1 ULP). On the host, a single Newton-Raphson step feeds the
// integer remainder refinement and returns correctly-rounded results for
// every accuracy level.
// ========================================================================

#if _CCCL_CUDA_COMPILATION()

//! @brief Device-side cubic MUFU reciprocal 2^120 / B for B = mant_b << 8 in [2^60, 2^61).
//!        Uses FP32 rcp.approx.ftz.f32 + one cubic step r0 * (1 + e + e^2) via balanced
//!        signed radix-2^32 limbs (zero loops, zero I2F/F2I). Relies on the PTX ISA
//!        1-ULP error bound for rcp.approx.f32 (tolerates up to ~24 float ULPs); the
//!        resulting Q60 quotient estimate is within ~0.18 ULP of the exact quotient.
_CCCL_DEVICE_API _CCCL_FORCEINLINE int64_t __internal_fp64emu_div_rcp_q60_dev(uint64_t __mant_b) noexcept
{
  const int64_t __b     = static_cast<int64_t>(__mant_b << 8);
  const uint32_t __b_hi = static_cast<uint32_t>(__mant_b >> 24);
  const uint32_t __fb   = ((__b_hi + 16u) >> 5) + 0x3F000000u;
  float __r0f{};
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(__r0f) : "f"(::cuda::std::bit_cast<float>(__fb)));
  const float __r0p1     = ::__fadd_rn(__r0f, 1.0f);
  const int32_t __r0_q30 = static_cast<int32_t>((::cuda::std::bit_cast<uint32_t>(__r0p1) - 0x3F800000u) << 7);

  // Balanced signed radix-2^32 split of B: B = b1 * 2^32 + b0, b0 in [-2^31, 2^31).
  const auto __b0 = static_cast<int32_t>(__b);
  const int32_t __b1 =
    static_cast<int32_t>(static_cast<uint64_t>(__b) >> 32) + static_cast<int32_t>(static_cast<uint32_t>(__b) >> 31);
  const int64_t __pm    = static_cast<int64_t>(__b0) * static_cast<int64_t>(__r0_q30);
  const int64_t __ph    = static_cast<int64_t>(__b1) * static_cast<int64_t>(__r0_q30);
  const int64_t __e_q60 = (int64_t{1} << 60) - ((__ph << 2) + (__pm >> 30));

  const auto __e_top    = static_cast<int32_t>(__e_q60 >> 14);
  const int64_t __d_q60 = __e_q60 + static_cast<int64_t>(::cuda::mul_hi(__e_top, __e_top));

  const auto __d0    = static_cast<int32_t>(__d_q60);
  const int32_t __d1 = static_cast<int32_t>(static_cast<uint64_t>(__d_q60) >> 32)
                     + static_cast<int32_t>(static_cast<uint32_t>(__d_q60) >> 31);
  const int64_t __lo = static_cast<int64_t>(__r0_q30) * static_cast<int64_t>(__d0);
  return (__lo >> 30) + (static_cast<int64_t>(__r0_q30) * static_cast<int64_t>((1 << 30) + (__d1 * 4)));
} // __internal_fp64emu_div_rcp_q60_dev

//! @brief Signed 61x61 -> top 59-bit multiply (a * b) >> 64 via balanced signed radix-2^32 limbs.
_CCCL_DEVICE_API _CCCL_FORCEINLINE int64_t __internal_fp64emu_smul61_top64_dev(int64_t __a, int64_t __b) noexcept
{
  const auto __a0 = static_cast<int32_t>(__a);
  const int32_t __a1 =
    static_cast<int32_t>(static_cast<uint64_t>(__a) >> 32) + static_cast<int32_t>(static_cast<uint32_t>(__a) >> 31);
  const auto __b0 = static_cast<int32_t>(__b);
  const int32_t __b1 =
    static_cast<int32_t>(static_cast<uint64_t>(__b) >> 32) + static_cast<int32_t>(static_cast<uint32_t>(__b) >> 31);
  const int64_t __mid = (static_cast<int64_t>(__a1) * static_cast<int64_t>(__b0))
                      + (static_cast<int64_t>(__a0) * static_cast<int64_t>(__b1));
  return static_cast<int64_t>(static_cast<int32_t>(__mid >> 32))
       + (static_cast<int64_t>(__a1) * static_cast<int64_t>(__b1));
} // __internal_fp64emu_smul61_top64_dev

template <__fpemu_rounding _Rm>
_CCCL_DEVICE_API _CCCL_FORCEINLINE __fpbits64 __internal_fp64emu_div_round_pack_cold(
  bool __sign_z, int32_t __exp_z, uint64_t __q, int64_t __rem, uint64_t __mant_b) noexcept
{
  if (__rem < 0)
  {
    --__q;
    __rem += static_cast<int64_t>(__mant_b);
  }
  else if (static_cast<uint64_t>(__rem) >= __mant_b)
  {
    ++__q;
    __rem -= static_cast<int64_t>(__mant_b);
  }
  const uint64_t __two_rem = static_cast<uint64_t>(__rem) << 1;
  const uint64_t __mant64_z =
    (__q << 10) | ((__two_rem >= __mant_b) ? 0x200ULL : 0ULL) | ((__rem != 0 && __two_rem != __mant_b) ? 1ULL : 0ULL);
  return ::cuda::__internal_fp64emu_round_pack<_Rm>(__sign_z, __exp_z, __mant64_z);
} // __internal_fp64emu_div_round_pack_cold

#endif // _CCCL_CUDA_COMPILATION()

//! @brief Approximation of floor(2^63 / b32) for b32 in [2^31, 2^32).
//!        Seeded by the fp32 reciprocal builtin, refined by one Newton step.
_CCCL_TRIVIAL_HOST_DEVICE_API uint32_t __internal_fp64emu_div_recip32(uint32_t __b32) noexcept
{
  // fp32 seed: interpret b32 as bf = b32 / 2^31 in [1, 2); 1/bf in (0.5, 1].
  // r ~ (1/bf) * 2^32 = 2^63 / b32.
  float __bf = (float) __b32 * (1.0f / 2147483648.0f); // 1/2^31
  // Fast fp32 reciprocal seed. The Newton step below refines it and the
  // final trim guarantees a strict underestimate, so the low accuracy of
  // the SFU approximation (rcp.approx) is acceptable here.
  float __rf{};
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE, ({ asm("rcp.approx.ftz.f32 %0, %1;"
                         : "=f"(__rf)
                         : "f"(__bf)); }), ({ __rf = 1.0f / __bf; }))
  uint64_t __r = (uint64_t) (__rf * 4294967296.0f); // rf * 2^32

  if (__r < 0x80000000ULL)
  {
    __r = 0x80000000ULL;
  }
  if (__r > 0xFFFFFFFFULL)
  {
    __r = 0xFFFFFFFFULL;
  }

  // One Newton-Raphson step: r <- r + r*(2^63 - b32*r)/2^63.
  uint64_t __prod = (uint64_t) __b32 * __r; // ~2^63
  int64_t __e     = (int64_t) (_CCCL_FPEMU_SIGN_64 - __prod); // 2^63 - prod
  uint64_t __ae   = (uint64_t) (__e < 0 ? -__e : __e);
  uint64_t __lo   = __r * __ae; // low 64 bits of r*ae
  uint64_t __hi   = ::cuda::mul_hi(__r, __ae);
  uint64_t __corr = (__hi << 1) | (__lo >> 63); // (r*ae) >> 63
  __r             = (__e < 0) ? (__r - __corr) : (__r + __corr);
  if (__r > 0xFFFFFFFFULL)
  {
    __r = 0xFFFFFFFFULL;
  }

  // The division algorithm requires a strict underestimate of 2^63/b32:
  // if the estimate overshoots floor(2^63/b32), sig32Z exceeds the true quotient
  // and the unsigned remainder underflows. The fp32 seed + Newton step is
  // accurate to +/-1 ULP, so trim any positive overshoot.
  while ((uint64_t) __b32 * (uint32_t) __r > _CCCL_FPEMU_SIGN_64)
  {
    --__r; // > 2^63
  }
  return (uint32_t) __r;
} // __internal_fp64emu_div_recip32

//! @brief True if the bit pattern encodes a NaN.
_CCCL_TRIVIAL_HOST_DEVICE_API bool __internal_fp64emu_div_is_nan(uint64_t __ui) noexcept
{
  return ((~__ui & _CCCL_FPEMU_EXP_64) == 0) && (__ui & _CCCL_FPEMU_MANT_64);
} // __internal_fp64emu_div_is_nan

//! Propagate NaN. Precise (8086) propagation is only done for correctly-rounded
//! accuracy; other modes return a cheap NaN (ui64_a | ui64_b is always a NaN when at
//! least one operand is a NaN) to keep the implementation light.
template <fpemu_accuracy _Acc = fpemu_accuracy::high>
_CCCL_TRIVIAL_HOST_DEVICE_API uint64_t
__internal_fp64emu_div_propagate_nan(uint64_t __ui64_a, uint64_t __ui64_b) noexcept
{
  if constexpr (_Acc != fpemu_accuracy::high)
  {
    return __ui64_a | __ui64_b;
  }
  else
  {
    // NB: this block lives in the `else` (not after an early `return`) so that
    // non-high instantiations discard it entirely; otherwise MSVC flags every
    // line below as unreachable code (C4702, promoted to an error under /WX).
    bool __is_sig_nan_a =
      ((__ui64_a & _CCCL_FPEMU_QNAN_64) == _CCCL_FPEMU_EXP_64) && (__ui64_a & _CCCL_FPEMU_SNAN_PAYLOAD_64);
    bool __is_sig_nan_b =
      ((__ui64_b & _CCCL_FPEMU_QNAN_64) == _CCCL_FPEMU_EXP_64) && (__ui64_b & _CCCL_FPEMU_SNAN_PAYLOAD_64);
    uint64_t __nonsig64_a = __ui64_a | _CCCL_FPEMU_QNAN_BIT_64;
    uint64_t __nonsig64_b = __ui64_b | _CCCL_FPEMU_QNAN_BIT_64;

    if (__is_sig_nan_a && !__is_sig_nan_b)
    {
      return ::cuda::__internal_fp64emu_div_is_nan(__ui64_b) ? __nonsig64_b : __nonsig64_a;
    }
    if (__is_sig_nan_b && !__is_sig_nan_a)
    {
      return ::cuda::__internal_fp64emu_div_is_nan(__ui64_a) ? __nonsig64_a : __nonsig64_b;
    }
    // Both signaling or neither signaling: return the larger-magnitude NaN.
    uint64_t __mag64_a = __ui64_a & _CCCL_FPEMU_ABS_64;
    uint64_t __mag64_b = __ui64_b & _CCCL_FPEMU_ABS_64;
    if (__mag64_a < __mag64_b)
    {
      return __nonsig64_b;
    }
    if (__mag64_b < __mag64_a)
    {
      return __nonsig64_a;
    }
    return (__nonsig64_a < __nonsig64_b) ? __nonsig64_a : __nonsig64_b;
  }
} // __internal_fp64emu_div_propagate_nan

// Forward declaration: the unpacked divide core is defined below, but the
// packed wrapper references it for the packed-via-unpacked (testing) path.
template <fpemu_accuracy _Acc>
_CCCL_TRIVIAL_HOST_DEVICE_API __fpbits64_unpacked
__internal_fp64emu_ddiv_unpacked(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;

//! @brief Divide two double-precision floating point numbers
//!
//! This function divides two double-precision floating point numbers.
//! It works by splitting the numbers into sign, exponent, and mantissa, normalizing the mantissa,
//! and then computing the division of the mantissa.
//!
//! @param __x The first double-precision floating point number
//! @param __y The second double-precision floating point number
//! @return The result of the division
template <__fpemu_rounding _Rm = __fpemu_rounding::def, fpemu_accuracy _Acc = fpemu_accuracy::def>
_CCCL_TRIVIAL_HOST_DEVICE_API __fpbits64 __internal_fp64emu_ddiv(__fpbits64 __x, __fpbits64 __y) noexcept
{
#if (_CCCL_FPEMU_PACKED_VIA_UNPACKED == 1)
  // Packed-via-unpacked (testing): pack(ddiv_unpacked(unpack(x), unpack(y))).
  // The ddiv_unpacked core handles special operands and method selection; the
  // universal unpack/pack are the shared prologue/epilogue. Rounding is applied
  // only at pack, so the packed builtins keep their per-mode behavior.
  {
    __fpbits64_unpacked __a = ::cuda::__internal_fp64emu_unpack(__x);
    __fpbits64_unpacked __b = ::cuda::__internal_fp64emu_unpack(__y);
    __fpbits64_unpacked __r = ::cuda::__internal_fp64emu_ddiv_unpacked<_Acc>(__a, __b);
    return ::cuda::__internal_fp64emu_pack<_Rm>(__r);
  }
#else
  const uint64_t __ui64_a = (uint64_t) __x;
  const uint64_t __ui64_b = (uint64_t) __y;

  bool __sign_a     = (__ui64_a >> 63) != 0;
  int32_t __exp_a   = (int32_t) ((__ui64_a >> 52) & 0x7FF);
  uint64_t __mant_a = __ui64_a & _CCCL_FPEMU_MANT_64;

  bool __sign_b     = (__ui64_b >> 63) != 0;
  int32_t __exp_b   = (int32_t) ((__ui64_b >> 52) & 0x7FF);
  uint64_t __mant_b = __ui64_b & _CCCL_FPEMU_MANT_64;

  bool __sign_z = __sign_a ^ __sign_b;

  // -------- special operands (NaN / Inf / zero) & subnormals --------
  if ((static_cast<uint32_t>(__exp_a - 1) >= 0x7FEu) || (static_cast<uint32_t>(__exp_b - 1) >= 0x7FEu))
  {
    // -------- special operands (NaN / Inf / zero) --------
    if (__exp_a == 0x7FF)
    {
      if (__mant_a)
      {
        return (__fpbits64) __internal_fp64emu_div_propagate_nan<_Acc>(__ui64_a, __ui64_b);
      }
      if (__exp_b == 0x7FF)
      {
        if (__mant_b)
        {
          return (__fpbits64) __internal_fp64emu_div_propagate_nan<_Acc>(__ui64_a, __ui64_b);
        }
        return (__fpbits64) _CCCL_FPEMU_DEFNAN_64; // inf / inf -> NaN
      }
      return (__fpbits64) (((uint64_t) __sign_z << 63) | _CCCL_FPEMU_INF_64); // inf / finite
    }
    if (__exp_b == 0x7FF)
    {
      if (__mant_b)
      {
        return (__fpbits64) __internal_fp64emu_div_propagate_nan<_Acc>(__ui64_a, __ui64_b);
      }
      return (__fpbits64) ((uint64_t) __sign_z << 63); // finite / inf -> 0
    }

    // -------- subnormals & division by zero --------
    if (!__exp_b)
    {
      if (!__mant_b)
      {
        if (!__exp_a && !__mant_a)
        {
          return (__fpbits64) _CCCL_FPEMU_DEFNAN_64; // 0 / 0 -> NaN
        }
        return (__fpbits64) (((uint64_t) __sign_z << 63) | _CCCL_FPEMU_INF_64); // x / 0 -> inf
      }
      int __mant_b_shft = ::cuda::std::countl_zero(__mant_b) - 11;
      // normalize subnormal b
      __exp_b  = 1 - __mant_b_shft;
      __mant_b = __mant_b << __mant_b_shft;
    }
    if (!__exp_a)
    {
      if (!__mant_a)
      {
        return (__fpbits64) ((uint64_t) __sign_z << 63); // 0 / x -> 0
      }
      int __mant_a_shft = ::cuda::std::countl_zero(__mant_a) - 11;
      // normalize subnormal a
      __exp_a  = 1 - __mant_a_shft;
      __mant_a = __mant_a << __mant_a_shft;
    }
  }

  // -------- fixed-point reciprocal division --------
  int32_t __exp_z = __exp_a - __exp_b + 0x3FE;

  __mant_a |= _CCCL_FPEMU_HIDDEN_64;
  __mant_b |= _CCCL_FPEMU_HIDDEN_64;

  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    ({
      const uint32_t __k = (__mant_a < __mant_b) ? 1u : 0u;
      __exp_z -= static_cast<int32_t>(__k);
      const int64_t __y_rcp = ::cuda::__internal_fp64emu_div_rcp_q60_dev(__mant_b);
      const int64_t __top   = ::cuda::__internal_fp64emu_smul61_top64_dev(static_cast<int64_t>(__mant_a << 8), __y_rcp);
      const int64_t __q_est = __top << (4u + __k);

      if constexpr (_Acc != fpemu_accuracy::high && _Rm == __fpemu_rounding::rn)
      {
        // Cubic estimate is within ~0.18 ULP, so direct rounding gives <= 1 ULP with zero remainder mul.
        const uint64_t __q = static_cast<uint64_t>(__q_est + 0x80LL) >> 8;
        if (static_cast<uint32_t>(__exp_z) < 0x7FDu)
        {
          return (__fpbits64) (((uint64_t) __sign_z << 63) + ((uint64_t) (uint32_t) __exp_z << 52) + __q);
        }
        return ::cuda::__internal_fp64emu_round_pack<_Rm>(__sign_z, __exp_z, __q << 10);
      }
      else if constexpr (_Rm == __fpemu_rounding::rn)
      {
        // Midpoint residual mod 2^64: since |q_est/256 - Q_exact| < 0.5 and a normal 53-bit
        // quotient never hits an exact midpoint, sign(2*A*2^(52+k) - (2*q+1)*B) picks q vs q+1
        // directly with zero floor-adjustment branches.
        const uint64_t __q = static_cast<uint64_t>(__q_est) >> 8;
        if (static_cast<uint32_t>(__exp_z) < 0x7FDu)
        {
          const uint64_t __mid54  = (__q << 1) | 1ULL;
          const int64_t __rem_mid = static_cast<int64_t>((__mant_a << (53u + __k)) - (__mid54 * __mant_b));
          const uint64_t __q_rnd  = __q + ((__rem_mid > 0) ? 1ULL : 0ULL);
          return (__fpbits64) (((uint64_t) __sign_z << 63) + ((uint64_t) (uint32_t) __exp_z << 52) + __q_rnd);
        }
        const int64_t __rem = static_cast<int64_t>((__mant_a << (52u + __k)) - (__q * __mant_b));
        return ::cuda::__internal_fp64emu_div_round_pack_cold<_Rm>(__sign_z, __exp_z, __q, __rem, __mant_b);
      }
      else
      {
        // Directed rounding (_rz / _ru / _rd): exact floor + remainder mod 2^64.
        uint64_t __q  = static_cast<uint64_t>(__q_est) >> 8;
        int64_t __rem = static_cast<int64_t>((__mant_a << (52u + __k)) - (__q * __mant_b));
        if (static_cast<uint32_t>(__exp_z) < 0x7FDu)
        {
          if (__rem < 0)
          {
            --__q;
            __rem += static_cast<int64_t>(__mant_b);
          }
          else if (static_cast<uint64_t>(__rem) >= __mant_b)
          {
            ++__q;
            __rem -= static_cast<int64_t>(__mant_b);
          }
          const uint64_t __q_rnd =
            __q
            + ((_Rm == __fpemu_rounding::ru)
                 ? ((!__sign_z && (__rem != 0)) ? 1ULL : 0ULL)
                 : ((_Rm == __fpemu_rounding::rd) ? ((__sign_z && (__rem != 0)) ? 1ULL : 0ULL) : 0ULL));
          return (__fpbits64) (((uint64_t) __sign_z << 63) + ((uint64_t) (uint32_t) __exp_z << 52) + __q_rnd);
        }
        return ::cuda::__internal_fp64emu_div_round_pack_cold<_Rm>(__sign_z, __exp_z, __q, __rem, __mant_b);
      }
    }),
    ({
      if (__mant_a < __mant_b)
      {
        --__exp_z;
        __mant_a <<= 11;
      }
      else
      {
        __mant_a <<= 10;
      }

      __mant_b <<= 11;

      uint32_t __recip32   = ::cuda::__internal_fp64emu_div_recip32((uint32_t) (__mant_b >> 32)) - 2;
      uint32_t __mant32_z  = (uint32_t) (((uint64_t) (uint32_t) (__mant_a >> 32) * (uint64_t) __recip32) >> 32);
      uint32_t __mant32_z2 = __mant32_z << 1;
      uint64_t __rem64     = ((__mant_a - (uint64_t) __mant32_z2 * (uint32_t) (__mant_b >> 32)) << 28)
                           - (uint64_t) __mant32_z2 * ((uint32_t) __mant_b >> 4);
      uint32_t __q32       = (uint32_t) (((uint64_t) (uint32_t) (__rem64 >> 32) * (uint64_t) __recip32) >> 32) + 4;
      uint64_t __mant64_z  = ((uint64_t) __mant32_z << 32) + ((uint64_t) __q32 << 4);

      // Refine if the quotient is close to a rounding boundary (exact remainder).
      if ((__mant64_z & 0x1FF) < (4u << 4))
      {
        __q32 &= ~7u;
        __mant64_z &= ~(uint64_t) 0x7F;
        __mant32_z2 = __q32 << 1;

        __rem64 = ((__rem64 - (uint64_t) __mant32_z2 * (uint32_t) (__mant_b >> 32)) << 28)
                - (uint64_t) __mant32_z2 * ((uint32_t) __mant_b >> 4);

        if (__rem64 & _CCCL_FPEMU_SIGN_64)
        {
          __mant64_z -= 1 << 7;
        }
        else if (__rem64)
        {
          __mant64_z |= 1;
        }
      }

      return ::cuda::__internal_fp64emu_round_pack<_Rm>(__sign_z, __exp_z, __mant64_z);
    }))
#endif // _CCCL_FPEMU_PACKED_VIA_UNPACKED
} // __internal_fp64emu_ddiv

//! @brief Divide two double-precision floating point numbers
//!
//! This function divides two double-precision floating point numbers.
//! It works by splitting the numbers into sign, exponent, and mantissa, normalizing the mantissa,
//! and then computing the division of the mantissa.
//!
//! @param __x The first double-precision floating point number
//! @param __y The second double-precision floating point number
//! @return The result of the division
template <fpemu_accuracy _Acc = fpemu_accuracy::def>
_CCCL_TRIVIAL_HOST_DEVICE_API __fpbits64_unpacked
__internal_fp64emu_ddiv_unpacked(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept
{
  // ---- True unpacked divide -------------------------------------------
  // Operates directly on the fully-accurate unpacked operands (no operand
  // pack, no legacy packed kernel). The full unpack has already normalized
  // denormals and encoded inf/nan in the exponent band, so the significand
  // is mantissa>>_CCCL_FPEMU_EXTRA_BITS (implicit bit at 52) and the exponent is the
  // IEEE-biased value -- no subnormal renormalization needed. The proven
  // fixed-point reciprocal quotient is computed exactly as the packed core,
  // then expressed on the universal unpacked scale (implicit bit at 61, a
  // sticky LSB) so the full pack does the single correctly-rounded
  // finalization (subnormal / overflow / rounding). On the host, all methods
  // produce a correctly rounded quotient; on the device, high preserves 9
  // guard bits clamped to the exact side of one half (so chains see 62 bits),
  // while mid/low return the cubic estimate directly with a sticky bit (<= 1 ULP).
  constexpr int32_t __nan_band = 0x0007f28d;
  constexpr int32_t __inf_band = 0x00002000;

  const int32_t __exp_x     = (int32_t) __x.exponent;
  const int32_t __exp_y     = (int32_t) __y.exponent;
  const bool __sign_z       = ((__x.sign != 0) ^ (__y.sign != 0));
  const uint64_t __sign_bit = (uint64_t) __sign_z << 63;

  // Special operands: build the canonical packed result and unpack it (rare,
  // off the hot path -- no arithmetic round trip; range checks handle drifted Inf/NaN sentinels).
  if ((__exp_x >= __inf_band) || (__exp_y >= __inf_band) || (__x.mantissa == 0) || (__y.mantissa == 0))
  {
    const bool __nan_x  = (__exp_x >= __nan_band);
    const bool __nan_y  = (__exp_y >= __nan_band);
    const bool __inf_x  = !__nan_x && (__exp_x >= __inf_band);
    const bool __inf_y  = !__nan_y && (__exp_y >= __inf_band);
    const bool __zero_x = (__x.mantissa == 0);
    const bool __zero_y = (__y.mantissa == 0);

    if (__nan_x || __nan_y)
    {
      return ::cuda::__internal_fp64emu_unpack((__fpbits64) _CCCL_FPEMU_DEFNAN_64);
    }
    if (__inf_x)
    {
      if (__inf_y)
      {
        return ::cuda::__internal_fp64emu_unpack((__fpbits64) _CCCL_FPEMU_DEFNAN_64); // inf/inf
      }
      return ::cuda::__internal_fp64emu_unpack((__fpbits64) (__sign_bit | _CCCL_FPEMU_INF_64)); // inf/finite
    }
    if (__inf_y)
    {
      return ::cuda::__internal_fp64emu_unpack((__fpbits64) __sign_bit); // finite/inf -> 0
    }
    if (__zero_y)
    {
      if (__zero_x)
      {
        return ::cuda::__internal_fp64emu_unpack((__fpbits64) _CCCL_FPEMU_DEFNAN_64); // 0/0
      }
      return ::cuda::__internal_fp64emu_unpack((__fpbits64) (__sign_bit | _CCCL_FPEMU_INF_64)); // x/0
    }
    return ::cuda::__internal_fp64emu_unpack((__fpbits64) __sign_bit); // 0/finite -> 0
  }

  // ---- finite / finite : fixed-point reciprocal division --------------
  uint64_t __mant_a = __x.mantissa >> _CCCL_FPEMU_EXTRA_BITS; // 53-bit significand, implicit bit at 52
  uint64_t __mant_b = __y.mantissa >> _CCCL_FPEMU_EXTRA_BITS;
  int32_t __exp_z   = __exp_x - __exp_y + 0x3FE;

  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    ({
      const uint32_t __k = (__mant_a < __mant_b) ? 1u : 0u;
      __exp_z -= static_cast<int32_t>(__k);
      const int64_t __y_rcp = ::cuda::__internal_fp64emu_div_rcp_q60_dev(__mant_b);
      const int64_t __top   = ::cuda::__internal_fp64emu_smul61_top64_dev(static_cast<int64_t>(__mant_a << 8), __y_rcp);
      const int64_t __q_est = __top << (4u + __k);

      __fpbits64_unpacked __r{};
      __r.sign     = __sign_z ? (1u << 31) : 0u;
      __r.exponent = static_cast<uint32_t>(__exp_z + 1);
      if constexpr (_Acc != fpemu_accuracy::high)
      {
        int64_t __clamped = (__q_est < (int64_t{1} << 60)) ? (int64_t{1} << 60) : __q_est;
        if (__clamped >= (int64_t{1} << 61))
        {
          __clamped = (int64_t{1} << 61) - 1;
        }
        // Sticky bit prevents pack from treating the truncated estimate as a halfway tie.
        __r.mantissa = (static_cast<uint64_t>(__clamped) << 1) | 1ULL;
      }
      else
      {
        uint64_t __q  = static_cast<uint64_t>(__q_est) >> 8;
        int64_t __rem = static_cast<int64_t>((__mant_a << (52u + __k)) - (__q * __mant_b));
        if (__rem < 0)
        {
          --__q;
          __rem += static_cast<int64_t>(__mant_b);
        }
        else if (static_cast<uint64_t>(__rem) >= __mant_b)
        {
          ++__q;
          __rem -= static_cast<int64_t>(__mant_b);
        }
        // Guard bits: floor(rem * 2^9 / B) from the reciprocal (within one unit), kept on the exact
        // side of one half and nonzero for an inexact quotient, so that pack still rounds
        // correctly while a chain of unpacked operations sees the quotient to 62 bits.
        const uint64_t __two_rem = static_cast<uint64_t>(__rem) << 1;
        uint32_t __g             = static_cast<uint32_t>(
          (static_cast<uint64_t>(static_cast<uint32_t>(static_cast<uint64_t>(__rem) >> 21))
           * static_cast<uint64_t>(static_cast<uint32_t>(__y_rcp >> 29)))
          >> 53);
        const uint32_t __g_lo = (__two_rem >= __mant_b) ? 0x100u : 0u;
        __g                   = (__g < __g_lo) ? __g_lo : __g;
        __g                   = (__g > (__g_lo | 0xFFu)) ? (__g_lo | 0xFFu) : __g;
        __g |= (__rem != 0) ? 1u : 0u;
        __r.mantissa = (__q << 9) | __g;
      }
      return __r;
    }),
    ({
      if (__mant_a < __mant_b)
      {
        --__exp_z;
        __mant_a <<= 11;
      }
      else
      {
        __mant_a <<= 10;
      }
      __mant_b <<= 11;

      uint32_t __recip32   = ::cuda::__internal_fp64emu_div_recip32((uint32_t) (__mant_b >> 32)) - 2;
      uint32_t __mant32_z  = (uint32_t) (((uint64_t) (uint32_t) (__mant_a >> 32) * (uint64_t) __recip32) >> 32);
      uint32_t __mant32_z2 = __mant32_z << 1;
      uint64_t __rem64     = ((__mant_a - (uint64_t) __mant32_z2 * (uint32_t) (__mant_b >> 32)) << 28)
                           - (uint64_t) __mant32_z2 * ((uint32_t) __mant_b >> 4);
      uint32_t __q32       = (uint32_t) (((uint64_t) (uint32_t) (__rem64 >> 32) * (uint64_t) __recip32) >> 32) + 4;
      uint64_t __mant64_z  = ((uint64_t) __mant32_z << 32) + ((uint64_t) __q32 << 4);

      // Refine if the quotient is close to a rounding boundary (exact remainder).
      if ((__mant64_z & 0x1FF) < (4u << 4))
      {
        __q32 &= ~7u;
        __mant64_z &= ~(uint64_t) 0x7F;
        __mant32_z2 = __q32 << 1;
        __rem64     = ((__rem64 - (uint64_t) __mant32_z2 * (uint32_t) (__mant_b >> 32)) << 28)
                    - (uint64_t) __mant32_z2 * ((uint32_t) __mant_b >> 4);
        if (__rem64 & _CCCL_FPEMU_SIGN_64)
        {
          __mant64_z -= 1 << 7;
        }
        else if (__rem64)
        {
          __mant64_z |= 1;
        }
      }

      // round_pack expects the leading significand bit at 62 and exp == biased-1.
      // The universal unpacked scale puts the implicit bit at 61 with _CCCL_FPEMU_EXTRA_BITS
      // round bits and exponent == IEEE-biased (== exp_z + 1); shift the leading
      // bit down one place (preserving the dropped bit as sticky) and let the
      // full pack round + emit subnormal / saturate to inf.
      __fpbits64_unpacked __r{};
      __r.sign     = __sign_z ? (1u << 31) : 0u;
      __r.exponent = (uint32_t) (__exp_z + 1);
      __r.mantissa = (__mant64_z >> 1) | (__mant64_z & 1);
      return __r;
    }))
} // __internal_fp64emu_ddiv_unpacked

// ============================================================================
// Builtin declarations/implementations for division operations
// ============================================================================
#ifdef _CCCL_FPEMU_INLINE
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_rn(__fpbits64 __x, __fpbits64 __y) noexcept
{
  return ::cuda::__internal_fp64emu_ddiv<__fpemu_rounding::rn, fpemu_accuracy::high>(__x, __y);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_rz(__fpbits64 __x, __fpbits64 __y) noexcept
{
  return ::cuda::__internal_fp64emu_ddiv<__fpemu_rounding::rz, fpemu_accuracy::high>(__x, __y);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_ru(__fpbits64 __x, __fpbits64 __y) noexcept
{
  return ::cuda::__internal_fp64emu_ddiv<__fpemu_rounding::ru, fpemu_accuracy::high>(__x, __y);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_rd(__fpbits64 __x, __fpbits64 __y) noexcept
{
  return ::cuda::__internal_fp64emu_ddiv<__fpemu_rounding::rd, fpemu_accuracy::high>(__x, __y);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_ddiv_rn(__fpbits64 __x, __fpbits64 __y) noexcept
{
  return ::cuda::__internal_fp64emu_ddiv<__fpemu_rounding::rn, fpemu_accuracy::high>(__x, __y);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_ddiv_rn(__fpbits64 __x, __fpbits64 __y) noexcept
{
  return ::cuda::__internal_fp64emu_ddiv<__fpemu_rounding::rn, fpemu_accuracy::mid>(__x, __y);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_ddiv_rn(__fpbits64 __x, __fpbits64 __y) noexcept
{
  return ::cuda::__internal_fp64emu_ddiv<__fpemu_rounding::rn, fpemu_accuracy::low>(__x, __y);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_ddiv(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept
{
  return ::cuda::__internal_fp64emu_ddiv_unpacked<fpemu_accuracy::high>(__x, __y);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_high_ddiv(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept
{
  return ::cuda::__internal_fp64emu_ddiv_unpacked<fpemu_accuracy::high>(__x, __y);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_mid_ddiv(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept
{
  return ::cuda::__internal_fp64emu_ddiv_unpacked<fpemu_accuracy::mid>(__x, __y);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_low_ddiv(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept
{
  return ::cuda::__internal_fp64emu_ddiv_unpacked<fpemu_accuracy::low>(__x, __y);
}
#else
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_rn(__fpbits64 x, __fpbits64 y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_rz(__fpbits64 x, __fpbits64 y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_ru(__fpbits64 x, __fpbits64 y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_rd(__fpbits64 x, __fpbits64 y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_ddiv_rn(__fpbits64 x, __fpbits64 y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_ddiv_rn(__fpbits64 x, __fpbits64 y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_ddiv_rn(__fpbits64 x, __fpbits64 y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_ddiv(__fpbits64_unpacked x, __fpbits64_unpacked y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_high_ddiv(__fpbits64_unpacked x, __fpbits64_unpacked y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_mid_ddiv(__fpbits64_unpacked x, __fpbits64_unpacked y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_low_ddiv(__fpbits64_unpacked x, __fpbits64_unpacked y) noexcept;
#endif // _CCCL_FPEMU_INLINE
_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>
#endif // _CUDA___FP_FPEMU_IMPL_DIV_H (builtins)

#if defined(_CCCL_FPEMU_API_CLASSES_DEFINED) && !defined(_CCCL_FPEMU_DDIV_API_MERGED)
#define _CCCL_FPEMU_DDIV_API_MERGED
#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
// ============================================================================
// API (merged from fp64emu_ddiv_api.hpp)
// ============================================================================

// Default API implementation
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc>
operator/(const fpemu<double, _Acc>& __x, const fpemu<double, _Acc>& __y) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_high_ddiv_rn(__x.__bits_, __y.__bits_));
  }
  else if constexpr (_Acc == fpemu_accuracy::mid)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_mid_ddiv_rn(__x.__bits_, __y.__bits_));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_low_ddiv_rn(__x.__bits_, __y.__bits_));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_ddiv_rn(__x.__bits_, __y.__bits_));
  }
} // operator /

template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc>
__ddiv_rn(const fpemu<double, _Acc>& __x, const fpemu<double, _Acc>& __y) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
      ::cuda::__fp64emu_high_ddiv_rn(::cuda::std::bit_cast<__fpbits64>(__x), ::cuda::std::bit_cast<__fpbits64>(__y)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
      ::cuda::__fp64emu_low_ddiv_rn(::cuda::std::bit_cast<__fpbits64>(__x), ::cuda::std::bit_cast<__fpbits64>(__y)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
      ::cuda::__fp64emu_mid_ddiv_rn(::cuda::std::bit_cast<__fpbits64>(__x), ::cuda::std::bit_cast<__fpbits64>(__y)));
  }
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc>
__ddiv_rz(const fpemu<double, _Acc>& __x, const fpemu<double, _Acc>& __y) noexcept
{
  return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
    ::cuda::__fp64emu_ddiv_rz(::cuda::std::bit_cast<__fpbits64>(__x), ::cuda::std::bit_cast<__fpbits64>(__y)));
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc>
__ddiv_ru(const fpemu<double, _Acc>& __x, const fpemu<double, _Acc>& __y) noexcept
{
  return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
    ::cuda::__fp64emu_ddiv_ru(::cuda::std::bit_cast<__fpbits64>(__x), ::cuda::std::bit_cast<__fpbits64>(__y)));
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc>
__ddiv_rd(const fpemu<double, _Acc>& __x, const fpemu<double, _Acc>& __y) noexcept
{
  return ::cuda::std::bit_cast<fpemu<double, _Acc>>(
    ::cuda::__fp64emu_ddiv_rd(::cuda::std::bit_cast<__fpbits64>(__x), ::cuda::std::bit_cast<__fpbits64>(__y)));
}

// Operator/ for unpacked division
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu_unpacked<double, _Acc>
operator/(const fpemu_unpacked<double, _Acc>& __x, const fpemu_unpacked<double, _Acc>& __y) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(
      ::cuda::__fp64emu_unpacked_high_ddiv(__x.__bits_, __y.__bits_));
  }
  else if constexpr (_Acc == fpemu_accuracy::mid)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(
      ::cuda::__fp64emu_unpacked_mid_ddiv(__x.__bits_, __y.__bits_));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(
      ::cuda::__fp64emu_unpacked_low_ddiv(__x.__bits_, __y.__bits_));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(
      ::cuda::__fp64emu_unpacked_ddiv(__x.__bits_, __y.__bits_));
  }
} // operator/

template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu_unpacked<double, _Acc>
__ddiv_rn(const fpemu_unpacked<double, _Acc>& __x, const fpemu_unpacked<double, _Acc>& __y) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(::cuda::__fp64emu_unpacked_high_ddiv(
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__x), ::cuda::std::bit_cast<__fpbits64_unpacked>(__y)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(::cuda::__fp64emu_unpacked_low_ddiv(
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__x), ::cuda::std::bit_cast<__fpbits64_unpacked>(__y)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(::cuda::__fp64emu_unpacked_mid_ddiv(
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__x), ::cuda::std::bit_cast<__fpbits64_unpacked>(__y)));
  }
}

// Mixed-operand promoters (relocated from the class body; formerly hidden
// friends). Enabled only when at least one operand is an fpemu and at least
// one is a built-in arithmetic type: both operands are promoted to the fpemu
// type and the exact-match core above is called. Pure fpemu/fpemu calls bind
// to the cores directly; pure arithmetic calls are left to the language.

_CCCL_TEMPLATE(class _T1, class _T2)
_CCCL_REQUIRES(__fpemu_mixed_v<_T1, _T2>)
_CCCL_HOST_DEVICE_API __fpemu_pick_t<_T1, _T2> __ddiv_rn(const _T1& __x, const _T2& __y) noexcept
{
  using _Fp = __fpemu_pick_t<_T1, _T2>;
  return __ddiv_rn(_Fp(__x), _Fp(__y));
}

_CCCL_TEMPLATE(class _T1, class _T2)
_CCCL_REQUIRES(__fpemu_mixed_v<_T1, _T2>)
_CCCL_HOST_DEVICE_API __fpemu_pick_t<_T1, _T2> __ddiv_rz(const _T1& __x, const _T2& __y) noexcept
{
  using _Fp = __fpemu_pick_t<_T1, _T2>;
  return __ddiv_rz(_Fp(__x), _Fp(__y));
}

_CCCL_TEMPLATE(class _T1, class _T2)
_CCCL_REQUIRES(__fpemu_mixed_v<_T1, _T2>)
_CCCL_HOST_DEVICE_API __fpemu_pick_t<_T1, _T2> __ddiv_ru(const _T1& __x, const _T2& __y) noexcept
{
  using _Fp = __fpemu_pick_t<_T1, _T2>;
  return __ddiv_ru(_Fp(__x), _Fp(__y));
}

_CCCL_TEMPLATE(class _T1, class _T2)
_CCCL_REQUIRES(__fpemu_mixed_v<_T1, _T2>)
_CCCL_HOST_DEVICE_API __fpemu_pick_t<_T1, _T2> __ddiv_rd(const _T1& __x, const _T2& __y) noexcept
{
  using _Fp = __fpemu_pick_t<_T1, _T2>;
  return __ddiv_rd(_Fp(__x), _Fp(__y));
}
_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>
#endif // _CUDA___FP_FPEMU_IMPL_DIV_H
