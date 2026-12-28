//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FP_FPEMU_IMPL_FMA_H
#define _CUDA___FP_FPEMU_IMPL_FMA_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

//! @file fpemu_impl_fma.h
//! @brief Implementation of fused multiply-add operations (FMA & MAD) for FPEMU floating point emulation library
//!
//! This header provides the implementation of fused multiply-add operations for the FPEMU library.
//! It includes:
//!   - Fused multiply-add functions for different accuracy and range configurations
//!   - Special case handling for NaN, inf, zero, etc
//!
//! The implementation is designed to work across both host and device code
//! through appropriate decorators and provide bit-exact results matching hardware
//! floating point units.

#include <cuda/__cmath/mul_hi.h>
#include <cuda/__fp/fpemu_impl.h>
#include <cuda/__fp/fpemu_impl_unpack.h>
#include <cuda/std/__bit/countl.h>
// The ::fma host seed from the platform's <math.h>, which no hand-written declaration
// can portably match, plus the cuda::std::fma the end of this file extends.
#include <cuda/std/__cmath/fma.h>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
//! @brief Pure FMA core operating on the unpacked representation.
//!
//! Consumes/produces __fpbits64_unpacked exactly as produced by the universal
//! __internal_fp64emu_unpack and consumed by __internal_fp64emu_pack.
//! Inputs carry a normalized mantissa (implicit bit set, denormals normalized)
//! with inf/nan encoded in the exponent band (around the 0x00007ff0 / 0x0007ff00
//! magics), so the floating-point class is read from the exponent rather than a
//! separate field. The returned value is the pre-rounding intermediate: a 64-bit
//! mantissa with a sticky LSB and an exponent that may be <= 0 (subnormal) or in
//! the inf/nan band. Final rounding, subnormal shifting and inf/saturate are the
//! job of pack. Templated on the rounding mode (sign-of-zero, rd handling) and
//! the method (product accuracy via __mul_128 and range-based special handling).
//! @brief Exact 128-bit FMA core operating on the unpacked representation (host path).
template <fpemu_accuracy _Acc = fpemu_accuracy::def>
_CCCL_TRIVIAL_HOST_DEVICE_API __fpbits64_unpacked
__internal_fp64emu_fma_unpacked_host(__fpbits64_unpacked __a, __fpbits64_unpacked __b, __fpbits64_unpacked __c) noexcept
{
  constexpr fpemu_accuracy __acc_forced = fpemu_accuracy::_CCCL_FPEMU_FMA_METHOD;
  constexpr fpemu_accuracy __acc_used   = (__acc_forced != fpemu_accuracy::unset) ? __acc_forced : _Acc;
  // Unpacked cores always run on the fully-accurate full-range unpack/pack
  // boundary (method-independent): the inf/nan folds stay live and underflow
  // flows to the full pack (no FTZ, correct subnormal + min_normal round-up).

  // Inf/Nan exponent magics produced by the universal unpack.
  constexpr uint32_t __inf_exp = 0x00007ff0u;
  constexpr int32_t __nan_exp  = 0x0007ff00;

  __fpbits64_unpacked __r{};
  __fpemu_uint128 __mantissa_ab;
  __uint64x2 __ab_res{};

  // MUL START:
  // Compute mantissa_ab - the product of a and b in 128-bit
  __uint32x2 __a_32x2 = ::cuda::std::bit_cast<__uint32x2>(__a.mantissa);
  __uint32x2 __b_32x2 = ::cuda::std::bit_cast<__uint32x2>(__b.mantissa);
  __ab_res            = ::cuda::std::bit_cast<__uint64x2>(::cuda::__mul_128<__acc_used>(__a_32x2, __b_32x2));

  __mantissa_ab              = ::cuda::std::bit_cast<__fpemu_uint128>(__ab_res);
  __uint32x4 __mantissa_ab32 = ::cuda::std::bit_cast<__uint32x4>(__mantissa_ab);

  // Exponents/signs (read with explicit signedness: the public field is
  // uint32 but the core needs signed arithmetic for subnormal exponents).
  int32_t __exponent_ab = (int32_t) __a.exponent + (int32_t) __b.exponent - (int32_t) __fpemu_bias;
  int32_t __exponent_c  = (int32_t) __c.exponent;
  int32_t __sign_ab     = (int32_t) (__a.sign ^ __b.sign);
  int32_t __sign_c      = (int32_t) __c.sign;

  // Compute exponent_ab_new - the exponent of the product of a and b
  int __mul_nzeros          = __mantissa_ab32.hi.x[1] < 0x08000000;
  int32_t __exponent_ab_new = __exponent_ab - __mul_nzeros + 1;
  // Shift mantissa_ab
  __mantissa_ab = __mantissa_ab << (11 - _CCCL_FPEMU_EXTRA_BITS + __mul_nzeros);
  // Compute mantissa_c - the mantissa of c
  __fpemu_uint128 __mantissa_c = __c.mantissa;
  // Compute mantissa_r - the result of the product of a and b and c
  __fpemu_uint128 __mantissa_r;

  {
    // Check if a or b is inf and c is inf and sign_ab != sign_c then return NaN
    if ((__a.exponent == __inf_exp || __b.exponent == __inf_exp) && __c.exponent == __inf_exp && __sign_ab != __sign_c)
    {
      __exponent_ab_new = __nan_exp;
    }
  }

  // Check if exponent_ab_new is INF_ZERO then return NaN
  if (__exponent_ab_new == (int32_t) __fpemu_inf_zero)
  {
    __exponent_ab_new = __nan_exp;
  }

  // ADD START:
  // Compute exponent_r - the larger of exponent_ab_new and exponent_c
  int32_t __exponent_r = _CCCL_FPEMU_MAX(__exponent_ab_new, __exponent_c);

  // Compute delta_a and delta_b for mantissas shift
  int32_t __delta_a = __exponent_r - __exponent_ab_new;
  int32_t __delta_b = __exponent_r - __exponent_c;

  // Shift mantissas with jam only (SoftFloat shiftRightJam*); round at pack
  __mantissa_ab = ::cuda::__shr_128_jam(__mantissa_ab, __delta_a);
  __mantissa_c  = ::cuda::__shr_128_jam(__mantissa_c << 64, __delta_b);

  // Add or subtract mantissas
  uint32_t __sign_r = __sign_ab;
  if (__sign_ab == __sign_c)
  {
    __mantissa_r = __mantissa_ab + __mantissa_c;
  }
  else if (__mantissa_ab == __mantissa_c)
  {
    __mantissa_r = 0;
  }
  else if ((__mantissa_ab > __mantissa_c))
  {
    __mantissa_r = __mantissa_ab - __mantissa_c;
  }
  else // mantissa_ab < mantissa_c
  {
    __sign_r     = __sign_c;
    __mantissa_r = __mantissa_c - __mantissa_ab;
  }

  if (__mantissa_r == 0)
  {
    // Exact cancellation -> zero. IEEE-754 6.3 would make this -0 under
    // round-toward-negative (rd); that rounding-dependent zero sign is
    // intentionally NOT honored here (the core is rounding-independent), so
    // the zero is -0 only when both effective signs are negative.
    __sign_r = __sign_ab & __sign_c;
  }

  // Normalize mantissa_r
  const uint64_t __hi = ::cuda::__fpemu_hi64(__mantissa_r);
  const uint64_t __lo = ::cuda::__fpemu_lo64(__mantissa_r);
  // __nzeros is the 128-bit leading zero count minus one: countl_zero(__hi << 1) for a nonzero upper word,
  // (64 + countl_zero(__lo)) - 1 when the upper word is zero
  int __nzeros =
    (__hi == 0) ? (::cuda::std::countl_zero(__lo) + 63) : (::cuda::std::countl_zero((uint64_t) (__hi << 1)));

  // Shift mantissa_r
  __mantissa_r = (__nzeros == 0) ? (__mantissa_r >> 1) : (__mantissa_r << (__nzeros - 1));

  __uint64x2 __mantissa_r64 = ::cuda::std::bit_cast<__uint64x2>(__mantissa_r);

  // The result class (inf vs finite-overflow) is recoverable from the
  // exponent band by pack: genuine infinities inherit the huge exponent of
  // their inf operand, finite results never reach it. So no class field is
  // written here; the inf-inf -> NaN and inf*0 -> NaN cases were already
  // folded into exponent_ab_new (NAN_EXP) above.
  __r.sign = __sign_r;
  // +1 matches the unified pack's "mask the implicit bit" convention
  // (pack reconstitutes via exp-1); the +1/-1 cancel so packed FMA is
  // bit-exact with the legacy add-convention packer.
  __r.exponent = static_cast<uint32_t>(__exponent_r - __nzeros + 1);
  __r.mantissa = __mantissa_r64.x[1] | (__mantissa_r64.x[0] != 0);

  // The unpacked core runs on the full-range boundary: underflow (and the rare
  // top-subnormal -> min_normal round-up) flows to the full pack, which has the
  // complete mantissa and resolves the correct subnormal / min_normal for every
  // rounding mode. No FTZ here, so no rounding-dependent fix-up is needed.

  return __r;
} // __internal_fp64emu_fma_unpacked_host

#if _CCCL_CUDA_COMPILATION()

// Some code bases define `noinline` as a macro, which would break _CCCL_NOINLINE.
#  ifdef noinline
#    pragma push_macro("noinline")
#    undef noinline
#    define _LIBCUDACXX_POP_MACRO_noinline
#  endif // noinline

struct __fp64emu_fma96_res
{
  int64_t __sum;
  uint32_t __frac2;
  uint32_t __plow;
  int32_t __e_max;
  uint64_t __m;
  int32_t __exp;
  uint32_t __guard;
  uint32_t __amt;
  uint32_t __n;
  bool __swap;
  bool __neg;
};

//! @brief Lean device-side 96-bit signed FMA fast step.
//!        Computes exact 128-bit product {p, pmid, plow} via 4 wide 32x32 multiplies,
//!        performs the 96-bit aligned sum {sum, frac2}, and extracts a 21-bit guard window
//!        below bit 9 (53-bit ULP). Retains {sum, frac2, plow, e_max} so deep cancellations
//!        (amt >= 21, which mathematically guarantee !swap && 1 <= n <= 4 for 62-bit unpacked
//!        operands or 2 <= n <= 6 for 61-bit packed operands) normalize via the lightweight
//!        out-of-line cancellation normalizer without recomputing a*b.
template <bool _Unpacked62 = false>
_CCCL_DEVICE_API _CCCL_FORCEINLINE __fp64emu_fma96_res __internal_fp64emu_fma96_dev(
  int64_t __am, int32_t __ea, int64_t __bm, int32_t __eb, int64_t __cm, int32_t __ec) noexcept
{
  // Exact 128-bit signed product am * bm = p * 2^64 + pmid * 2^32 + plow via 4 wide 32x32 muls.
  const auto __a0 = static_cast<int32_t>(__am);
  const int32_t __a1 =
    static_cast<int32_t>(static_cast<uint64_t>(__am) >> 32) + static_cast<int32_t>(static_cast<uint32_t>(__am) >> 31);
  const auto __b0 = static_cast<int32_t>(__bm);
  const int32_t __b1 =
    static_cast<int32_t>(static_cast<uint64_t>(__bm) >> 32) + static_cast<int32_t>(static_cast<uint32_t>(__bm) >> 31);
  const int64_t __low64 = static_cast<int64_t>(__a0) * static_cast<int64_t>(__b0);
  const int64_t __mid =
    static_cast<int64_t>(static_cast<int32_t>(__low64 >> 32))
    + (static_cast<int64_t>(__a1) * static_cast<int64_t>(__b0))
    + (static_cast<int64_t>(__a0) * static_cast<int64_t>(__b1));
  const int64_t __p =
    static_cast<int64_t>(static_cast<int32_t>(__mid >> 32)) + (static_cast<int64_t>(__a1) * static_cast<int64_t>(__b1));
  const uint32_t __pmid = static_cast<uint32_t>(__mid);
  const uint32_t __plow = static_cast<uint32_t>(__low64);

  const int32_t __p_exp  = __ea + __eb - (_Unpacked62 ? 1020 : 1019);
  const int32_t __ec_eff = (__cm == 0) ? (__p_exp - 128) : __ec;
  const int32_t __diff   = __p_exp - __ec_eff;
  const bool __swap      = (__diff < 0);
  const uint32_t __n     = static_cast<uint32_t>(__swap ? -__diff : __diff);
  const int64_t __small  = __swap ? __p : __cm;
  int64_t __sum          = __swap ? __cm : __p;

  const int64_t __aligned = (__n >= 64u) ? (__small >> 63) : (__small >> __n);
  uint32_t __frac{};
  if (__n == 0u)
  {
    __frac = 0u;
  }
  else if (__n < 64u)
  {
    __frac = static_cast<uint32_t>((static_cast<uint64_t>(__small) << (64u - __n)) >> 32);
  }
  else if (__n < 96u)
  {
    const auto __small_hi = static_cast<int32_t>(static_cast<uint64_t>(__small) >> 32);
    __frac                = static_cast<uint32_t>(__small_hi >> (__n - 64u));
  }
  else
  {
    __frac = static_cast<uint32_t>(__small >> 63);
  }

  const uint32_t __mid_sh = (__swap && (__n >= 32u)) ? 0u : (__pmid >> (__swap ? __n : 0u));
  const uint32_t __frac2  = __frac + __mid_sh;
  const int64_t __carry   = (__frac2 < __frac) ? int64_t{1} : int64_t{0};
  __sum                   = __sum + __aligned + __carry;

  const int32_t __e_max   = __swap ? __ec_eff : __p_exp;
  const auto __hi         = static_cast<int32_t>(static_cast<uint64_t>(__sum) >> 32);
  const auto __lo         = static_cast<uint32_t>(__sum);
  const uint32_t __hi_xor = static_cast<uint32_t>(__hi ^ (__hi >> 31));
  const uint32_t __amt    = static_cast<uint32_t>(::cuda::std::countl_zero(__hi_xor));

  uint32_t __m_lo{};
  uint32_t __m_hi{};
  int32_t __exp_out{};
  if constexpr (_Unpacked62)
  {
    // Full 62-bit operands satisfy |sum| < 5*2^60 < 2^63, so amt >= 1; amt == 1 carries into bit 62.
    if (__amt == 1u)
    {
      __m_hi    = static_cast<uint32_t>(__hi >> 1);
      __m_lo    = ::__funnelshift_r(__lo, static_cast<uint32_t>(__hi), 1u);
      __exp_out = __e_max + 1;
    }
    else
    {
      const uint32_t __s = __amt - 2u;
      __m_lo             = ::__funnelshift_l(__frac2, __lo, __s);
      __m_hi             = ::__funnelshift_l(__lo, static_cast<uint32_t>(__hi), __s);
      __exp_out          = __e_max - static_cast<int32_t>(__s);
    }
  }
  else
  {
    const uint32_t __s = __amt - 2u;
    __m_lo             = ::__funnelshift_l(__frac2, __lo, __s);
    __m_hi             = ::__funnelshift_l(__lo, static_cast<uint32_t>(__hi), __s);
    __exp_out          = __e_max - static_cast<int32_t>(__s) + 1;
  }
  const uint32_t __guard = ::__funnelshift_l(__frac2, __lo, __amt + 10u);

  const uint64_t __m = (static_cast<uint64_t>(__m_hi) << 32) | static_cast<uint64_t>(__m_lo);
  return {__sum, __frac2, __plow, __e_max, __m, __exp_out, __guard, __amt, __n, __swap, (__hi < 0)};
} // __internal_fp64emu_fma96_dev

//! @brief Normalize an exact 128-bit signed cancellation result {sum, (frac2 << 32) | plow}
//!        from 62-bit unpacked operands. For amt >= 21 we have !swap && 1 <= n <= 4, so all bits
//!        of cm shifted right by n lie in {sum, frac2} and {sum, frac2, plow} is bit-for-bit exact
//!        with zero sticky tail. Out-of-line so unrolled FMA loops avoid code-size bloat while
//!        still skipping multiply recomputation on deep cancellations.
_CCCL_DEVICE_API _CCCL_NOINLINE inline __fpbits64_unpacked __internal_fp64emu_fma_norm_cancel_dev(
  int64_t __sum, uint32_t __frac2, uint32_t __plow, int32_t __e_max, uint32_t __zero_sign) noexcept
{
  const uint64_t __lo64 = (static_cast<uint64_t>(__frac2) << 32) | static_cast<uint64_t>(__plow);
  __fpbits64_unpacked __r{};
  if (__sum == 0 && __lo64 == 0ULL)
  {
    __r.sign     = __zero_sign;
    __r.exponent = static_cast<uint32_t>(-2037);
    __r.mantissa = 0ULL;
    return __r;
  }

  const bool __neg = (__sum < 0);
  uint64_t __u_hi  = static_cast<uint64_t>(__sum);
  uint64_t __u_lo  = __lo64;
  if (__neg)
  {
    __u_lo = 0ULL - __u_lo;
    __u_hi = ~__u_hi + ((__u_lo == 0ULL) ? 1ULL : 0ULL);
  }

  uint64_t __mant{};
  int32_t __exp_out{};
  if (__u_hi != 0ULL)
  {
    const uint32_t __lz = static_cast<uint32_t>(::cuda::std::countl_zero(__u_hi));
    const uint32_t __sh = __lz - 2u;
    __mant    = (__sh == 0u)
                ? (__u_hi | static_cast<uint64_t>(__u_lo != 0ULL))
                : ((__u_hi << __sh) | (__u_lo >> (64u - __sh)) | static_cast<uint64_t>((__u_lo << __sh) != 0ULL));
    __exp_out = __e_max - static_cast<int32_t>(__sh);
  }
  else
  {
    const uint32_t __lz = static_cast<uint32_t>(::cuda::std::countl_zero(__u_lo));
    if (__lz < 2u)
    {
      const uint32_t __rsh = 2u - __lz;
      __mant               = (__u_lo >> __rsh) | static_cast<uint64_t>((__u_lo & ((1ULL << __rsh) - 1ULL)) != 0ULL);
    }
    else
    {
      __mant = __u_lo << (__lz - 2u);
    }
    __exp_out = __e_max - 62 - static_cast<int32_t>(__lz);
  }

  __r.sign     = __neg ? (1u << 31) : 0u;
  __r.exponent = static_cast<uint32_t>(__exp_out);
  __r.mantissa = __mant;
  return __r;
} // __internal_fp64emu_fma_norm_cancel_dev

//! @brief Out-of-line exact-cancellation normalizer + packer for packed FMA on device.
template <__fpemu_rounding _Rm>
_CCCL_DEVICE_API _CCCL_NOINLINE __fpbits64 __internal_fp64emu_fma_norm_cancel_packed_dev(
  int64_t __sum, uint32_t __frac2, uint32_t __plow, int32_t __e_max, uint32_t __zero_sign) noexcept
{
  const uint64_t __lo64 = (static_cast<uint64_t>(__frac2) << 32) | static_cast<uint64_t>(__plow);
  if (__sum == 0 && __lo64 == 0ULL)
  {
    return (__fpbits64) (static_cast<uint64_t>(__zero_sign) << 32);
  }

  const bool __neg = (__sum < 0);
  uint64_t __u_hi  = static_cast<uint64_t>(__sum);
  uint64_t __u_lo  = __lo64;
  if (__neg)
  {
    __u_lo = 0ULL - __u_lo;
    __u_hi = ~__u_hi + ((__u_lo == 0ULL) ? 1ULL : 0ULL);
  }

  uint64_t __mant{};
  int32_t __exp_out{};
  if (__u_hi != 0ULL)
  {
    const uint32_t __lz = static_cast<uint32_t>(::cuda::std::countl_zero(__u_hi));
    const uint32_t __sh = __lz - 2u;
    __mant    = (__sh == 0u)
                ? (__u_hi | static_cast<uint64_t>(__u_lo != 0ULL))
                : ((__u_hi << __sh) | (__u_lo >> (64u - __sh)) | static_cast<uint64_t>((__u_lo << __sh) != 0ULL));
    __exp_out = __e_max - static_cast<int32_t>(__sh) + 1;
  }
  else
  {
    const uint32_t __lz = static_cast<uint32_t>(::cuda::std::countl_zero(__u_lo));
    if (__lz < 2u)
    {
      const uint32_t __rsh = 2u - __lz;
      __mant               = (__u_lo >> __rsh) | static_cast<uint64_t>((__u_lo & ((1ULL << __rsh) - 1ULL)) != 0ULL);
    }
    else
    {
      __mant = __u_lo << (__lz - 2u);
    }
    __exp_out = __e_max - 61 - static_cast<int32_t>(__lz);
  }

  if (_CCCL_BUILTIN_EXPECT(static_cast<uint32_t>(__exp_out - 1) < 2045u, 1))
  {
    uint64_t __q        = __mant >> 9;
    const uint32_t __rb = static_cast<uint32_t>(__mant & 0x1FFULL);
    if constexpr (_Rm == __fpemu_rounding::rn)
    {
      __q += ((__rb > 0x100u) || ((__rb == 0x100u) && ((__q & 1ULL) != 0ULL))) ? 1ULL : 0ULL;
    }
    else if constexpr (_Rm == __fpemu_rounding::ru)
    {
      __q += (!__neg && (__rb != 0u)) ? 1ULL : 0ULL;
    }
    else if constexpr (_Rm == __fpemu_rounding::rd)
    {
      __q += (__neg && (__rb != 0u)) ? 1ULL : 0ULL;
    }
    const uint64_t __sign_bit = __neg ? _CCCL_FPEMU_SIGN_64 : 0ULL;
    return (__fpbits64) (__sign_bit + (static_cast<uint64_t>(static_cast<uint32_t>(__exp_out - 1)) << 52) + __q);
  }

  __fpbits64_unpacked __r{};
  __r.sign     = __neg ? (1u << 31) : 0u;
  __r.exponent = static_cast<uint32_t>(__exp_out);
  __r.mantissa = __mant;
  return ::cuda::__internal_fp64emu_pack<_Rm>(__r);
} // __internal_fp64emu_fma_norm_cancel_packed_dev

//! @brief Out-of-line special-operand handler (NaN / Inf / a==0 / b==0) for unpacked FMA on device.
_CCCL_DEVICE_API _CCCL_NOINLINE inline __fpbits64_unpacked __internal_fp64emu_fma_unpacked_special_dev(
  __fpbits64_unpacked __a, __fpbits64_unpacked __b, __fpbits64_unpacked __c) noexcept
{
  constexpr int32_t __inf_band = 0x00002000;
  constexpr int32_t __nan_band = 0x0007f28c;
  const int32_t __ea           = static_cast<int32_t>(__a.exponent);
  const int32_t __eb           = static_cast<int32_t>(__b.exponent);
  const int32_t __ec           = static_cast<int32_t>(__c.exponent);
  const uint32_t __sign_ab     = __a.sign ^ __b.sign;

  const bool __nan_a  = (__ea >= __nan_band);
  const bool __nan_b  = (__eb >= __nan_band);
  const bool __nan_c  = (__ec >= __nan_band);
  const bool __inf_a  = !__nan_a && (__ea >= __inf_band);
  const bool __inf_b  = !__nan_b && (__eb >= __inf_band);
  const bool __inf_c  = !__nan_c && (__ec >= __inf_band);
  const bool __zero_a = (__a.mantissa == 0ULL);
  const bool __zero_b = (__b.mantissa == 0ULL);
  const bool __zero_c = (__c.mantissa == 0ULL);

  if (__nan_a || __nan_b || __nan_c || (__inf_a && __zero_b) || (__inf_b && __zero_a)
      || ((__inf_a || __inf_b) && __inf_c && (__sign_ab != __c.sign)))
  {
    return ::cuda::__internal_fp64emu_unpack((__fpbits64) _CCCL_FPEMU_DEFNAN_64);
  }
  if (__inf_a || __inf_b)
  {
    return ::cuda::__internal_fp64emu_unpack(
      (__fpbits64) ((static_cast<uint64_t>(__sign_ab) << 32) | _CCCL_FPEMU_INF_64));
  }
  if (__inf_c)
  {
    return ::cuda::__internal_fp64emu_unpack(
      (__fpbits64) ((static_cast<uint64_t>(__c.sign) << 32) | _CCCL_FPEMU_INF_64));
  }
  if (__zero_c)
  {
    __fpbits64_unpacked __r{};
    __r.sign     = __sign_ab & __c.sign;
    __r.exponent = static_cast<uint32_t>(-2037);
    __r.mantissa = 0ULL;
    return __r;
  }
  return __c;
} // __internal_fp64emu_fma_unpacked_special_dev

//! @brief Fast exact 128-bit signed FMA core for finite inputs (a != 0, b != 0) on device.
//!        Uses 4 wide 32x32 multiplies and native 64-bit arithmetic (no __fpemu_uint128).
template <bool _Unpacked62 = false>
_CCCL_DEVICE_API _CCCL_FORCEINLINE __fpbits64_unpacked __internal_fp64emu_fma_exact128_finite_dev(
  int64_t __am,
  int32_t __ea,
  int64_t __bm,
  int32_t __eb,
  int64_t __cm,
  int32_t __ec,
  uint32_t __sign_ab,
  uint32_t __sign_c) noexcept
{
  const auto __a0 = static_cast<int32_t>(__am);
  const int32_t __a1 =
    static_cast<int32_t>(static_cast<uint64_t>(__am) >> 32) + static_cast<int32_t>(static_cast<uint32_t>(__am) >> 31);
  const auto __b0 = static_cast<int32_t>(__bm);
  const int32_t __b1 =
    static_cast<int32_t>(static_cast<uint64_t>(__bm) >> 32) + static_cast<int32_t>(static_cast<uint32_t>(__bm) >> 31);
  const int64_t __low64 = static_cast<int64_t>(__a0) * static_cast<int64_t>(__b0);
  const int64_t __mid =
    static_cast<int64_t>(static_cast<int32_t>(__low64 >> 32))
    + (static_cast<int64_t>(__a1) * static_cast<int64_t>(__b0))
    + (static_cast<int64_t>(__a0) * static_cast<int64_t>(__b1));
  const int64_t __p =
    static_cast<int64_t>(static_cast<int32_t>(__mid >> 32)) + (static_cast<int64_t>(__a1) * static_cast<int64_t>(__b1));
  const uint64_t __p_lo64 =
    (static_cast<uint64_t>(static_cast<uint32_t>(__mid)) << 32) | static_cast<uint64_t>(static_cast<uint32_t>(__low64));

  const int32_t __p_exp  = __ea + __eb - (_Unpacked62 ? 1020 : 1019);
  const int32_t __ec_eff = (__cm == 0) ? (__p_exp - 128) : __ec;
  const int32_t __diff   = __p_exp - __ec_eff;
  const bool __swap      = (__diff < 0);
  const uint32_t __n     = static_cast<uint32_t>(__swap ? -__diff : __diff);
  const int32_t __e_max  = __swap ? __ec_eff : __p_exp;

  int64_t __hi64{};
  uint64_t __lo64{};
  bool __sticky = false;

  if (!__swap)
  {
    int64_t __c_hi{};
    uint64_t __c_lo{};
    if (__n == 0u)
    {
      __c_hi = __cm;
      __c_lo = 0ULL;
    }
    else if (__n < 64u)
    {
      __c_hi = __cm >> __n;
      __c_lo = static_cast<uint64_t>(__cm) << (64u - __n);
    }
    else if (__n < 128u)
    {
      const uint32_t __k = __n - 64u;
      __c_hi             = __cm >> 63;
      __c_lo             = static_cast<uint64_t>(__cm >> __k);
      __sticky           = (__k != 0u) && ((static_cast<uint64_t>(__cm) << (64u - __k)) != 0ULL);
    }
    else
    {
      __c_hi   = __cm >> 63;
      __c_lo   = static_cast<uint64_t>(__cm >> 63);
      __sticky = (__cm != 0);
    }
    __lo64                = __p_lo64 + __c_lo;
    const int64_t __carry = (__lo64 < __p_lo64) ? int64_t{1} : int64_t{0};
    __hi64                = __p + __c_hi + __carry;
  }
  else
  {
    if (__n < 64u)
    {
      __hi64   = __cm + (__p >> __n);
      __lo64   = (static_cast<uint64_t>(__p) << (64u - __n)) | (__p_lo64 >> __n);
      __sticky = (__p_lo64 << (64u - __n)) != 0ULL;
    }
    else if (__n < 128u)
    {
      const uint32_t __k = __n - 64u;
      __hi64             = __cm + (__p >> 63);
      __lo64             = static_cast<uint64_t>(__p >> __k);
      __sticky           = (__p_lo64 != 0ULL) || ((__k != 0u) && ((static_cast<uint64_t>(__p) << (64u - __k)) != 0ULL));
    }
    else
    {
      __hi64   = __cm + (__p >> 63);
      __lo64   = static_cast<uint64_t>(__p >> 63);
      __sticky = true;
    }
  }

  __fpbits64_unpacked __r{};
  if (__hi64 == 0 && __lo64 == 0ULL && !__sticky)
  {
    __r.sign     = __sign_ab & __sign_c;
    __r.exponent = static_cast<uint32_t>(-2037);
    __r.mantissa = 0ULL;
    return __r;
  }

  const bool __neg = (__hi64 < 0);
  uint64_t __u_hi  = static_cast<uint64_t>(__hi64);
  uint64_t __u_lo  = __lo64;
  if (__neg)
  {
    if (__sticky)
    {
      __u_hi = ~__u_hi;
      __u_lo = ~__u_lo;
    }
    else
    {
      __u_lo = 0ULL - __u_lo;
      __u_hi = ~__u_hi + ((__u_lo == 0ULL) ? 1ULL : 0ULL);
    }
  }

  uint64_t __mant{};
  int32_t __exp_out{};
  if (__u_hi != 0ULL)
  {
    const uint32_t __lz = static_cast<uint32_t>(::cuda::std::countl_zero(__u_hi));
    if constexpr (_Unpacked62)
    {
      if (__lz == 1u)
      {
        __mant    = (__u_hi >> 1) | static_cast<uint64_t>(((__u_hi & 1ULL) != 0ULL) || (__u_lo != 0ULL) || __sticky);
        __exp_out = __e_max + 1;
      }
      else
      {
        const uint32_t __sh = __lz - 2u;
        if (__sh == 0u)
        {
          __mant = __u_hi | static_cast<uint64_t>((__u_lo != 0ULL) || __sticky);
        }
        else
        {
          __mant = (__u_hi << __sh) | (__u_lo >> (64u - __sh))
                 | static_cast<uint64_t>(((__u_lo << __sh) != 0ULL) || __sticky);
        }
        __exp_out = __e_max - static_cast<int32_t>(__sh);
      }
    }
    else
    {
      const uint32_t __sh = __lz - 2u;
      if (__sh == 0u)
      {
        __mant = __u_hi | static_cast<uint64_t>((__u_lo != 0ULL) || __sticky);
      }
      else
      {
        __mant = (__u_hi << __sh) | (__u_lo >> (64u - __sh))
               | static_cast<uint64_t>(((__u_lo << __sh) != 0ULL) || __sticky);
      }
      __exp_out = __e_max - static_cast<int32_t>(__sh) + 1;
    }
  }
  else
  {
    const uint32_t __lz = static_cast<uint32_t>(::cuda::std::countl_zero(__u_lo));
    if (__lz < 2u)
    {
      const uint32_t __rsh = 2u - __lz;
      __mant = (__u_lo >> __rsh) | static_cast<uint64_t>(((__u_lo & ((1ULL << __rsh) - 1ULL)) != 0ULL) || __sticky);
    }
    else
    {
      __mant = (__u_lo << (__lz - 2u)) | static_cast<uint64_t>(__sticky);
    }
    __exp_out = __e_max - (_Unpacked62 ? 62 : 61) - static_cast<int32_t>(__lz);
  }

  __r.sign     = __neg ? (1u << 31) : 0u;
  __r.exponent = static_cast<uint32_t>(__exp_out);
  __r.mantissa = __mant;
  return __r;
} // __internal_fp64emu_fma_exact128_finite_dev

//! @brief Out-of-line finite near-tie fallback for unpacked high-accuracy FMA on device.
//!        Specials (NaN/Inf/a==0/b==0) are already dispatched to __internal_fp64emu_fma_unpacked_special_dev.
_CCCL_DEVICE_API _CCCL_NOINLINE inline __fpbits64_unpacked __internal_fp64emu_fma_unpacked_cold_dev(
  __fpbits64_unpacked __a, __fpbits64_unpacked __b, __fpbits64_unpacked __c) noexcept
{
  const int32_t __ea       = static_cast<int32_t>(__a.exponent);
  const int32_t __eb       = static_cast<int32_t>(__b.exponent);
  const int32_t __ec       = static_cast<int32_t>(__c.exponent);
  const uint32_t __sign_ab = __a.sign ^ __b.sign;
  const int64_t __am = (__sign_ab != 0u) ? -static_cast<int64_t>(__a.mantissa) : static_cast<int64_t>(__a.mantissa);
  const int64_t __bm = static_cast<int64_t>(__b.mantissa);
  const int64_t __cm = (__c.sign != 0u) ? -static_cast<int64_t>(__c.mantissa) : static_cast<int64_t>(__c.mantissa);
  return ::cuda::__internal_fp64emu_fma_exact128_finite_dev<true>(
    __am, __ea, __bm, __eb, __cm, __ec, __sign_ab, __c.sign);
} // __internal_fp64emu_fma_unpacked_cold_dev

//! @brief Single out-of-line cold fallback for packed FMA on device (specials, subnormals,
//!        overflow, cancellations, near-ties). Keeps hot-path register pressure low.
template <__fpemu_rounding _Rm>
_CCCL_DEVICE_API _CCCL_NOINLINE __fpbits64
__internal_fp64emu_fma_packed_cold_dev(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  const uint64_t __ux      = static_cast<uint64_t>(__x);
  const uint64_t __uy      = static_cast<uint64_t>(__y);
  const uint64_t __uz      = static_cast<uint64_t>(__z);
  int32_t __ea             = static_cast<int32_t>((__ux >> 52) & 0x7FFULL);
  int32_t __eb             = static_cast<int32_t>((__uy >> 52) & 0x7FFULL);
  int32_t __ec             = static_cast<int32_t>((__uz >> 52) & 0x7FFULL);
  const uint64_t __ma      = __ux & _CCCL_FPEMU_MANT_64;
  const uint64_t __mb      = __uy & _CCCL_FPEMU_MANT_64;
  const uint64_t __mc      = __uz & _CCCL_FPEMU_MANT_64;
  const uint32_t __sign_ab = static_cast<uint32_t>(((__ux ^ __uy) >> 32) & 0x80000000ULL);
  const uint32_t __sign_c  = static_cast<uint32_t>((__uz >> 32) & 0x80000000ULL);

  const bool __special_in = (__ea == 0x7FF) || (__eb == 0x7FF) || (__ec == 0x7FF) || ((__ea == 0) && (__ma == 0ULL))
                         || ((__eb == 0) && (__mb == 0ULL));
  if (__special_in)
  {
    const bool __nan_a  = (__ea == 0x7FF) && (__ma != 0ULL);
    const bool __nan_b  = (__eb == 0x7FF) && (__mb != 0ULL);
    const bool __nan_c  = (__ec == 0x7FF) && (__mc != 0ULL);
    const bool __inf_a  = (__ea == 0x7FF) && (__ma == 0ULL);
    const bool __inf_b  = (__eb == 0x7FF) && (__mb == 0ULL);
    const bool __inf_c  = (__ec == 0x7FF) && (__mc == 0ULL);
    const bool __zero_a = (__ea == 0) && (__ma == 0ULL);
    const bool __zero_b = (__eb == 0) && (__mb == 0ULL);
    const bool __zero_c = (__ec == 0) && (__mc == 0ULL);
    if (__nan_a || __nan_b || __nan_c || (__inf_a && __zero_b) || (__inf_b && __zero_a)
        || ((__inf_a || __inf_b) && __inf_c && (__sign_ab != __sign_c)))
    {
      return (__fpbits64) _CCCL_FPEMU_DEFNAN_64;
    }
    if (__inf_a || __inf_b)
    {
      return (__fpbits64) ((static_cast<uint64_t>(__sign_ab) << 32) | _CCCL_FPEMU_INF_64);
    }
    if (__inf_c)
    {
      return (__fpbits64) ((static_cast<uint64_t>(__sign_c) << 32) | _CCCL_FPEMU_INF_64);
    }
    if (__zero_c)
    {
      if constexpr (_Rm == __fpemu_rounding::rd)
      {
        return (__fpbits64) (static_cast<uint64_t>(__sign_ab | __sign_c) << 32);
      }
      return (__fpbits64) (static_cast<uint64_t>(__sign_ab & __sign_c) << 32);
    }
    return __z;
  }

  uint64_t __am_u{};
  uint64_t __bm_u{};
  uint64_t __cm_u{};
  if (__ea == 0)
  {
    const int __lz = ::cuda::std::countl_zero(__ma);
    __ea           = 12 - __lz;
    __am_u         = __ma << (__lz - 3);
  }
  else
  {
    __am_u = (__ma | _CCCL_FPEMU_HIDDEN_64) << 8;
  }
  if (__eb == 0)
  {
    const int __lz = ::cuda::std::countl_zero(__mb);
    __eb           = 12 - __lz;
    __bm_u         = __mb << (__lz - 3);
  }
  else
  {
    __bm_u = (__mb | _CCCL_FPEMU_HIDDEN_64) << 8;
  }
  if (__ec == 0)
  {
    if (__mc == 0ULL)
    {
      __cm_u = 0ULL;
    }
    else
    {
      const int __lz = ::cuda::std::countl_zero(__mc);
      __ec           = 12 - __lz;
      __cm_u         = __mc << (__lz - 3);
    }
  }
  else
  {
    __cm_u = (__mc | _CCCL_FPEMU_HIDDEN_64) << 8;
  }

  const int64_t __am = (__sign_ab != 0u) ? -static_cast<int64_t>(__am_u) : static_cast<int64_t>(__am_u);
  const int64_t __bm = static_cast<int64_t>(__bm_u);
  const int64_t __cm = (__sign_c != 0u) ? -static_cast<int64_t>(__cm_u) : static_cast<int64_t>(__cm_u);

  __fpbits64_unpacked __r =
    ::cuda::__internal_fp64emu_fma_exact128_finite_dev(__am, __ea, __bm, __eb, __cm, __ec, __sign_ab, __sign_c);
  if constexpr (_Rm == __fpemu_rounding::rd)
  {
    // Exact cancellation (a*b + c == 0 with opposite effective signs) must yield -0 under rd.
    if ((__r.mantissa == 0ULL) && (__sign_ab != __sign_c))
    {
      __r.sign = 1u << 31;
    }
  }
  return ::cuda::__internal_fp64emu_pack<_Rm>(__r);
} // __internal_fp64emu_fma_packed_cold_dev

#  ifdef _LIBCUDACXX_POP_MACRO_noinline
#    undef _LIBCUDACXX_POP_MACRO_noinline
#    pragma pop_macro("noinline")
#  endif // _LIBCUDACXX_POP_MACRO_noinline

#endif // _CCCL_CUDA_COMPILATION()

template <fpemu_accuracy _Acc = fpemu_accuracy::def>
_CCCL_TRIVIAL_HOST_DEVICE_API __fpbits64_unpacked
__internal_fp64emu_fma_unpacked(__fpbits64_unpacked __a, __fpbits64_unpacked __b, __fpbits64_unpacked __c) noexcept
{
  constexpr fpemu_accuracy __acc_forced = fpemu_accuracy::_CCCL_FPEMU_FMA_METHOD;
  constexpr fpemu_accuracy __acc_used   = (__acc_forced != fpemu_accuracy::unset) ? __acc_forced : _Acc;

  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    ({
      constexpr int32_t __inf_band = 0x00002000;
      const int32_t __ea           = static_cast<int32_t>(__a.exponent);
      const int32_t __eb           = static_cast<int32_t>(__b.exponent);
      const int32_t __ec           = static_cast<int32_t>(__c.exponent);
      if (_CCCL_BUILTIN_EXPECT((__ea >= __inf_band) || (__eb >= __inf_band) || (__ec >= __inf_band)
                                 || (__a.mantissa == 0ULL) || (__b.mantissa == 0ULL),
                               0))
      {
        return ::cuda::__internal_fp64emu_fma_unpacked_special_dev(__a, __b, __c);
      }

      const uint32_t __sign_ab = __a.sign ^ __b.sign;
      const int64_t __am = (__sign_ab != 0u) ? -static_cast<int64_t>(__a.mantissa) : static_cast<int64_t>(__a.mantissa);
      const int64_t __bm = static_cast<int64_t>(__b.mantissa);
      const int64_t __cm = (__c.sign != 0u) ? -static_cast<int64_t>(__c.mantissa) : static_cast<int64_t>(__c.mantissa);

      const __fp64emu_fma96_res __res = ::cuda::__internal_fp64emu_fma96_dev<true>(__am, __ea, __bm, __eb, __cm, __ec);

      if (_CCCL_BUILTIN_EXPECT(__res.__amt >= 21u, 0))
      {
        // Deep cancellation (!swap && 1 <= n <= 4): {sum, frac2, plow} is bit-for-bit exact.
        return ::cuda::__internal_fp64emu_fma_norm_cancel_dev(
          __res.__sum, __res.__frac2, __res.__plow, __res.__e_max, __sign_ab & __c.sign);
      }

      if constexpr (__acc_used == fpemu_accuracy::high)
      {
        // __guard[11..0] holds the 12 fractional bits immediately below bit 0 of __m for all
        // 1 <= amt <= 20. Outside +-1 of 0 (0xFFF, 0x000, 0x001), the discarded tail below bit 0
        // is strictly in (0, 1): sticky bit 0 is guaranteed 1 and ~__m is exact floor(|true|) for
        // negative sums. When c dominates with n >= 64, c has zero bits below bit 0 and nonzero
        // a*b has |a*b| < 2^-4 below bit 0, so the sum is strictly inexact.
        const bool __known_inexact = __res.__swap && (__res.__n >= 64u);
        const bool __ambiguous     = !__known_inexact && (((__res.__guard + 1u) & 0x00000FFEu) == 0u);
        if (_CCCL_BUILTIN_EXPECT(__ambiguous, 0))
        {
          return ::cuda::__internal_fp64emu_fma_unpacked_cold_dev(__a, __b, __c);
        }
      }

      __fpbits64_unpacked __r{};
      __r.sign     = __res.__neg ? (1u << 31) : 0u;
      __r.exponent = static_cast<uint32_t>(__res.__exp);
      __r.mantissa = (__res.__neg ? ~__res.__m : __res.__m) | 1ULL;
      return __r;
    }),
    ({ return ::cuda::__internal_fp64emu_fma_unpacked_host<__acc_used>(__a, __b, __c); }))
} // __internal_fp64emu_fma_unpacked

template <__fpemu_rounding _Rm = __fpemu_rounding::def, fpemu_accuracy _Acc = fpemu_accuracy::def>
_CCCL_TRIVIAL_HOST_DEVICE_API __fpbits64 __internal_fp64emu_fma(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  // Forced parameters for the fused multiply-add operation
  constexpr fpemu_accuracy __acc_forced = fpemu_accuracy::_CCCL_FPEMU_FMA_METHOD;
  constexpr fpemu_accuracy __acc_used   = (__acc_forced != fpemu_accuracy::unset) ? __acc_forced : _Acc;

  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    ({
      const uint64_t __ux = static_cast<uint64_t>(__x);
      const uint64_t __uy = static_cast<uint64_t>(__y);
      const uint64_t __uz = static_cast<uint64_t>(__z);
      const int32_t __ea  = static_cast<int32_t>((__ux >> 52) & 0x7FFULL);
      const int32_t __eb  = static_cast<int32_t>((__uy >> 52) & 0x7FFULL);
      const int32_t __ec  = static_cast<int32_t>((__uz >> 52) & 0x7FFULL);
      const bool __c_zero = ((__uz << 1) == 0ULL);
      const bool __normal = (static_cast<uint32_t>(__ea - 1) < 2046u) && (static_cast<uint32_t>(__eb - 1) < 2046u)
                         && (__c_zero || (static_cast<uint32_t>(__ec - 1) < 2046u));
      if (_CCCL_BUILTIN_EXPECT(__normal, 1))
      {
        const uint64_t __am_u = ((__ux & _CCCL_FPEMU_MANT_64) | _CCCL_FPEMU_HIDDEN_64) << 8;
        const uint64_t __bm_u = ((__uy & _CCCL_FPEMU_MANT_64) | _CCCL_FPEMU_HIDDEN_64) << 8;
        const uint64_t __cm_u = __c_zero ? 0ULL : (((__uz & _CCCL_FPEMU_MANT_64) | _CCCL_FPEMU_HIDDEN_64) << 8);
        const bool __neg_ab   = ((__ux ^ __uy) >> 63) != 0ULL;
        const bool __neg_c    = (__uz >> 63) != 0ULL;
        const int64_t __am    = __neg_ab ? -static_cast<int64_t>(__am_u) : static_cast<int64_t>(__am_u);
        const int64_t __bm    = static_cast<int64_t>(__bm_u);
        const int64_t __cm    = __neg_c ? -static_cast<int64_t>(__cm_u) : static_cast<int64_t>(__cm_u);

        const __fp64emu_fma96_res __res = ::cuda::__internal_fp64emu_fma96_dev(__am, __ea, __bm, __eb, __cm, __ec);

        if (_CCCL_BUILTIN_EXPECT(__res.__amt >= 21u, 0))
        {
          // Deep cancellation (!swap && 2 <= n <= 6): normalize exact {sum, frac2, plow} out-of-line.
          const uint32_t __sign_ab   = __neg_ab ? (1u << 31) : 0u;
          const uint32_t __sign_c    = __neg_c ? (1u << 31) : 0u;
          const uint32_t __zero_sign = (_Rm == __fpemu_rounding::rd) ? (__sign_ab | __sign_c) : (__sign_ab & __sign_c);
          return ::cuda::__internal_fp64emu_fma_norm_cancel_packed_dev<_Rm>(
            __res.__sum, __res.__frac2, __res.__plow, __res.__e_max, __zero_sign);
        }

        bool __cold = (static_cast<uint32_t>(__res.__exp - 1) >= 2045u);
        if constexpr (__acc_used == fpemu_accuracy::high)
        {
          if constexpr (_Rm == __fpemu_rounding::rn)
          {
            __cold = __cold || ((((__res.__guard + 1u) ^ 0x00100000u) & 0x001FFFFEu) == 0u);
          }
          else
          {
            const bool __known_inexact = __res.__swap && (__res.__n >= 64u);
            const bool __ambiguous     = __known_inexact ? ((((__res.__guard + 1u) ^ 0x00100000u) & 0x001FFFFEu) == 0u)
                                                         : (((__res.__guard + 1u) & 0x000FFFFEu) == 0u);
            __cold                     = __cold || __ambiguous;
          }
        }
        if (_CCCL_BUILTIN_EXPECT(!__cold, 1))
        {
          const uint64_t __mag = __res.__neg ? ~__res.__m : __res.__m;
          uint64_t __q         = __mag >> 9;
          if constexpr (_Rm == __fpemu_rounding::rn)
          {
            __q += (__mag >> 8) & 1ULL;
          }
          else if constexpr (_Rm == __fpemu_rounding::ru)
          {
            __q += (!__res.__neg) ? 1ULL : 0ULL;
          }
          else if constexpr (_Rm == __fpemu_rounding::rd)
          {
            __q += __res.__neg ? 1ULL : 0ULL;
          }
          const uint64_t __sign_bit = __res.__neg ? _CCCL_FPEMU_SIGN_64 : 0ULL;
          return (
            __fpbits64) (__sign_bit + (static_cast<uint64_t>(static_cast<uint32_t>(__res.__exp - 1)) << 52) + __q);
        }
      }
      return ::cuda::__internal_fp64emu_fma_packed_cold_dev<_Rm>(__x, __y, __z);
    }),
    ({
      // FMA = pack(fma_unpacked(unpack(x), unpack(y), unpack(z))). The fma_unpacked
      // core selects accurate/def/fast internally; the universal full-range
      // unpack/pack are the shared prologue/epilogue (def/fast are full-range here).
      __fpbits64_unpacked __a = ::cuda::__internal_fp64emu_unpack(__x);
      __fpbits64_unpacked __b = ::cuda::__internal_fp64emu_unpack(__y);
      __fpbits64_unpacked __c = ::cuda::__internal_fp64emu_unpack(__z);
      __fpbits64_unpacked __r = ::cuda::__internal_fp64emu_fma_unpacked_host<__acc_used>(__a, __b, __c);
      __fpbits64 __result     = ::cuda::__internal_fp64emu_pack<_Rm>(__r);

      if constexpr (_Rm == __fpemu_rounding::rd)
      {
        // Exact cancellation (a*b + c == 0 with opposite effective signs)
        // must yield -0 under round-toward-negative. The rounding-independent
        // core packs an exact zero to +0 (r.mantissa == 0), which maps to -0
        // here. A nonzero result, including a subnormal one such as 2^-1042,
        // keeps its value.
        const bool __opposite_signs = ((__a.sign ^ __b.sign) != __c.sign);
        const bool __exact_zero     = (__r.mantissa == 0) && ((__result << 1) == 0);
        if (__opposite_signs && __exact_zero)
        {
          __fpbits64_unpacked __zneg{};
          __zneg.sign     = 1U << 31;
          __zneg.exponent = 0;
          __zneg.mantissa = 0;
          __result        = ::cuda::__internal_fp64emu_pack<_Rm>(__zneg);
        }
      }
      return __result;
    }))
} // __internal_fp64emu_fma

// ============================================================================
// Builtin declarations/implementations for FMA operations
// ============================================================================
#ifdef _CCCL_FPEMU_INLINE
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::rn, fpemu_accuracy::high>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_rz(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::rz, fpemu_accuracy::high>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_ru(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::ru, fpemu_accuracy::high>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_rd(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::rd, fpemu_accuracy::high>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_fma_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::rn, fpemu_accuracy::high>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::rn, fpemu_accuracy::mid>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_rz(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::rz, fpemu_accuracy::mid>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_ru(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::ru, fpemu_accuracy::mid>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_rd(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::rd, fpemu_accuracy::mid>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::rn, fpemu_accuracy::low>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_rz(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::rz, fpemu_accuracy::low>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_ru(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::ru, fpemu_accuracy::low>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_rd(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma<__fpemu_rounding::rd, fpemu_accuracy::low>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_fma(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma_unpacked<fpemu_accuracy::high>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_high_fma(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma_unpacked<fpemu_accuracy::high>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_mid_fma(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma_unpacked<fpemu_accuracy::mid>(__x, __y, __z);
}
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_low_fma(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept
{
  return ::cuda::__internal_fp64emu_fma_unpacked<fpemu_accuracy::low>(__x, __y, __z);
}
#else
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_rn(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_rz(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_ru(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_rd(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_fma_rn(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_rn(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_rz(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_ru(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_rd(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_rn(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_rz(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_ru(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_rd(__fpbits64 x, __fpbits64 y, __fpbits64 z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_fma(__fpbits64_unpacked x, __fpbits64_unpacked y, __fpbits64_unpacked z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_high_fma(__fpbits64_unpacked x, __fpbits64_unpacked y, __fpbits64_unpacked z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_mid_fma(__fpbits64_unpacked x, __fpbits64_unpacked y, __fpbits64_unpacked z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_low_fma(__fpbits64_unpacked x, __fpbits64_unpacked y, __fpbits64_unpacked z) noexcept;
#endif // _CCCL_FPEMU_INLINE
_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>
#endif // _CUDA___FP_FPEMU_IMPL_FMA_H

#if defined(_CCCL_FPEMU_API_CLASSES_DEFINED) && !defined(_CCCL_FPEMU_FMA_API_MERGED)
#define _CCCL_FPEMU_FMA_API_MERGED
#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
// ============================================================================
// API (merged from fp64emu_fma_api.hpp)
// ============================================================================
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc>
fma(const fpemu<double, _Acc>& __x, const fpemu<double, _Acc>& __y, const fpemu<double, _Acc>& __z) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_high_fma_rn(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_low_fma_rn(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_mid_fma_rn(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc>
__fma_rn(const fpemu<double, _Acc>& __x, const fpemu<double, _Acc>& __y, const fpemu<double, _Acc>& __z) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_high_fma_rn(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_low_fma_rn(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_mid_fma_rn(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc>
__fma_rz(const fpemu<double, _Acc>& __x, const fpemu<double, _Acc>& __y, const fpemu<double, _Acc>& __z) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_fma_rz(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else if constexpr (_Acc == fpemu_accuracy::mid)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_mid_fma_rz(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_low_fma_rz(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_fma_rz(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc>
__fma_ru(const fpemu<double, _Acc>& __x, const fpemu<double, _Acc>& __y, const fpemu<double, _Acc>& __z) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_fma_ru(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else if constexpr (_Acc == fpemu_accuracy::mid)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_mid_fma_ru(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_low_fma_ru(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_fma_ru(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu<double, _Acc>
__fma_rd(const fpemu<double, _Acc>& __x, const fpemu<double, _Acc>& __y, const fpemu<double, _Acc>& __z) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_fma_rd(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else if constexpr (_Acc == fpemu_accuracy::mid)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_mid_fma_rd(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_low_fma_rd(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu<double, _Acc>>(::cuda::__fp64emu_fma_rd(
      ::cuda::std::bit_cast<__fpbits64>(__x),
      ::cuda::std::bit_cast<__fpbits64>(__y),
      ::cuda::std::bit_cast<__fpbits64>(__z)));
  }
}

template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu_unpacked<double, _Acc>
fma(const fpemu_unpacked<double, _Acc>& __x,
    const fpemu_unpacked<double, _Acc>& __y,
    const fpemu_unpacked<double, _Acc>& __z) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(::cuda::__fp64emu_unpacked_high_fma(
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__x),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__y),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__z)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(::cuda::__fp64emu_unpacked_low_fma(
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__x),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__y),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__z)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(::cuda::__fp64emu_unpacked_mid_fma(
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__x),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__y),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__z)));
  }
}
template <fpemu_accuracy _Acc>
_CCCL_HOST_DEVICE_API fpemu_unpacked<double, _Acc>
__fma_rn(const fpemu_unpacked<double, _Acc>& __x,
         const fpemu_unpacked<double, _Acc>& __y,
         const fpemu_unpacked<double, _Acc>& __z) noexcept
{
  if constexpr (_Acc == fpemu_accuracy::high)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(::cuda::__fp64emu_unpacked_high_fma(
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__x),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__y),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__z)));
  }
  else if constexpr (_Acc == fpemu_accuracy::low)
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(::cuda::__fp64emu_unpacked_low_fma(
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__x),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__y),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__z)));
  }
  else
  {
    return ::cuda::std::bit_cast<fpemu_unpacked<double, _Acc>>(::cuda::__fp64emu_unpacked_mid_fma(
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__x),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__y),
      ::cuda::std::bit_cast<__fpbits64_unpacked>(__z)));
  }
}

// Mixed-operand promoters (relocated from the class body; formerly hidden
// friends). Enabled only when at least one operand is an fpemu and at least
// one is a built-in arithmetic type: both operands are promoted to the fpemu
// type and the exact-match core above is called. Pure fpemu/fpemu calls bind
// to the cores directly; pure arithmetic calls are left to the language.

_CCCL_TEMPLATE(class _T1, class _T2, class _T3)
_CCCL_REQUIRES(__fpemu_mixed_v<_T1, _T2, _T3>)
_CCCL_HOST_DEVICE_API __fpemu_pick_t<_T1, _T2, _T3> fma(const _T1& __x, const _T2& __y, const _T3& __z) noexcept
{
  using _Fp = __fpemu_pick_t<_T1, _T2, _T3>;
  return fma(_Fp(__x), _Fp(__y), _Fp(__z));
}

_CCCL_TEMPLATE(class _T1, class _T2, class _T3)
_CCCL_REQUIRES(__fpemu_mixed_v<_T1, _T2, _T3>)
_CCCL_HOST_DEVICE_API __fpemu_pick_t<_T1, _T2, _T3> __fma_rn(const _T1& __x, const _T2& __y, const _T3& __z) noexcept
{
  using _Fp = __fpemu_pick_t<_T1, _T2, _T3>;
  return __fma_rn(_Fp(__x), _Fp(__y), _Fp(__z));
}

_CCCL_TEMPLATE(class _T1, class _T2, class _T3)
_CCCL_REQUIRES(__fpemu_mixed_v<_T1, _T2, _T3>)
_CCCL_HOST_DEVICE_API __fpemu_pick_t<_T1, _T2, _T3> __fma_rz(const _T1& __x, const _T2& __y, const _T3& __z) noexcept
{
  using _Fp = __fpemu_pick_t<_T1, _T2, _T3>;
  return __fma_rz(_Fp(__x), _Fp(__y), _Fp(__z));
}

_CCCL_TEMPLATE(class _T1, class _T2, class _T3)
_CCCL_REQUIRES(__fpemu_mixed_v<_T1, _T2, _T3>)
_CCCL_HOST_DEVICE_API __fpemu_pick_t<_T1, _T2, _T3> __fma_ru(const _T1& __x, const _T2& __y, const _T3& __z) noexcept
{
  using _Fp = __fpemu_pick_t<_T1, _T2, _T3>;
  return __fma_ru(_Fp(__x), _Fp(__y), _Fp(__z));
}

_CCCL_TEMPLATE(class _T1, class _T2, class _T3)
_CCCL_REQUIRES(__fpemu_mixed_v<_T1, _T2, _T3>)
_CCCL_HOST_DEVICE_API __fpemu_pick_t<_T1, _T2, _T3> __fma_rd(const _T1& __x, const _T2& __y, const _T3& __z) noexcept
{
  using _Fp = __fpemu_pick_t<_T1, _T2, _T3>;
  return __fma_rd(_Fp(__x), _Fp(__y), _Fp(__z));
}
_CCCL_END_NAMESPACE_CUDA

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// Overloads of fma for the emulated double types so the standard spelling
// cuda::std::fma selects the emulated implementation. A qualified cuda::std::fma
// call suppresses ADL, so without these it would silently narrow fpemu -> double
// (via the implicit conversion) and compute a native-double fma. These forward to
// cuda::fma, which unqualified/ADL calls already resolve to. The
// exact-type overloads cover pure fpemu/fpemu/fpemu calls (which __fpemu_mixed_v
// excludes), while the constrained overload handles mixed fpemu + arithmetic.
template <::cuda::fpemu_accuracy _Acc>
[[nodiscard]] _CCCL_HOST_DEVICE_API ::cuda::fpemu<double, _Acc>
fma(const ::cuda::fpemu<double, _Acc>& __x,
    const ::cuda::fpemu<double, _Acc>& __y,
    const ::cuda::fpemu<double, _Acc>& __z) noexcept
{
  return ::cuda::fma(__x, __y, __z);
}
template <::cuda::fpemu_accuracy _Acc>
[[nodiscard]] _CCCL_HOST_DEVICE_API ::cuda::fpemu_unpacked<double, _Acc>
fma(const ::cuda::fpemu_unpacked<double, _Acc>& __x,
    const ::cuda::fpemu_unpacked<double, _Acc>& __y,
    const ::cuda::fpemu_unpacked<double, _Acc>& __z) noexcept
{
  return ::cuda::fma(__x, __y, __z);
}
_CCCL_TEMPLATE(class _T1, class _T2, class _T3)
_CCCL_REQUIRES(::cuda::__fpemu_mixed_v<_T1, _T2, _T3>)
[[nodiscard]] _CCCL_HOST_DEVICE_API ::cuda::__fpemu_pick_t<_T1, _T2, _T3>
fma(const _T1& __x, const _T2& __y, const _T3& __z) noexcept
{
  return ::cuda::fma(__x, __y, __z);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>
#endif // _CCCL_FPEMU_FMA_API_MERGED
