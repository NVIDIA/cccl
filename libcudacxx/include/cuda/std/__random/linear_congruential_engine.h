//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANDOM_LINEAR_CONGRUENTIAL_ENGINE_H
#define _CUDA_STD___RANDOM_LINEAR_CONGRUENTIAL_ENGINE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__host_stdlib/iosfwd>
#include <cuda/std/__random/is_seed_sequence.h>
#include <cuda/std/__random/is_valid.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/make_nbit_int.h>
#include <cuda/std/climits>
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

// <windows.h> defines `min` and `max` as function-like macros.
#if _CCCL_OS(WINDOWS) && defined(min)
#  pragma push_macro("min")
#  undef min
#  define _LIBCUDACXX_POP_MACRO_min
#endif // _CCCL_OS(WINDOWS) && defined(min)
#if _CCCL_OS(WINDOWS) && defined(max)
#  pragma push_macro("max")
#  undef max
#  define _LIBCUDACXX_POP_MACRO_max
#endif // _CCCL_OS(WINDOWS) && defined(max)

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// (__a + __b) mod _Mp for __a, __b < _Mp. _Mp == 0 means 2^64: the sum wraps.
template <uint64_t _Mp>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint64_t __lce_addmod(uint64_t __a, uint64_t __b) noexcept
{
  if constexpr (_Mp == 0)
  {
    return __a + __b;
  }
  else
  {
    return (__a >= _Mp - __b) ? __a - (_Mp - __b) : __a + __b;
  }
}

struct __lce_u128
{
  uint64_t __hi;
  uint64_t __lo;
};

// The full 128-bit product of two 64-bit values.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __lce_u128 __lce_mul128(uint64_t __a, uint64_t __b) noexcept
{
#if _CCCL_HAS_INT128()
  using _Up     = __make_nbit_uint_t<128>;
  const _Up __p = static_cast<_Up>(__a) * __b;
  return {static_cast<uint64_t>(__p >> 64), static_cast<uint64_t>(__p)};
#else // ^^^ _CCCL_HAS_INT128() ^^^ / vvv !_CCCL_HAS_INT128() vvv
  constexpr uint64_t __mask = 0xFFFFFFFFull;
  const uint64_t __p00      = (__a & __mask) * (__b & __mask);
  const uint64_t __p01      = (__a & __mask) * (__b >> 32);
  const uint64_t __p10      = (__a >> 32) * (__b & __mask);
  const uint64_t __p11      = (__a >> 32) * (__b >> 32);
  const uint64_t __mid      = (__p00 >> 32) + (__p01 & __mask) + (__p10 & __mask);
  return {__p11 + (__p01 >> 32) + (__p10 >> 32) + (__mid >> 32), (__mid << 32) | (__p00 & __mask)};
#endif // !_CCCL_HAS_INT128()
}

// Number of leading zero bits of a non-zero value, at compile time.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint32_t __lce_clz64(uint64_t __x) noexcept
{
  uint32_t __n = 0;
  for (; (__x >> 63) == 0; __x <<= 1)
  {
    ++__n;
  }
  return __n;
}

// floor((2^128 - 1) / __d) - 2^64 for __d >= 2^63, the reciprocal of Moeller and Granlund, "Improved division by
// invariant integers", by restoring division of (~__d, 2^64 - 1) by __d.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint64_t __lce_reciprocal(uint64_t __d) noexcept
{
  uint64_t __r = ~__d;
  uint64_t __q = 0;
  for (int __i = 0; __i < 64; ++__i)
  {
    const bool __carry = (__r >> 63) != 0;
    __r                = (__r << 1) | 1;
    __q <<= 1;
    if (__carry || __r >= __d)
    {
      __r -= __d;
      __q |= 1;
    }
  }
  return __q;
}

// (__hi * 2^64 + __lo) mod _Mp for __hi < _Mp, with a reciprocal computed at compile time (algorithm 4 of the paper
// above, which needs only the remainder). No 128-bit division, so it also serves device code and compilers without
// __int128.
template <uint64_t _Mp>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint64_t __lce_mod128(uint64_t __hi, uint64_t __lo) noexcept
{
  constexpr uint32_t __s = ::cuda::std::__lce_clz64(_Mp);
  constexpr uint64_t __d = _Mp << __s; // normalized divisor
  constexpr uint64_t __v = ::cuda::std::__lce_reciprocal(__d);

  uint64_t __u1 = __hi;
  uint64_t __u0 = __lo;
  if constexpr (__s != 0)
  {
    __u1 = (__hi << __s) | (__lo >> (64 - __s));
    __u0 = __lo << __s;
  }
  const __lce_u128 __q = ::cuda::std::__lce_mul128(__v, __u1);
  const uint64_t __q0  = __q.__lo + __u0;
  const uint64_t __q1  = __q.__hi + __u1 + (__q0 < __u0) + 1;
  uint64_t __r         = __u0 - (__q1 * __d);
  if (__r > __q0)
  {
    __r += __d;
  }
  if (__r >= __d)
  {
    __r -= __d;
  }
  return __r >> __s;
}

// (__a * __b) mod _Mp for __a, __b < _Mp, without overflow. _Mp == 0 means 2^64: the product wraps.
template <uint64_t _Mp>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr uint64_t __lce_mulmod(uint64_t __a, uint64_t __b) noexcept
{
  if constexpr (_Mp == 0)
  {
    return __a * __b;
  }
  else if constexpr ((_Mp & (_Mp - 1)) == 0)
  {
    return (__a * __b) & (_Mp - 1);
  }
  else if constexpr (_Mp <= (uint64_t{1} << 32))
  {
    return (__a * __b) % _Mp;
  }
  else
  {
    const __lce_u128 __p = ::cuda::std::__lce_mul128(__a, __b);
    return ::cuda::std::__lce_mod128<_Mp>(__p.__hi, __p.__lo);
  }
}

template <uint64_t _Ap,
          uint64_t _Cp,
          uint64_t _Mp,
          uint64_t _MpMax,
          bool _MightOverflow = (_Ap != 0 && _Mp != 0 && _Mp - 1 > (_MpMax - _Cp) / _Ap),
          bool _OverflowOk    = (_Mp & (_Mp - 1)) == 0, // m = 2^n, or m = 0 (2^w)
          bool _SchrageOk     = (_Ap != 0 && _Mp != 0 && _Mp % _Ap <= _Mp / _Ap)> // r <= q
struct __lce_alg_picker
{
  static_assert(_Ap != 0 || _Mp != 0 || !_MightOverflow || _OverflowOk || _SchrageOk,
                "The current values of a, c, and m cannot generate a number "
                "within bounds of linear_congruential_engine.");

  static constexpr const bool __use_schrage    = _MightOverflow && !_OverflowOk && _SchrageOk;
  static constexpr const bool __might_overflow = _MightOverflow;
  static constexpr const bool __overflow_ok    = _OverflowOk;
};

template <uint64_t _Ap,
          uint64_t _Cp,
          uint64_t _Mp,
          uint64_t _MpMax,
          bool _UseSchrage = __lce_alg_picker<_Ap, _Cp, _Mp, _MpMax>::__use_schrage>
struct __lce_ta;

// 64

template <uint64_t _Ap, uint64_t _Cp, uint64_t _Mp>
struct __lce_ta<_Ap, _Cp, _Mp, ~uint64_t{0}, true>
{
  using result_type = uint64_t;
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type next(result_type __x) noexcept
  {
    // Schrage's algorithm
    constexpr result_type __q = _Mp / _Ap;
    constexpr result_type __r = _Mp % _Ap;
    const result_type __t0    = _Ap * (__x % __q);
    const result_type __t1    = __r * (__x / __q);
    __x                       = __t0 + (static_cast<result_type>(__t0 < __t1) * _Mp) - __t1;
    __x += _Cp - (static_cast<result_type>(__x >= _Mp - _Cp) * _Mp);
    return __x;
  }
};

template <uint64_t _Ap, uint64_t _Mp>
struct __lce_ta<_Ap, 0, _Mp, ~uint64_t{0}, true>
{
  using result_type = uint64_t;
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type next(result_type __x) noexcept
  {
    // Schrage's algorithm
    constexpr result_type __q = _Mp / _Ap;
    constexpr result_type __r = _Mp % _Ap;
    const result_type __t0    = _Ap * (__x % __q);
    const result_type __t1    = __r * (__x / __q);
    __x                       = __t0 + (static_cast<result_type>(__t0 < __t1) * _Mp) - __t1;
    return __x;
  }
};

template <uint64_t _Ap, uint64_t _Cp, uint64_t _Mp>
struct __lce_ta<_Ap, _Cp, _Mp, ~uint64_t{0}, false>
{
  using result_type = uint64_t;
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type next(result_type __x) noexcept
  {
    using _Picker = __lce_alg_picker<_Ap, _Cp, _Mp, ~uint64_t{0}>;
    if constexpr (_Picker::__might_overflow && !_Picker::__overflow_ok)
    {
      // a * x + c does not fit and Schrage's algorithm does not apply
      return ::cuda::std::__lce_addmod<_Mp>(::cuda::std::__lce_mulmod<_Mp>(_Ap, __x), _Cp);
    }
    else
    {
      return ((_Ap * __x) + _Cp) % _Mp;
    }
  }
};

template <uint64_t _Ap, uint64_t _Cp>
struct __lce_ta<_Ap, _Cp, 0, ~uint64_t{0}, false>
{
  using result_type = uint64_t;
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type next(result_type __x) noexcept
  {
    return (_Ap * __x) + _Cp;
  }
};

// 32

template <uint64_t _Ap, uint64_t _Cp, uint64_t _Mp>
struct __lce_ta<_Ap, _Cp, _Mp, ~uint32_t{0}, true>
{
  using result_type = uint32_t;
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type next(result_type __x) noexcept
  {
    constexpr auto __a = static_cast<result_type>(_Ap);
    constexpr auto __c = static_cast<result_type>(_Cp);
    constexpr auto __m = static_cast<result_type>(_Mp);
    // Schrage's algorithm
    constexpr result_type __q = __m / __a;
    constexpr result_type __r = __m % __a;
    const result_type __t0    = __a * (__x % __q);
    const result_type __t1    = __r * (__x / __q);
    __x                       = __t0 + (static_cast<result_type>(__t0 < __t1) * __m) - __t1;
    __x += __c - (static_cast<result_type>(__x >= __m - __c) * __m);
    return __x;
  }
};

template <uint64_t _Ap, uint64_t _Mp>
struct __lce_ta<_Ap, 0, _Mp, ~uint32_t{0}, true>
{
  using result_type = uint32_t;
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type next(result_type __x) noexcept
  {
    constexpr result_type __a = static_cast<result_type>(_Ap);
    constexpr result_type __m = static_cast<result_type>(_Mp);
    // Schrage's algorithm
    constexpr result_type __q = __m / __a;
    constexpr result_type __r = __m % __a;
    const result_type __t0    = __a * (__x % __q);
    const result_type __t1    = __r * (__x / __q);
    __x                       = __t0 + (static_cast<result_type>(__t0 < __t1) * __m) - __t1;
    return __x;
  }
};

template <uint64_t _Ap, uint64_t _Cp, uint64_t _Mp>
struct __lce_ta<_Ap, _Cp, _Mp, ~uint32_t{0}, false>
{
  using result_type = uint32_t;
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type next(result_type __x) noexcept
  {
    // a, x < 2^32, so a * x + c fits in 64 bits
    return static_cast<result_type>(((_Ap * uint64_t{__x}) + _Cp) % _Mp);
  }
};

template <uint64_t _Ap, uint64_t _Cp>
struct __lce_ta<_Ap, _Cp, 0, ~uint32_t{0}, false>
{
  using result_type = uint32_t;
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type next(result_type __x) noexcept
  {
    constexpr result_type __a = static_cast<result_type>(_Ap);
    constexpr result_type __c = static_cast<result_type>(_Cp);
    return (__a * __x) + __c;
  }
};

// 16

template <uint64_t _Ap, uint64_t _Cp, uint64_t _Mp, bool _UseSchrage>
struct __lce_ta<_Ap, _Cp, _Mp, static_cast<uint16_t>(~0), _UseSchrage>
{
  using result_type = uint16_t;
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type next(result_type __x) noexcept
  {
    return static_cast<result_type>(__lce_ta<_Ap, _Cp, _Mp, ~uint32_t{0}>::next(__x));
  }
};

// 8

template <uint64_t _Ap, uint64_t _Cp, uint64_t _Mp, bool _UseSchrage>
struct __lce_ta<_Ap, _Cp, _Mp, static_cast<uint8_t>(~0), _UseSchrage>
{
  using result_type = uint8_t;
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type next(result_type __x) noexcept
  {
    return static_cast<result_type>(__lce_ta<_Ap, _Cp, _Mp, ~uint32_t{0}>::next(__x));
  }
};

template <class _UIntType, _UIntType _Av, _UIntType _Cv, _UIntType _Mv>
class _CCCL_TYPE_VISIBILITY_DEFAULT linear_congruential_engine;

template <class _UIntType, _UIntType _Av, _UIntType _Cv, _UIntType _Mv>
class _CCCL_TYPE_VISIBILITY_DEFAULT linear_congruential_engine
{
public:
  // types
  using result_type = _UIntType;

private:
  result_type __x_{};

  static constexpr result_type _Mp = static_cast<result_type>(~0); // NOLINT(bugprone-misplaced-widening-cast)

  static_assert(_Mv == 0 || _Av < _Mv, "linear_congruential_engine invalid parameters");
  static_assert(_Mv == 0 || _Cv < _Mv, "linear_congruential_engine invalid parameters");
  static_assert(__cccl_random_is_valid_uinttype<_UIntType>,
                "linear_congruential_engine: UIntType must be a supported unsigned integer type");

public:
  static constexpr const result_type _Min = _Cv == 0u ? 1u : 0u;
  static constexpr const result_type _Max = static_cast<result_type>(_Mv - _UIntType(1u));
  static_assert(_Min < _Max, "linear_congruential_engine invalid parameters");

  // engine characteristics
  static constexpr const result_type multiplier = _Av;
  static constexpr const result_type increment  = _Cv;
  static constexpr const result_type modulus    = _Mv;
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type min() noexcept
  {
    return _Min;
  }
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type max() noexcept
  {
    return _Max;
  }
  static constexpr const result_type default_seed = 1u;

  // constructors and seeding functions
  _CCCL_HOST_DEVICE_API constexpr linear_congruential_engine() noexcept
      : linear_congruential_engine(default_seed)
  {}
  _CCCL_HOST_DEVICE_API explicit constexpr linear_congruential_engine(result_type __s) noexcept
  {
    seed(__s);
  }

  template <class _Sseq, enable_if_t<__is_seed_sequence<_Sseq, linear_congruential_engine>, int> = 0>
  _CCCL_HOST_DEVICE_API explicit constexpr linear_congruential_engine(_Sseq& __q) noexcept
  {
    seed(__q);
  }
  _CCCL_HOST_DEVICE_API constexpr void seed(result_type __s = default_seed) noexcept
  {
    seed(bool_constant<_Mv == 0>(), bool_constant<_Cv == 0>(), __s);
  }
  template <class _Sseq, enable_if_t<__is_seed_sequence<_Sseq, linear_congruential_engine>, int> = 0>
  _CCCL_HOST_DEVICE_API constexpr void seed(_Sseq& __q) noexcept
  {
    __seed(__q,
           integral_constant<uint32_t,
                             1 + (_Mv == 0 ? ((sizeof(result_type) * CHAR_BIT) - 1) / 32 : (_Mv > 0x100000000ull))>());
  }

  // generating functions
  _CCCL_HOST_DEVICE_API constexpr result_type operator()() noexcept
  {
    return __x_ = static_cast<result_type>(__lce_ta<_Av, _Cv, _Mv, _Mp>::next(__x_));
  }

  _CCCL_HOST_DEVICE_API constexpr void discard(uint64_t __z) noexcept
  {
    // z steps of x -> a * x + c are x -> A * x + C, with A and C built by binary powering. All arithmetic is mod m
    // (mod 2^64 when m == 0, which is exact mod 2^w once truncated to result_type).
    constexpr uint64_t __m               = static_cast<uint64_t>(modulus);
    uint64_t __acc_mult                  = 1;
    [[maybe_unused]] uint64_t __acc_plus = 0;
    uint64_t __cur_mult                  = multiplier;
    [[maybe_unused]] uint64_t __cur_plus = increment;
    while (__z > 0)
    {
      if (__z & 1)
      {
        __acc_mult = ::cuda::std::__lce_mulmod<__m>(__acc_mult, __cur_mult);
        if constexpr (increment != 0)
        {
          __acc_plus =
            ::cuda::std::__lce_addmod<__m>(::cuda::std::__lce_mulmod<__m>(__acc_plus, __cur_mult), __cur_plus);
        }
      }
      if constexpr (increment != 0)
      {
        __cur_plus = ::cuda::std::__lce_mulmod<__m>(::cuda::std::__lce_addmod<__m>(__cur_mult, 1), __cur_plus);
      }
      __cur_mult = ::cuda::std::__lce_mulmod<__m>(__cur_mult, __cur_mult);
      __z >>= 1;
    }
    __x_ = static_cast<result_type>(
      ::cuda::std::__lce_addmod<__m>(::cuda::std::__lce_mulmod<__m>(__acc_mult, __x_), __acc_plus));
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const linear_congruential_engine& __x, const linear_congruential_engine& __y) noexcept
  {
    return __x.__x_ == __y.__x_;
  }
  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const linear_congruential_engine& __x, const linear_congruential_engine& __y) noexcept
  {
    return !(__x == __y);
  }

#if _CCCL_HOSTED()
  template <typename _CharT, typename _Traits>
  _CCCL_HOST_DEVICE_API friend ::std::basic_ostream<_CharT, _Traits>&
  operator<<(::std::basic_ostream<_CharT, _Traits>& __os, const linear_congruential_engine& __e)
  {
    using _Ostream                            = ::std::basic_ostream<_CharT, _Traits>;
    const typename _Ostream::fmtflags __flags = __os.flags();
    __os.flags(_Ostream::dec | _Ostream::left);
    __os.fill(__os.widen(' '));
    __os.flags(__flags);
    return __os << __e.__x_;
  }
  template <typename _CharT, typename _Traits>
  _CCCL_HOST_DEVICE_API friend ::std::basic_istream<_CharT, _Traits>&
  operator>>(::std::basic_istream<_CharT, _Traits>& __is, linear_congruential_engine& __e)
  {
    using _Istream                            = ::std::basic_istream<_CharT, _Traits>;
    const typename _Istream::fmtflags __flags = __is.flags();
    __is.flags(_Istream::dec | _Istream::skipws);
    _UIntType __t;
    __is >> __t;
    if (!__is.fail())
    {
      __e.__x_ = __t;
    }
    __is.flags(__flags);
    return __is;
  }
#endif // _CCCL_HOSTED()

private:
  _CCCL_HOST_DEVICE_API constexpr void seed(true_type, true_type, result_type __s) noexcept
  {
    __x_ = __s == 0 ? 1 : __s;
  }
  _CCCL_HOST_DEVICE_API constexpr void seed(true_type, false_type, result_type __s) noexcept
  {
    __x_ = __s;
  }
  _CCCL_HOST_DEVICE_API constexpr void seed(false_type, true_type, result_type __s) noexcept
  {
    __x_ = __s % _Mv == 0 ? 1 : __s % _Mv;
  }
  _CCCL_HOST_DEVICE_API constexpr void seed(false_type, false_type, result_type __s) noexcept
  {
    __x_ = __s % _Mv;
  }

  // S mod m for seed(Sseq&); m == 0 means 2^w
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr result_type __seed_mod(uint64_t __v) noexcept
  {
    if constexpr (_Mv == 0)
    {
      return static_cast<result_type>(__v);
    }
    else
    {
      return static_cast<result_type>(__v % _Mv);
    }
  }

  template <class _Sseq>
  _CCCL_HOST_DEVICE_API constexpr void __seed(_Sseq& __q, integral_constant<uint32_t, 1>) noexcept;
  template <class _Sseq>
  _CCCL_HOST_DEVICE_API constexpr void __seed(_Sseq& __q, integral_constant<uint32_t, 2>) noexcept;
};

template <class _UIntType, _UIntType _Av, _UIntType _Cv, _UIntType _Mv>
template <class _Sseq>
_CCCL_HOST_DEVICE_API constexpr void
linear_congruential_engine<_UIntType, _Av, _Cv, _Mv>::__seed(_Sseq& __q, integral_constant<uint32_t, 1>) noexcept
{
  constexpr uint32_t __k = 1;
  uint32_t __ar[__k + 3] = {};
  __q.generate(__ar, __ar + __k + 3);
  result_type __s = __seed_mod(__ar[3]);
  __x_            = _Cv == 0 && __s == 0 ? result_type(1) : __s;
}

template <class _UIntType, _UIntType _Av, _UIntType _Cv, _UIntType _Mv>
template <class _Sseq>
_CCCL_HOST_DEVICE_API constexpr void
linear_congruential_engine<_UIntType, _Av, _Cv, _Mv>::__seed(_Sseq& __q, integral_constant<uint32_t, 2>) noexcept
{
  constexpr uint32_t __k = 2;
  uint32_t __ar[__k + 3] = {};
  __q.generate(__ar, __ar + __k + 3);
  result_type __s = __seed_mod(__ar[3] + (static_cast<uint64_t>(__ar[4]) << 32));
  __x_            = _Cv == 0 && __s == 0 ? result_type(1) : __s;
}

using minstd_rand0 = linear_congruential_engine<uint_fast32_t, 16807, 0, 2147483647>;
using minstd_rand  = linear_congruential_engine<uint_fast32_t, 48271, 0, 2147483647>;

_CCCL_END_NAMESPACE_CUDA_STD

#ifdef _LIBCUDACXX_POP_MACRO_max
#  pragma pop_macro("max")
#  undef _LIBCUDACXX_POP_MACRO_max
#endif // defined(_LIBCUDACXX_POP_MACRO_max)
#ifdef _LIBCUDACXX_POP_MACRO_min
#  pragma pop_macro("min")
#  undef _LIBCUDACXX_POP_MACRO_min
#endif // defined(_LIBCUDACXX_POP_MACRO_min)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANDOM_LINEAR_CONGRUENTIAL_ENGINE_H
