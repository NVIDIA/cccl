// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___LIMITS_NUMERIC_LIMITS_EXT_H
#define _CUDA_STD___LIMITS_NUMERIC_LIMITS_EXT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__bit/bit_cast.h> // IWYU pragma: keep
#include <cuda/std/__floating_point/storage.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/cfloat>
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

// <windows.h> defines `min` and `max` as function-like macros.
#if _CCCL_COMPILER(MSVC) && defined(min)
#  pragma push_macro("min")
#  undef min
#  define _LIBCUDACXX_POP_MACRO_min
#endif // _CCCL_COMPILER(MSVC) && defined(min)
#if _CCCL_COMPILER(MSVC) && defined(max)
#  pragma push_macro("max")
#  undef max
#  define _LIBCUDACXX_POP_MACRO_max
#endif // _CCCL_COMPILER(MSVC) && defined(max)

#if _CCCL_HAS_FLOAT128()
#  if _CCCL_CHECK_BUILTIN(builtin_huge_valf128) || _CCCL_COMPILER(GCC, >=, 7)
#    define _CCCL_BUILTIN_HUGE_VALF128() __builtin_huge_valf128()
#  elif _CCCL_COMPILER(NVRTC)
#    define _CCCL_BUILTIN_HUGE_VALF128() static_cast<__float128>(__INFINITY__)
#  endif // ^^^ has _CCCL_BUILTIN_HUGE_VALF128 ^^^

// nvcc does not implement __builtin_huge_valf128
#  if _CCCL_CUDA_COMPILER(NVCC)
#    undef _CCCL_BUILTIN_HUGE_VALF128
#    define _CCCL_BUILTIN_HUGE_VALF128() static_cast<__float128>(__INFINITY__)
#  endif // _CCCL_CUDA_COMPILER(NVCC)
#endif // _CCCL_HAS_FLOAT128()

#if _CCCL_HAS_FLOAT128()
#  if _CCCL_CHECK_BUILTIN(builtin_nanf128) || _CCCL_COMPILER(GCC, >=, 7)
#    define _CCCL_BUILTIN_NANF128() __builtin_nanf128("")
#  elif _CCCL_COMPILER(NVRTC)
#    define _CCCL_BUILTIN_NANF128() static_cast<__float128>(__NAN__)
#  endif // ^^^ has _CCCL_BUILTIN_NANF128 ^^^

// nvcc does not implement __builtin_nanf128
#  if _CCCL_CUDA_COMPILER(NVCC)
#    undef _CCCL_BUILTIN_NANF128
#    define _CCCL_BUILTIN_NANF128() static_cast<__float128>(__NAN__)
#  endif // _CCCL_CUDA_COMPILER(NVCC)
#endif // _CCCL_HAS_FLOAT128()

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// nvfp16

#if _CCCL_HAS_NVFP16()
template <class _Tp>
class __numeric_limits_impl<__half, __numeric_limits_type::__floating_point, _Tp>
{
public:
  using type = _Tp;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = true;
  static constexpr int digits       = 11;
  static constexpr int digits10     = 3;
  static constexpr int max_digits10 = 5;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x0400u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp max() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x7bffu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp lowest() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0xfbffu));
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp epsilon() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x1400u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp round_error() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x3800u));
  }

  static constexpr int min_exponent   = -13;
  static constexpr int min_exponent10 = -4;
  static constexpr int max_exponent   = 16;
  static constexpr int max_exponent10 = 4;

  static constexpr bool has_infinity                                       = true;
  static constexpr bool has_quiet_NaN                                      = true;
  static constexpr bool has_signaling_NaN                                  = true;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp infinity() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x7c00u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp quiet_NaN() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x7e00u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp signaling_NaN() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x7d00u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp denorm_min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x0001u));
  }

  static constexpr bool is_iec559  = true;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
};
#endif // _CCCL_HAS_NVFP16

// nvbf16

#if _CCCL_HAS_NVBF16()
template <class _Tp>
class __numeric_limits_impl<__nv_bfloat16, __numeric_limits_type::__floating_point, _Tp>
{
public:
  using type = _Tp;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = true;
  static constexpr int digits       = 8;
  static constexpr int digits10     = 2;
  static constexpr int max_digits10 = 4;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x0080u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp max() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x7f7fu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp lowest() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0xff7fu));
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp epsilon() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x3c00u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp round_error() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x3f00u));
  }

  static constexpr int min_exponent   = -125;
  static constexpr int min_exponent10 = -37;
  static constexpr int max_exponent   = 128;
  static constexpr int max_exponent10 = 38;

  static constexpr bool has_infinity                                       = true;
  static constexpr bool has_quiet_NaN                                      = true;
  static constexpr bool has_signaling_NaN                                  = true;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp infinity() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x7f80u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp quiet_NaN() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x7fc0u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp signaling_NaN() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x7fa0u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp denorm_min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint16_t(0x0001u));
  }

  static constexpr bool is_iec559  = true;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
};
#endif // _CCCL_HAS_NVBF16

// nvfp8_e4m3

#if _CCCL_HAS_NVFP8_E4M3()
template <class _Tp>
class __numeric_limits_impl<__nv_fp8_e4m3, __numeric_limits_type::__floating_point, _Tp>
{
public:
  using type = _Tp;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = true;
  static constexpr int digits       = 4;
  static constexpr int digits10     = 0;
  static constexpr int max_digits10 = 3;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x08u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp max() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x7eu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp lowest() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0xfeu));
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp epsilon() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x20u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp round_error() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x30u));
  }

  static constexpr int min_exponent   = -6;
  static constexpr int min_exponent10 = -2;
  static constexpr int max_exponent   = 8;
  static constexpr int max_exponent10 = 2;

  static constexpr bool has_infinity                                       = false;
  static constexpr bool has_quiet_NaN                                      = true;
  static constexpr bool has_signaling_NaN                                  = false;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp infinity() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp quiet_NaN() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x7fu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp signaling_NaN() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp denorm_min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x01u));
  }

  static constexpr bool is_iec559  = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
};
#endif // _CCCL_HAS_NVFP8_E4M3

// nvfp8_e5m2

#if _CCCL_HAS_NVFP8_E5M2()
template <class _Tp>
class __numeric_limits_impl<__nv_fp8_e5m2, __numeric_limits_type::__floating_point, _Tp>
{
public:
  using type = _Tp;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = true;
  static constexpr int digits       = 3;
  static constexpr int digits10     = 0;
  static constexpr int max_digits10 = 2;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x04u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp max() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x7bu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp lowest() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0xfbu));
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp epsilon() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x34u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp round_error() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x38u));
  }

  static constexpr int min_exponent   = -15;
  static constexpr int min_exponent10 = -5;
  static constexpr int max_exponent   = 15;
  static constexpr int max_exponent10 = 4;

  static constexpr bool has_infinity                                       = true;
  static constexpr bool has_quiet_NaN                                      = true;
  static constexpr bool has_signaling_NaN                                  = true;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp infinity() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x7cu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp quiet_NaN() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x7eu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp signaling_NaN() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x7du));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp denorm_min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x01u));
  }

  static constexpr bool is_iec559  = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
};
#endif // _CCCL_HAS_NVFP8_E5M2

// nvfp8_ue5m3

#if _CCCL_HAS_NVFP8_UE5M3()
template <class _Tp>
class __numeric_limits_impl<__nv_fp8_ue5m3, __numeric_limits_type::__floating_point, _Tp>
{
public:
  using type = _Tp;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = false;
  static constexpr int digits       = 4;
  static constexpr int digits10     = 0;
  static constexpr int max_digits10 = 3;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x08u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp max() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0xfeu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp lowest() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x00u));
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp epsilon() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x60u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp round_error() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x70u));
  }

  static constexpr int min_exponent   = -13;
  static constexpr int min_exponent10 = -4;
  static constexpr int max_exponent   = 17;
  static constexpr int max_exponent10 = 5;

  static constexpr bool has_infinity                                       = false;
  static constexpr bool has_quiet_NaN                                      = true;
  static constexpr bool has_signaling_NaN                                  = false;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp infinity() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp quiet_NaN() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0xffu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp signaling_NaN() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp denorm_min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x01u));
  }

  static constexpr bool is_iec559  = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
};
#endif // _CCCL_HAS_NVFP8_UE5M3()

// nvfp8_e8m0

#if _CCCL_HAS_NVFP8_E8M0()
template <class _Tp>
class __numeric_limits_impl<__nv_fp8_e8m0, __numeric_limits_type::__floating_point, _Tp>
{
public:
  using type = _Tp;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = false;
  static constexpr int digits       = 1;
  static constexpr int digits10     = 0;
  static constexpr int max_digits10 = 2;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x00u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp max() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0xfeu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp lowest() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x00u));
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp epsilon() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x7fu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp round_error() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x7fu));
  }

  static constexpr int min_exponent   = -127;
  static constexpr int min_exponent10 = -39;
  static constexpr int max_exponent   = 127;
  static constexpr int max_exponent10 = 38;

  static constexpr bool has_infinity                                       = false;
  static constexpr bool has_quiet_NaN                                      = true;
  static constexpr bool has_signaling_NaN                                  = false;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_absent;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp infinity() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp quiet_NaN() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0xffu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp signaling_NaN() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp denorm_min() noexcept
  {
    return _Tp{};
  }

  static constexpr bool is_iec559  = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_toward_zero;
};
#endif // _CCCL_HAS_NVFP8_E8M0()

// nvfp6_e2m3

#if _CCCL_HAS_NVFP6_E2M3()
template <class _Tp>
class __numeric_limits_impl<__nv_fp6_e2m3, __numeric_limits_type::__floating_point, _Tp>
{
public:
  using type = _Tp;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = true;
  static constexpr int digits       = 4;
  static constexpr int digits10     = 0;
  static constexpr int max_digits10 = 3;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x08u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp max() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x1fu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp lowest() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x3fu));
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp epsilon() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x01u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp round_error() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x04u));
  }

  static constexpr int min_exponent   = 0;
  static constexpr int min_exponent10 = 0;
  static constexpr int max_exponent   = 2;
  static constexpr int max_exponent10 = 0;

  static constexpr bool has_infinity                                       = false;
  static constexpr bool has_quiet_NaN                                      = false;
  static constexpr bool has_signaling_NaN                                  = false;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp infinity() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp quiet_NaN() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp signaling_NaN() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp denorm_min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x01u));
  }

  static constexpr bool is_iec559  = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
};
#endif // _CCCL_HAS_NVFP6_E2M3

// nvfp6_e3m2

#if _CCCL_HAS_NVFP6_E3M2()
template <class _Tp>
class __numeric_limits_impl<__nv_fp6_e3m2, __numeric_limits_type::__floating_point, _Tp>
{
public:
  using type = _Tp;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = true;
  static constexpr int digits       = 3;
  static constexpr int digits10     = 0;
  static constexpr int max_digits10 = 2;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x04u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp max() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x1fu));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp lowest() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x3fu));
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp epsilon() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x04u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp round_error() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x08u));
  }

  static constexpr int min_exponent   = -2;
  static constexpr int min_exponent10 = -1;
  static constexpr int max_exponent   = 4;
  static constexpr int max_exponent10 = 1;

  static constexpr bool has_infinity                                       = false;
  static constexpr bool has_quiet_NaN                                      = false;
  static constexpr bool has_signaling_NaN                                  = false;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp infinity() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp quiet_NaN() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp signaling_NaN() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp denorm_min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x01u));
  }

  static constexpr bool is_iec559  = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
};
#endif // _CCCL_HAS_NVFP6_E3M2()

// nvfp4_e2m1

#if _CCCL_HAS_NVFP4_E2M1()
template <class _Tp>
class __numeric_limits_impl<__nv_fp4_e2m1, __numeric_limits_type::__floating_point, _Tp>
{
public:
  using type = _Tp;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = true;
  static constexpr int digits       = 2;
  static constexpr int digits10     = 0;
  static constexpr int max_digits10 = 2;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x2u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp max() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x7u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp lowest() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0xfu));
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp epsilon() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x1u));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp round_error() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x1u));
  }

  static constexpr int min_exponent   = 0;
  static constexpr int min_exponent10 = 0;
  static constexpr int max_exponent   = 2;
  static constexpr int max_exponent10 = 0;

  static constexpr bool has_infinity                                       = false;
  static constexpr bool has_quiet_NaN                                      = false;
  static constexpr bool has_signaling_NaN                                  = false;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp infinity() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp quiet_NaN() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp signaling_NaN() noexcept
  {
    return _Tp{};
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr _Tp denorm_min() noexcept
  {
    return ::cuda::std::__fp_from_storage<_Tp>(uint8_t(0x1u));
  }

  static constexpr bool is_iec559  = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
};
#endif // _CCCL_HAS_NVFP4_E2M1()

// __float128

#if _CCCL_HAS_FLOAT128()
template <>
class __numeric_limits_impl<__float128, __numeric_limits_type::__floating_point>
{
public:
  using type = __float128;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = true;
  static constexpr int digits       = 113;
  static constexpr int digits10     = 33;
  static constexpr int max_digits10 = 36;

  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type min() noexcept
  {
    return 3.36210314311209350626267781732175260e-4932q;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type max() noexcept
  {
    return 1.18973149535723176508575932662800702e+4932q;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type lowest() noexcept
  {
    return -max();
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type epsilon() noexcept
  {
    return 1.92592994438723585305597794258492732e-34q;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type round_error() noexcept
  {
    return 0.5q;
  }

  static constexpr int min_exponent   = -16381;
  static constexpr int min_exponent10 = -4931;
  static constexpr int max_exponent   = 16384;
  static constexpr int max_exponent10 = 4932;

  static constexpr bool has_infinity                                       = true;
  static constexpr bool has_quiet_NaN                                      = true;
  static constexpr bool has_signaling_NaN                                  = true;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;

  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type infinity() noexcept
  {
#  ifdef _CCCL_BUILTIN_HUGE_VALF128
    return _CCCL_BUILTIN_HUGE_VALF128();
#  else // ^^^ _CCCL_BUILTIN_HUGE_VALF128 ^^^ // vvv !_CCCL_BUILTIN_HUGE_VALF128 vvv
    return ::cuda::std::bit_cast<type>(__uint128_t{0x7fff'0000'0000'0000} << 64);
#  endif // ^^^ !_CCCL_BUILTIN_HUGE_VALF128 ^^^
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type quiet_NaN() noexcept
  {
#  ifdef _CCCL_BUILTIN_NANF128
    return _CCCL_BUILTIN_NANF128();
#  else // ^^^ _CCCL_BUILTIN_NANF128 ^^^ // vvv !_CCCL_BUILTIN_NANF128 vvv
    return ::cuda::std::bit_cast<type>(__uint128_t{0x7fff'8000'0000'0000} << 64);
#  endif // ^^^ !_CCCL_BUILTIN_NANF128 ^^^
  }
#  ifdef _CCCL_BUILTIN_NANSF128
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type signaling_NaN() noexcept
  {
    return _CCCL_BUILTIN_NANSF128();
  }
#  else // ^^^ _CCCL_BUILTIN_NANSF128 ^^^ // vvv !_CCCL_BUILTIN_NANSF128 vvv
  [[nodiscard]] _CCCL_TRIVIAL_API static _CCCL_CONSTEXPR_BIT_CAST type signaling_NaN() noexcept
  {
    return ::cuda::std::bit_cast<type>(__uint128_t{0x7fff'4000'0000'0000} << 64);
  }
#  endif // ^^^ !_CCCL_BUILTIN_NANSF128 ^^^
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type denorm_min() noexcept
  {
    return 6.47517511943802511092443895822764655e-4966q;
  }

  static constexpr bool is_iec559  = true;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
};
#endif // _CCCL_HAS_FLOAT128()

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

#endif // _CUDA_STD___LIMITS_NUMERIC_LIMITS_EXT_H
