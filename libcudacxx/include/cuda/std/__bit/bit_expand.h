//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___BIT_BIT_EXPAND_H
#define _CUDA_STD___BIT_BIT_EXPAND_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__bit/bitmask.h>
#include <cuda/std/__bit/bit_reverse.h>
#include <cuda/std/__bit/countl.h>
#include <cuda/std/__bit/popcount.h> // IWYU pragma: keep
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__type_traits/is_unsigned_integer.h>
#include <cuda/std/__type_traits/num_bits.h>
#include <cuda/std/cstdint>

#include <nv/target>

#if _CCCL_HOST_ARCH_FEAT(X86_64, BMI2)
#  if (_CCCL_HAS_BUILTIN(__builtin_ia32_pdep_si) && _CCCL_HAS_BUILTIN(__builtin_ia32_pdep_di)) || _CCCL_COMPILER(GCC)
#    define _CCCL_BUILTIN_IA32_PDEP_SI(...) __builtin_ia32_pdep_si(__VA_ARGS__)
#    define _CCCL_BUILTIN_IA32_PDEP_DI(...) __builtin_ia32_pdep_di(__VA_ARGS__)
#  elif _CCCL_COMPILER(MSVC)
#    include <intrin.h>
#    define _CCCL_BUILTIN_IA32_PDEP_SI(...) ::_pdep_u32(__VA_ARGS__)
#    define _CCCL_BUILTIN_IA32_PDEP_DI(...) ::_pdep_u64(__VA_ARGS__)
#  endif
#endif // _CCCL_HOST_ARCH_FEAT(X86_64, BMI2)

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class _Tp>
[[nodiscard]] _CCCL_API constexpr _Tp __bit_expand_impl_generic(_Tp __v, const _Tp __mask) noexcept
{
  if (__mask == static_cast<_Tp>(~_Tp{0}))
  {
    return __v;
  }

  // Work on reversed mask, so we can use __builtin_clz.
  auto __mask_rev = ::cuda::std::bit_reverse(__mask);

  _Tp __ret{0};
  int __offset = 0;

  for (auto __skip = ::cuda::std::countl_zero(__mask_rev); __skip != __num_bits_v<_Tp>;
       __skip      = ::cuda::std::countl_zero(__mask_rev))
  {
    // Skip leading zeros in the mask.
    __mask_rev <<= __skip;
    __offset += __skip;

    // Find out how many consecutive bits we can write.
    const auto __n = ::cuda::std::countl_one(__mask_rev);

    // Write __n consecutive bits.
    const auto __segment = static_cast<_Tp>(__v & ::cuda::bitmask<_Tp>(0, __n));
    __ret                = static_cast<_Tp>(__ret | static_cast<_Tp>(__segment << __offset));

    // Remove written bits from __v and __mask_rev.
    __mask_rev <<= __n;
    __v >>= __n;
    __offset += __n;
  }
  return __ret;
}

#if _CCCL_HOST_COMPILATION()
template <class _Tp>
[[nodiscard]] _CCCL_HOST_API _Tp __bit_expand_impl_host(const _Tp __v, const _Tp __mask) noexcept
{
#  if defined(_CCCL_BUILTIN_IA32_PDEP_SI) && defined(_CCCL_BUILTIN_IA32_PDEP_DI)
  if constexpr (sizeof(_Tp) <= sizeof(uint32_t))
  {
    return static_cast<_Tp>(_CCCL_BUILTIN_IA32_PDEP_SI(uint32_t{__v}, uint32_t{__mask}));
  }
  else if constexpr (sizeof(_Tp) == sizeof(uint64_t))
  {
    return _CCCL_BUILTIN_IA32_PDEP_DI(__v, __mask);
  }
#    if _CCCL_HAS_INT128()
  else if constexpr (sizeof(_Tp) == sizeof(__uint128_t))
  {
    if (__mask == static_cast<_Tp>(~_Tp{0}))
    {
      return __v;
    }
    const auto __mask_lo = static_cast<uint64_t>(__mask);
    const auto __mask_hi = static_cast<uint64_t>(__mask >> 64);
    // The low mask consumes one input bit for each set bit. Shift before narrowing so a shift of 64 is valid.
    const auto __v_hi = static_cast<uint64_t>(__v >> ::cuda::std::popcount(__mask_lo));
    const auto __lo   = _CCCL_BUILTIN_IA32_PDEP_DI(static_cast<uint64_t>(__v), __mask_lo);
    const auto __hi   = _CCCL_BUILTIN_IA32_PDEP_DI(__v_hi, __mask_hi);
    return (_Tp{__hi} << 64) | __lo;
  }
#    endif // _CCCL_HAS_INT128()
  else
#  endif // _CCCL_BUILTIN_IA32_PDEP_SI && _CCCL_BUILTIN_IA32_PDEP_DI
  {
    return ::cuda::std::__bit_expand_impl_generic(__v, __mask);
  }
}
#endif // _CCCL_HOST_COMPILATION()

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__cccl_is_unsigned_integer_v<_Tp>)
[[nodiscard]] _CCCL_API constexpr _Tp bit_expand(const _Tp __v, const _Tp __mask) noexcept
{
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    _CCCL_CUDA_TARGET_IF(SIMT)
    {
      NV_IF_TARGET(NV_IS_HOST, (return ::cuda::std::__bit_expand_impl_host(__v, __mask);))
    }
  }
  return ::cuda::std::__bit_expand_impl_generic(__v, __mask);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___BIT_BIT_EXPAND_H
