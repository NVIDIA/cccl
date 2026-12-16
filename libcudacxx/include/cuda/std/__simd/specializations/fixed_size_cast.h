//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___SIMD_SPECIALIZATIONS_FIXED_SIZE_CAST_H
#define _CUDA_STD___SIMD_SPECIALIZATIONS_FIXED_SIZE_CAST_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__fwd/simd.h>
#include <cuda/std/__simd/abi.h>
#include <cuda/std/__simd/specializations/fixed_size_storage.h>

#if _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION()
#  include <cuda/__ptx/instructions/prmt.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__simd/specializations/simd_intrinsics_array.h>
#  include <cuda/std/__type_traits/is_integral.h>
#  include <cuda/std/__type_traits/is_signed.h>
#  include <cuda/std/__utility/cmp.h>
#  include <cuda/std/cstdint>

#  include <nv/target>
#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION()

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_SIMD

_CCCL_EXEC_CHECK_DISABLE
template <typename _To, typename _From, __simd_size_type _Np>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __simd_storage<_To, __fixed_size<_Np>>
__cast_lanes(const __simd_storage<_From, __fixed_size<_Np>>& __src) noexcept
{
  __simd_storage<_To, __fixed_size<_Np>> __result{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (__simd_size_type __i = 0; __i < _Np; ++__i)
  {
    __result.__set(__i, static_cast<_To>(__src.__get(__i)));
  }
  return __result;
}

#if _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION()

// Pack four low bytes from two pairs of halfwords.
template <typename _To, typename _From, __simd_size_type _Np>
[[nodiscard]] _CCCL_DEVICE_API __simd_storage<_To, __fixed_size<_Np>>
__cast_narrow_iu16x2_to_i8x4(const __simd_storage<_From, __fixed_size<_Np>>& __src) noexcept
{
  using _Storage _CCCL_NODEBUG = __simd_storage<_To, __fixed_size<_Np>>;
  const auto __src_words       = ::cuda::std::simd::__to_unsigned_storage(__src);
  __simd_storage_u32_t<_Storage> __result{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < __result.size(); ++__i)
  {
    const auto __next = (2 * __i) + 1;
    const auto __hi   = __next < __src_words.size() ? __src_words[__next] : 0u;
    __result[__i]     = ::__byte_perm(__src_words[2 * __i], __hi, 0x6420);
  }
  return ::cuda::std::simd::__copy_from_unsigned_storage<_Storage>(__result);
}

// Pack the low halfword of each input. Wider lanes contribute their low 32-bit word.
template <typename _To, typename _From, __simd_size_type _Np>
[[nodiscard]] _CCCL_DEVICE_API __simd_storage<_To, __fixed_size<_Np>>
__cast_narrow_iu32_to_i16x2(const __simd_storage<_From, __fixed_size<_Np>>& __src) noexcept
{
  using _Storage _CCCL_NODEBUG = __simd_storage<_To, __fixed_size<_Np>>;
  __simd_storage_u32_t<_Storage> __result{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < __result.size(); ++__i)
  {
    const auto __next = (2 * __i) + 1;
    const auto __lo   = static_cast<uint32_t>(__src.__data[2 * __i]);
    const auto __hi   = __next < _Np ? static_cast<uint32_t>(__src.__data[__next]) : 0u;
    __result[__i]     = ::__byte_perm(__lo, __hi, 0x5410);
  }
  return ::cuda::std::simd::__copy_from_unsigned_storage<_Storage>(__result);
}

template <typename _To, typename _From, __simd_size_type _Np>
[[nodiscard]] _CCCL_DEVICE_API __simd_storage<_To, __fixed_size<_Np>>
__cast_narrow(const __simd_storage<_From, __fixed_size<_Np>>& __src) noexcept
{
  if constexpr (sizeof(_From) == sizeof(uint16_t) && sizeof(_To) == sizeof(uint8_t))
  {
    return ::cuda::std::simd::__cast_narrow_iu16x2_to_i8x4<_To>(__src);
  }
  else if constexpr (sizeof(_To) == sizeof(uint16_t))
  {
    return ::cuda::std::simd::__cast_narrow_iu32_to_i16x2<_To>(__src);
  }
  else
  {
    return ::cuda::std::simd::__cast_lanes<_To>(__src);
  }
}

// __byte_perm only copies bytes. PTX prmt also lets a selector replicate a source byte's sign bit.
// Expose the equivalent scalar value so nvcc can fold the inline PTX.
[[nodiscard]] _CCCL_DEVICE_API inline uint32_t
__cast_sign_extend_bytes(uint32_t __word, uint32_t __selector, [[maybe_unused]] uint32_t __expected) noexcept
{
  const auto __result = ::cuda::ptx::prmt(__word, 0u, __selector);
  // Separate the zero and nonzero cases so nvcc keeps PRMT for runtime inputs.
  _CCCL_ASSUME(__word == 0u || __result == __expected);
  _CCCL_ASSUME(__word != 0u || __result == 0u);
  return __result;
}

// Interleave the low or high pair of bytes with their sign bits.
template <typename _To, typename _From, __simd_size_type _Np>
[[nodiscard]] _CCCL_DEVICE_API __simd_storage<_To, __fixed_size<_Np>>
__cast_widen_i8x4_to_i16x2(const __simd_storage<_From, __fixed_size<_Np>>& __src) noexcept
{
  using _Storage _CCCL_NODEBUG = __simd_storage<_To, __fixed_size<_Np>>;
  const auto __src_words       = ::cuda::std::simd::__to_unsigned_storage(__src);
  __simd_storage_u32_t<_Storage> __result{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < __result.size(); ++__i)
  {
    const auto __next     = (2 * __i) + 1;
    const auto __lo       = static_cast<uint16_t>(__src.__data[2 * __i]);
    const auto __hi       = __next < _Np ? static_cast<uint32_t>(__src.__data[__next]) : 0u;
    const auto __selector = __i % 2 == 0 ? 0x9180u : 0xB3A2u;
    const auto __expected = __lo | (__hi << 16);
    __result[__i]         = ::cuda::std::simd::__cast_sign_extend_bytes(__src_words[__i / 2], __selector, __expected);
  }
  return ::cuda::std::simd::__copy_from_unsigned_storage<_Storage>(__result);
}

template <typename _To, typename _From, __simd_size_type _Np>
[[nodiscard]] _CCCL_DEVICE_API __simd_storage<_To, __fixed_size<_Np>>
__cast_widen_u8x4_to_u16x2(const __simd_storage<_From, __fixed_size<_Np>>& __src) noexcept
{
  using _Storage _CCCL_NODEBUG = __simd_storage<_To, __fixed_size<_Np>>;
  const auto __src_words       = ::cuda::std::simd::__to_unsigned_storage(__src);
  __simd_storage_u32_t<_Storage> __result{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < __result.size(); ++__i)
  {
    __result[__i] = ::__byte_perm(__src_words[__i / 2], 0u, __i % 2 == 0 ? 0x4140 : 0x4342);
  }
  return ::cuda::std::simd::__copy_from_unsigned_storage<_Storage>(__result);
}

// Advance all four selectors to the byte or halfword to extend. Selectors 4..7 all read zero.
[[nodiscard]] _CCCL_DEVICE_API inline int32_t
__cast_widen_i8x4_to_i32(uint32_t __word, uint32_t __lane, int8_t __value) noexcept
{
  return static_cast<int32_t>(
    ::cuda::std::simd::__cast_sign_extend_bytes(__word, 0x8880u + (0x1111u * __lane), static_cast<uint32_t>(__value)));
}

[[nodiscard]] _CCCL_DEVICE_API inline uint32_t __cast_widen_u8x4_to_u32(uint32_t __word, uint32_t __lane) noexcept
{
  return ::__byte_perm(__word, 0u, 0x4440u + (0x1111u * __lane));
}

[[nodiscard]] _CCCL_DEVICE_API inline int32_t
__cast_widen_i16x2_to_i32(uint32_t __word, uint32_t __lane, int16_t __value) noexcept
{
  return static_cast<int32_t>(
    ::cuda::std::simd::__cast_sign_extend_bytes(__word, 0x9910u + (0x2222u * __lane), static_cast<uint32_t>(__value)));
}

[[nodiscard]] _CCCL_DEVICE_API inline uint32_t __cast_widen_u16x2_to_u32(uint32_t __word, uint32_t __lane) noexcept
{
  return ::__byte_perm(__word, 0u, 0x4410u + (0x2222u * __lane));
}

template <typename _To, auto _Widen, typename _From, __simd_size_type _Np>
[[nodiscard]] _CCCL_DEVICE_API __simd_storage<_To, __fixed_size<_Np>>
__cast_widen_lanes(const __simd_storage<_From, __fixed_size<_Np>>& __src) noexcept
{
  static_assert(::cuda::std::in_range<uint32_t>(_Np), "SIMD size must fit in uint32_t");
  constexpr uint32_t __lanes_per_word = sizeof(uint32_t) / sizeof(_From);
  const auto __src_words              = ::cuda::std::simd::__to_unsigned_storage(__src);
  __simd_storage<_To, __fixed_size<_Np>> __result{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (uint32_t __i = 0; __i < _Np; ++__i)
  {
    const auto __word = __src_words[__i / __lanes_per_word];
    const auto __lane = __i % __lanes_per_word;
    if constexpr (is_signed_v<_From>)
    {
      __result.__data[__i] = static_cast<_To>(_Widen(__word, __lane, __src.__data[__i]));
    }
    else
    {
      __result.__data[__i] = static_cast<_To>(_Widen(__word, __lane));
    }
  }
  return __result;
}

template <typename _To, typename _From, __simd_size_type _Np>
[[nodiscard]] _CCCL_DEVICE_API __simd_storage<_To, __fixed_size<_Np>>
__cast_widen(const __simd_storage<_From, __fixed_size<_Np>>& __src) noexcept
{
  if constexpr (sizeof(_To) == sizeof(uint16_t))
  {
    if constexpr (is_signed_v<_From>)
    {
      return ::cuda::std::simd::__cast_widen_i8x4_to_i16x2<_To>(__src);
    }
    else
    {
      return ::cuda::std::simd::__cast_widen_u8x4_to_u16x2<_To>(__src);
    }
  }
  else if constexpr (sizeof(_From) == sizeof(uint8_t) && is_signed_v<_From>)
  {
    return ::cuda::std::simd::__cast_widen_lanes<_To, __cast_widen_i8x4_to_i32>(__src);
  }
  else if constexpr (sizeof(_From) == sizeof(uint16_t) && is_signed_v<_From>)
  {
    return ::cuda::std::simd::__cast_widen_lanes<_To, __cast_widen_i16x2_to_i32>(__src);
  }
  else if constexpr (sizeof(_From) == sizeof(uint8_t) && sizeof(_To) == sizeof(uint32_t))
  {
    return ::cuda::std::simd::__cast_widen_lanes<_To, __cast_widen_u8x4_to_u32>(__src);
  }
  else if constexpr (sizeof(_From) == sizeof(uint16_t) && sizeof(_To) == sizeof(uint32_t))
  {
    return ::cuda::std::simd::__cast_widen_lanes<_To, __cast_widen_u16x2_to_u32>(__src);
  }
  else
  {
    return ::cuda::std::simd::__cast_lanes<_To>(__src);
  }
}

#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION()

template <typename _To, typename _From, __simd_size_type _Np>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __simd_storage<_To, __fixed_size<_Np>>
__cast(const __simd_storage<_From, __fixed_size<_Np>>& __src) noexcept
{
#if _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION()
  // Use packed operations only when both vectors contain a full register of lane data.
  if constexpr (is_integral_v<_From> && is_integral_v<_To> && _Np * sizeof(_From) >= sizeof(uint32_t)
                && _Np * sizeof(_To) >= sizeof(uint32_t))
  {
    _CCCL_IF_NOT_CONSTEVAL_DEFAULT
    {
      if constexpr (sizeof(_From) > sizeof(_To))
      {
        NV_IF_TARGET(NV_IS_DEVICE, (return ::cuda::std::simd::__cast_narrow<_To>(__src);))
      }
      if constexpr (sizeof(_From) < sizeof(_To))
      {
        NV_IF_TARGET(NV_IS_DEVICE, (return ::cuda::std::simd::__cast_widen<_To>(__src);))
      }
    }
  }
#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION()
  return ::cuda::std::simd::__cast_lanes<_To>(__src);
}

_CCCL_END_NAMESPACE_CUDA_STD_SIMD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___SIMD_SPECIALIZATIONS_FIXED_SIZE_CAST_H
