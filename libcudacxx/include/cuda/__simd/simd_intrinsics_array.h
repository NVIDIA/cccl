//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___SIMD_SIMD_INTRINSICS_ARRAY_H
#define _CUDA___SIMD_SIMD_INTRINSICS_ARRAY_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION()

#  include <cuda/__simd/simd_intrinsics.h>
#  include <cuda/std/__cccl/cuda_capabilities.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__simd/specializations/simd_intrinsics_array.h>
#  include <cuda/std/__type_traits/is_integral.h>
#  include <cuda/std/__type_traits/is_unsigned.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_SIMD

//----------------------------------------------------------------------------------------------------------------------
// device-only functions

// NVVM 7 (compute_90) emits extra PTX byte permutations for memcpy-based packing and unpacking.
// Explicit shifts avoid them.
template <typename _Storage>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__simd_storage_u32_t<_Storage>
__pack_bytes(const _Storage& __storage) noexcept
{
  static_assert(sizeof(typename _Storage::value_type) == 1);
  _CCCL_IF_NVVM_LATEST_TARGET(return ::cuda::std::simd::__to_unsigned_storage(__storage);)

  ::cuda::std::simd::__simd_storage_u32_t<_Storage> __words{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < sizeof(__storage.__data); ++__i)
  {
    const ::cuda::std::uint32_t __byte = static_cast<::cuda::std::uint8_t>(__storage.__data[__i]);
    __words[__i / 4] |= __byte << (8 * (__i % 4));
  }
  return __words;
}

template <typename _Storage>
[[nodiscard]] _CCCL_DEVICE_API _Storage
__unpack_bytes(const ::cuda::std::simd::__simd_storage_u32_t<_Storage>& __words) noexcept
{
  using _Tp _CCCL_NODEBUG = typename _Storage::value_type;
  static_assert(sizeof(_Tp) == 1);
  _CCCL_IF_NVVM_LATEST_TARGET(return ::cuda::std::simd::__copy_from_unsigned_storage<_Storage>(__words);)

  _Storage __result{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < sizeof(__result.__data); ++__i)
  {
    __result.__data[__i] = static_cast<_Tp>(__words[__i / 4] >> (8 * (__i % 4)));
  }
  return __result;
}

[[nodiscard]] _CCCL_DEVICE_API constexpr bool __use_packed_saturation(::cuda::std::size_t __size) noexcept
{
#  if _CCCL_HAS_SIMD_SAT()
  _CCCL_DISPATCH_NATIVE_SIMD_SAT_TARGET(return true;)
#  endif // _CCCL_HAS_SIMD_SAT()
  // For a single lane the scalar fallback needs fewer instructions.
  return __size > 1;
}

template <typename _Tp, ::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __vadd_sat_16bit_x2(
  const ::cuda::std::simd::__array_u32_t<_Np>& __lhs_u, const ::cuda::std::simd::__array_u32_t<_Np>& __rhs_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (::cuda::std::is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::cuda::simd::__vadd_sat_u16x2(__lhs_u[__i], __rhs_u[__i]);
    }
    else
    {
      __result_u[__i] = ::cuda::simd::__vadd_sat_s16x2(__lhs_u[__i], __rhs_u[__i]);
    }
  }
  return __result_u;
}

template <typename _Tp, ::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __vadd_sat_8bit_x4(
  const ::cuda::std::simd::__array_u32_t<_Np>& __lhs_u, const ::cuda::std::simd::__array_u32_t<_Np>& __rhs_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (::cuda::std::is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::cuda::simd::__vadd_sat_u8x4(__lhs_u[__i], __rhs_u[__i]);
    }
    else
    {
      __result_u[__i] = ::cuda::simd::__vadd_sat_s8x4(__lhs_u[__i], __rhs_u[__i]);
    }
  }
  return __result_u;
}

template <typename _Tp, ::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __vsub_sat_16bit_x2(
  const ::cuda::std::simd::__array_u32_t<_Np>& __lhs_u, const ::cuda::std::simd::__array_u32_t<_Np>& __rhs_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (::cuda::std::is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::cuda::simd::__vsub_sat_u16x2(__lhs_u[__i], __rhs_u[__i]);
    }
    else
    {
      __result_u[__i] = ::cuda::simd::__vsub_sat_s16x2(__lhs_u[__i], __rhs_u[__i]);
    }
  }
  return __result_u;
}

template <typename _Tp, ::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __vsub_sat_8bit_x4(
  const ::cuda::std::simd::__array_u32_t<_Np>& __lhs_u, const ::cuda::std::simd::__array_u32_t<_Np>& __rhs_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (::cuda::std::is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::cuda::simd::__vsub_sat_u8x4(__lhs_u[__i], __rhs_u[__i]);
    }
    else
    {
      __result_u[__i] = ::cuda::simd::__vsub_sat_s8x4(__lhs_u[__i], __rhs_u[__i]);
    }
  }
  return __result_u;
}

#  if _CCCL_HAS_SIMD_IDOT()

template <typename _Tp, typename _Up, typename _AccumT, ::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API _AccumT __dp4a_8bit_x4(
  const ::cuda::std::simd::__array_u32_t<_Np>& __lhs_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __rhs_u,
  const _AccumT __init) noexcept
{
  static_assert(::cuda::std::is_integral_v<_AccumT> && sizeof(_AccumT) == 4,
                "cuda::simd::__dp4a_8bit_x4: dot intrinsic path requires a 32-bit integral accumulator");
  _AccumT __result = __init;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (::cuda::std::is_unsigned_v<_Tp>)
    {
      if constexpr (::cuda::std::is_unsigned_v<_Up>)
      {
        __result = ::cuda::simd::__dp4a_u8x4_u8x4(__lhs_u[__i], __rhs_u[__i], __result);
      }
      else
      {
        __result = ::cuda::simd::__dp4a_u8x4_s8x4(__lhs_u[__i], __rhs_u[__i], __result);
      }
    }
    else
    {
      if constexpr (::cuda::std::is_unsigned_v<_Up>)
      {
        __result = ::cuda::simd::__dp4a_s8x4_u8x4(__lhs_u[__i], __rhs_u[__i], __result);
      }
      else
      {
        __result = ::cuda::simd::__dp4a_s8x4_s8x4(__lhs_u[__i], __rhs_u[__i], __result);
      }
    }
  }
  return __result;
}

template <typename _Tp, typename _Up, typename _AccumT, ::cuda::std::size_t _N16Bit, ::cuda::std::size_t _N8Bit>
[[nodiscard]] _CCCL_DEVICE_API _AccumT __dp2a_16bit_x2_8bit_x4(
  const ::cuda::std::simd::__array_u32_t<_N16Bit>& __lhs_u16,
  const ::cuda::std::simd::__array_u32_t<_N8Bit>& __rhs_u8,
  const _AccumT __init) noexcept
{
  static_assert(::cuda::std::is_integral_v<_AccumT> && sizeof(_AccumT) == 4,
                "cuda::simd::__dp2a_16bit_x2_8bit_x4: dot intrinsic path requires a 32-bit integral accumulator");
  static_assert(_N16Bit == 2 * _N8Bit || _N16Bit + 1 == 2 * _N8Bit,
                "cuda::simd::__dp2a_16bit_x2_8bit_x4: Input vector sizes must match");
  _AccumT __result = __init;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _N16Bit; ++__i)
  {
    const auto __rhs_u = __rhs_u8[__i / 2];
    if constexpr (::cuda::std::is_unsigned_v<_Tp>)
    {
      if constexpr (::cuda::std::is_unsigned_v<_Up>)
      {
        if (__i % 2 == 0)
        {
          __result = ::cuda::simd::__dp2a_lo_u16x2_u8x4(__lhs_u16[__i], __rhs_u, __result);
        }
        else
        {
          __result = ::cuda::simd::__dp2a_hi_u16x2_u8x4(__lhs_u16[__i], __rhs_u, __result);
        }
      }
      else // is_signed_v<_Up>
      {
        if (__i % 2 == 0)
        {
          __result = ::cuda::simd::__dp2a_lo_u16x2_s8x4(__lhs_u16[__i], __rhs_u, __result);
        }
        else
        {
          __result = ::cuda::simd::__dp2a_hi_u16x2_s8x4(__lhs_u16[__i], __rhs_u, __result);
        }
      }
    }
    else // is_signed_v<_Tp>
    {
      if constexpr (::cuda::std::is_unsigned_v<_Up>)
      {
        if (__i % 2 == 0)
        {
          __result = ::cuda::simd::__dp2a_lo_s16x2_u8x4(__lhs_u16[__i], __rhs_u, __result);
        }
        else
        {
          __result = ::cuda::simd::__dp2a_hi_s16x2_u8x4(__lhs_u16[__i], __rhs_u, __result);
        }
      }
      else // is_signed_v<_Up>
      {
        if (__i % 2 == 0)
        {
          __result = ::cuda::simd::__dp2a_lo_s16x2_s8x4(__lhs_u16[__i], __rhs_u, __result);
        }
        else
        {
          __result = ::cuda::simd::__dp2a_hi_s16x2_s8x4(__lhs_u16[__i], __rhs_u, __result);
        }
      }
    }
  }
  return __result;
}

#  endif // _CCCL_HAS_SIMD_IDOT()

#  if _CCCL_HAS_SIMD_VABSDIFF()

template <typename _Tp, ::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __vabsdiff_8bit_x4(
  const ::cuda::std::simd::__array_u32_t<_Np>& __lhs_u, const ::cuda::std::simd::__array_u32_t<_Np>& __rhs_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (::cuda::std::is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::cuda::simd::__vabsdiff_u8x4(__lhs_u[__i], __rhs_u[__i]);
    }
    else
    {
      __result_u[__i] = ::cuda::simd::__vabsdiff_s8x4(__lhs_u[__i], __rhs_u[__i]);
    }
  }
  return __result_u;
}

#  endif // _CCCL_HAS_SIMD_VABSDIFF()

#  if _CCCL_HAS_SIMD_ADD_MIN_MAX()

template <typename _Tp, ::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __viaddmax_16bit_x2(
  const ::cuda::std::simd::__array_u32_t<_Np>& __a_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __b_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __c_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (::cuda::std::is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::__viaddmax_u16x2(__a_u[__i], __b_u[__i], __c_u[__i]);
    }
    else
    {
      __result_u[__i] = ::__viaddmax_s16x2(__a_u[__i], __b_u[__i], __c_u[__i]);
    }
  }
  return __result_u;
}

template <typename _Tp, ::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __viaddmin_16bit_x2(
  const ::cuda::std::simd::__array_u32_t<_Np>& __a_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __b_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __c_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (::cuda::std::is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::__viaddmin_u16x2(__a_u[__i], __b_u[__i], __c_u[__i]);
    }
    else
    {
      __result_u[__i] = ::__viaddmin_s16x2(__a_u[__i], __b_u[__i], __c_u[__i]);
    }
  }
  return __result_u;
}

template <typename _Tp, ::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __viaddmax_32bit(
  const ::cuda::std::simd::__array_u32_t<_Np>& __a_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __b_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __c_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (::cuda::std::is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::__viaddmax_u32(__a_u[__i], __b_u[__i], __c_u[__i]);
    }
    else
    {
      __result_u[__i] = static_cast<unsigned>(
        ::__viaddmax_s32(static_cast<int>(__a_u[__i]), static_cast<int>(__b_u[__i]), static_cast<int>(__c_u[__i])));
    }
  }
  return __result_u;
}

template <typename _Tp, ::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __viaddmin_32bit(
  const ::cuda::std::simd::__array_u32_t<_Np>& __a_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __b_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __c_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (::cuda::std::is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::__viaddmin_u32(__a_u[__i], __b_u[__i], __c_u[__i]);
    }
    else
    {
      __result_u[__i] = static_cast<unsigned>(
        ::__viaddmin_s32(static_cast<int>(__a_u[__i]), static_cast<int>(__b_u[__i]), static_cast<int>(__c_u[__i])));
    }
  }
  return __result_u;
}

template <::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __viaddmax_relu_16bit_x2(
  const ::cuda::std::simd::__array_u32_t<_Np>& __a_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __b_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __c_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::__viaddmax_s16x2_relu(__a_u[__i], __b_u[__i], __c_u[__i]);
  }
  return __result_u;
}

template <::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __viaddmin_relu_16bit_x2(
  const ::cuda::std::simd::__array_u32_t<_Np>& __a_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __b_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __c_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::__viaddmin_s16x2_relu(__a_u[__i], __b_u[__i], __c_u[__i]);
  }
  return __result_u;
}

template <::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __viaddmax_relu_32bit(
  const ::cuda::std::simd::__array_u32_t<_Np>& __a_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __b_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __c_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = static_cast<unsigned>(
      ::__viaddmax_s32_relu(static_cast<int>(__a_u[__i]), static_cast<int>(__b_u[__i]), static_cast<int>(__c_u[__i])));
  }
  return __result_u;
}

template <::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __viaddmin_relu_32bit(
  const ::cuda::std::simd::__array_u32_t<_Np>& __a_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __b_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __c_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = static_cast<unsigned>(
      ::__viaddmin_s32_relu(static_cast<int>(__a_u[__i]), static_cast<int>(__b_u[__i]), static_cast<int>(__c_u[__i])));
  }
  return __result_u;
}

#  endif // _CCCL_HAS_SIMD_ADD_MIN_MAX()

#  if _CCCL_HAS_SIMD_MIN_MAX_RELU()

#    if _CCCL_HAS_SIMD_8BIT_PTX()

template <::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __vmax_relu_8bit_x4(
  const ::cuda::std::simd::__array_u32_t<_Np>& __lhs_u, const ::cuda::std::simd::__array_u32_t<_Np>& __rhs_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::cuda::simd::__vmax_relu_s8x4(__lhs_u[__i], __rhs_u[__i]);
  }
  return __result_u;
}

template <::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __vmin_relu_8bit_x4(
  const ::cuda::std::simd::__array_u32_t<_Np>& __lhs_u, const ::cuda::std::simd::__array_u32_t<_Np>& __rhs_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::cuda::simd::__vmin_relu_s8x4(__lhs_u[__i], __rhs_u[__i]);
  }
  return __result_u;
}

#    endif // _CCCL_HAS_SIMD_8BIT_PTX()

template <::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __vmax_relu_16bit_x2(
  const ::cuda::std::simd::__array_u32_t<_Np>& __lhs_u, const ::cuda::std::simd::__array_u32_t<_Np>& __rhs_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::__vimax_s16x2_relu(__lhs_u[__i], __rhs_u[__i]);
  }
  return __result_u;
}

template <::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __vmin_relu_16bit_x2(
  const ::cuda::std::simd::__array_u32_t<_Np>& __lhs_u, const ::cuda::std::simd::__array_u32_t<_Np>& __rhs_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::__vimin_s16x2_relu(__lhs_u[__i], __rhs_u[__i]);
  }
  return __result_u;
}

template <::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __vmax3_relu_16bit_x2(
  const ::cuda::std::simd::__array_u32_t<_Np>& __a_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __b_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __c_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::__vimax3_s16x2_relu(__a_u[__i], __b_u[__i], __c_u[__i]);
  }
  return __result_u;
}

template <::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::simd::__array_u32_t<_Np> __vmin3_relu_16bit_x2(
  const ::cuda::std::simd::__array_u32_t<_Np>& __a_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __b_u,
  const ::cuda::std::simd::__array_u32_t<_Np>& __c_u) noexcept
{
  ::cuda::std::simd::__array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::__vimin3_s16x2_relu(__a_u[__i], __b_u[__i], __c_u[__i]);
  }
  return __result_u;
}

#  endif // _CCCL_HAS_SIMD_MIN_MAX_RELU()

_CCCL_END_NAMESPACE_CUDA_SIMD

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION()
#endif // _CUDA___SIMD_SIMD_INTRINSICS_ARRAY_H
