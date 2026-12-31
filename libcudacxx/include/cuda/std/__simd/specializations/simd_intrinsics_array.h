//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___SIMD_SPECIALIZATIONS_SIMD_INTRINSICS_ARRAY_H
#define _CUDA_STD___SIMD_SPECIALIZATIONS_SIMD_INTRINSICS_ARRAY_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__cmath/ceil_div.h>
#include <cuda/std/__bit/bit_cast.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__cstring/memcpy.h>
#include <cuda/std/__fwd/simd.h>
#include <cuda/std/__memory/assume_aligned.h>
#include <cuda/std/__simd/abi.h>
#include <cuda/std/__simd/specializations/fixed_size_storage.h>
#include <cuda/std/__simd/specializations/simd_intrinsics.h>
#include <cuda/std/__type_traits/is_unsigned.h>
#include <cuda/std/array>
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_SIMD

//----------------------------------------------------------------------------------------------------------------------
// conversion utilities

template <typename _SimdStorage>
inline constexpr size_t __simd_storage_size_u32 = 0;

template <typename _Tp, __simd_size_type _Np>
inline constexpr size_t __simd_storage_size_u32<__simd_storage<_Tp, __fixed_size<_Np>>> =
  ::cuda::ceil_div(_Np, sizeof(uint32_t) / sizeof(_Tp));

template <size_t _Np>
using __array_u32_t _CCCL_NODEBUG = array<uint32_t, _Np>;

template <typename _SimdStorage>
using __simd_storage_u32_t _CCCL_NODEBUG = __array_u32_t<__simd_storage_size_u32<_SimdStorage>>;

template <typename _SimdStorage>
inline constexpr size_t __simd_storage_data_bytes = 0;

template <typename _Tp, __simd_size_type _Np>
inline constexpr size_t __simd_storage_data_bytes<__simd_storage<_Tp, __fixed_size<_Np>>> = _Np * sizeof(_Tp);

// By default, copy all SIMD lanes. For cases with element size = 16-bit, it is possible to exclude the last SIMD lane
// from the copy to generate better code
template <size_t _PairCount = 0, typename _SimdStorage>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto __to_unsigned_storage(const _SimdStorage& __s) noexcept
{
  constexpr size_t __lane_bytes = __simd_storage_data_bytes<_SimdStorage>;
  if constexpr (_PairCount != 0)
  {
    static_assert(sizeof(typename _SimdStorage::value_type) == sizeof(uint16_t));
    static_assert(_PairCount == __lane_bytes / sizeof(uint32_t));
    __array_u32_t<_PairCount> __tmp{};
    // cuda::std::assume_aligned generates local memory on SM90
    ::cuda::std::memcpy(__tmp.data(), __s.__data, _PairCount * sizeof(uint32_t));
    return __tmp;
  }
  else
  {
    __simd_storage_u32_t<_SimdStorage> __tmp{};
    const auto __input_data = ::cuda::std::assume_aligned<alignof(_SimdStorage)>(__s.__data);
    ::cuda::std::memcpy(__tmp.data(), __input_data, __lane_bytes);
    return __tmp;
  }
}

// By default, copy all SIMD lanes. For cases with element size = 16-bit, it is possible to exclude the last SIMD lane
// from the copy to generate better code
template <typename _SimdStorage, size_t _Words>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _SimdStorage
__copy_from_unsigned_storage(const __array_u32_t<_Words>& __tmp) noexcept
{
  constexpr size_t __lane_bytes = __simd_storage_data_bytes<_SimdStorage>;
  if constexpr (sizeof(typename _SimdStorage::value_type) == sizeof(uint16_t)
                && _Words == __lane_bytes / sizeof(uint32_t))
  {
    __array_u32_t<sizeof(_SimdStorage) / sizeof(uint32_t)> __words{};
    ::cuda::std::memcpy(__words.data(), __tmp.data(), _Words * sizeof(uint32_t));
    return ::cuda::std::bit_cast<_SimdStorage>(__words);
  }
  else
  {
    static_assert(_Words * sizeof(uint32_t) >= __lane_bytes);
    _SimdStorage __result{};
    const auto __result_ptr = ::cuda::std::assume_aligned<alignof(_SimdStorage)>(__result.__data);
    ::cuda::std::memcpy(__result_ptr, __tmp.data(), __lane_bytes);
    return __result;
  }
}

//----------------------------------------------------------------------------------------------------------------------
// device-only functions

#if _CCCL_CUDA_COMPILATION()

template <size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API constexpr __array_u32_t<_Np>
__vadd_16bit_x2(const __array_u32_t<_Np>& __lhs_u, const __array_u32_t<_Np>& __rhs_u) noexcept
{
  __array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::cuda::std::simd::__vadd_16x2(__lhs_u[__i], __rhs_u[__i]);
  }
  return __result_u;
}

template <size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API constexpr __array_u32_t<_Np>
__vsub_16bit_x2(const __array_u32_t<_Np>& __lhs_u, const __array_u32_t<_Np>& __rhs_u) noexcept
{
  __array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::cuda::std::simd::__vsub_16x2(__lhs_u[__i], __rhs_u[__i]);
  }
  return __result_u;
}

#  if _CCCL_HAS_SIMD_8BIT()

template <size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API constexpr __array_u32_t<_Np>
__vadd_8bit_x4(const __array_u32_t<_Np>& __lhs_u, const __array_u32_t<_Np>& __rhs_u) noexcept
{
  __array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::cuda::std::simd::__vadd_8x4(__lhs_u[__i], __rhs_u[__i]);
  }
  return __result_u;
}

template <size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API constexpr __array_u32_t<_Np>
__vsub_8bit_x4(const __array_u32_t<_Np>& __lhs_u, const __array_u32_t<_Np>& __rhs_u) noexcept
{
  __array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < _Np; ++__i)
  {
    __result_u[__i] = ::cuda::std::simd::__vsub_8x4(__lhs_u[__i], __rhs_u[__i]);
  }
  return __result_u;
}

#  endif // _CCCL_HAS_SIMD_8BIT()

//----------------------------------------------------------------------------------------------------------------------
// SIMD Packed Integer Min over Array<uint32_t, N>

template <typename _Tp, size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API __array_u32_t<_Np>
__vmin_16bit_x2(const __array_u32_t<_Np>& __lhs_u, const __array_u32_t<_Np>& __rhs_u) noexcept
{
  static_assert(sizeof(_Tp) == 2, "Unsupported element type");
  __array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::cuda::std::simd::__vmin_u16x2(__lhs_u[__i], __rhs_u[__i]);
    }
    else
    {
      __result_u[__i] = ::cuda::std::simd::__vmin_s16x2(__lhs_u[__i], __rhs_u[__i]);
    }
  }
  return __result_u;
}

#  if _CCCL_HAS_SIMD_8BIT()

template <typename _Tp, size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API __array_u32_t<_Np>
__vmin_8bit_x4(const __array_u32_t<_Np>& __lhs_u, const __array_u32_t<_Np>& __rhs_u) noexcept
{
  static_assert(sizeof(_Tp) == 1, "Unsupported element type");
  __array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::cuda::std::simd::__vmin_u8x4(__lhs_u[__i], __rhs_u[__i]);
    }
    else
    {
      __result_u[__i] = ::cuda::std::simd::__vmin_s8x4(__lhs_u[__i], __rhs_u[__i]);
    }
  }
  return __result_u;
}

#  endif // _CCCL_HAS_SIMD_8BIT()

//----------------------------------------------------------------------------------------------------------------------
// SIMD Packed Integer Max over Array<uint32_t, N>

template <typename _Tp, size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API __array_u32_t<_Np>
__vmax_16bit_x2(const __array_u32_t<_Np>& __lhs_u, const __array_u32_t<_Np>& __rhs_u) noexcept
{
  static_assert(sizeof(_Tp) == 2, "Unsupported element type");
  __array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::cuda::std::simd::__vmax_u16x2(__lhs_u[__i], __rhs_u[__i]);
    }
    else
    {
      __result_u[__i] = ::cuda::std::simd::__vmax_s16x2(__lhs_u[__i], __rhs_u[__i]);
    }
  }
  return __result_u;
}

#  if _CCCL_HAS_SIMD_8BIT()

template <typename _Tp, size_t _Np>
[[nodiscard]] _CCCL_DEVICE_API __array_u32_t<_Np>
__vmax_8bit_x4(const __array_u32_t<_Np>& __lhs_u, const __array_u32_t<_Np>& __rhs_u) noexcept
{
  static_assert(sizeof(_Tp) == 1, "Unsupported element type");
  __array_u32_t<_Np> __result_u;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (size_t __i = 0; __i < _Np; ++__i)
  {
    if constexpr (is_unsigned_v<_Tp>)
    {
      __result_u[__i] = ::cuda::std::simd::__vmax_u8x4(__lhs_u[__i], __rhs_u[__i]);
    }
    else
    {
      __result_u[__i] = ::cuda::std::simd::__vmax_s8x4(__lhs_u[__i], __rhs_u[__i]);
    }
  }
  return __result_u;
}

#  endif // _CCCL_HAS_SIMD_8BIT()
#endif // _CCCL_CUDA_COMPILATION()

_CCCL_END_NAMESPACE_CUDA_STD_SIMD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___SIMD_SPECIALIZATIONS_SIMD_INTRINSICS_ARRAY_H
