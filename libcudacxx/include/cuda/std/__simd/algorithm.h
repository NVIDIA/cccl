//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___SIMD_ALGORITHM_H
#define _CUDA_STD___SIMD_ALGORITHM_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__algorithm/clamp.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/totally_ordered.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/simd.h>
#include <cuda/std/__simd/basic_mask.h>
#include <cuda/std/__simd/basic_vec.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__utility/pair.h>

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

_CCCL_BEGIN_NAMESPACE_CUDA_STD_SIMD

// [simd.alg], algorithms

template <typename _Vec>
struct __clamp_generator
{
  using __result_t = typename _Vec::value_type;

  const _Vec& __v;
  const _Vec& __lo;
  const _Vec& __hi;

  template <typename _Ip>
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr __result_t operator()(_Ip) const noexcept
  {
    return ::cuda::std::clamp(__v[_Ip::value], __lo[_Ip::value], __hi[_Ip::value]);
  }
};

_CCCL_TEMPLATE(typename _Tp, typename _Abi)
_CCCL_REQUIRES(totally_ordered<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto
min(const basic_vec<_Tp, _Abi>& __a, const basic_vec<_Tp, _Abi>& __b) noexcept
{
  return __simd_min_impl(__a, __b); // ADL
}

_CCCL_TEMPLATE(typename _Tp, typename _Abi)
_CCCL_REQUIRES(totally_ordered<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto
max(const basic_vec<_Tp, _Abi>& __a, const basic_vec<_Tp, _Abi>& __b) noexcept
{
  return __simd_max_impl(__a, __b); // ADL
}

_CCCL_TEMPLATE(typename _Tp, typename _Abi)
_CCCL_REQUIRES(totally_ordered<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr pair<basic_vec<_Tp, _Abi>, basic_vec<_Tp, _Abi>>
minmax(const basic_vec<_Tp, _Abi>& __a, const basic_vec<_Tp, _Abi>& __b) noexcept
{
  using __result_t = pair<basic_vec<_Tp, _Abi>, basic_vec<_Tp, _Abi>>;
  return __result_t{::cuda::std::simd::min(__a, __b), ::cuda::std::simd::max(__a, __b)};
}

_CCCL_TEMPLATE(typename _Tp, typename _Abi)
_CCCL_REQUIRES(totally_ordered<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto
clamp(const basic_vec<_Tp, _Abi>& __v, const basic_vec<_Tp, _Abi>& __lo, const basic_vec<_Tp, _Abi>& __hi) noexcept
{
  using __vec_t = basic_vec<_Tp, _Abi>;
  return __vec_t{__clamp_generator<__vec_t>{__v, __lo, __hi}};
}

// Scalar select
template <typename _Tp, typename _Up>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto select(const bool __c, const _Tp& __a, const _Up& __b)
  -> remove_cvref_t<decltype(__c ? __a : __b)>
{
  return __c ? __a : __b;
}

// Mask-based select: dispatches to the hidden-friend __simd_select_impl via ADL
template <size_t _Bytes, typename _Abi, typename _Tp, typename _Up>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto
select(const basic_mask<_Bytes, _Abi>& __c, const _Tp& __a, const _Up& __b) noexcept
  -> decltype(__simd_select_impl(__c, __a, __b))
{
  return __simd_select_impl(__c, __a, __b);
}

_CCCL_END_NAMESPACE_CUDA_STD_SIMD

#ifdef _LIBCUDACXX_POP_MACRO_max
#  pragma pop_macro("max")
#  undef _LIBCUDACXX_POP_MACRO_max
#endif // defined(_LIBCUDACXX_POP_MACRO_max)
#ifdef _LIBCUDACXX_POP_MACRO_min
#  pragma pop_macro("min")
#  undef _LIBCUDACXX_POP_MACRO_min
#endif // defined(_LIBCUDACXX_POP_MACRO_min)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___SIMD_ALGORITHM_H
