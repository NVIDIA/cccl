//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___NUMERIC_CLMUL_H
#define _CUDA_STD___NUMERIC_CLMUL_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__bit/bit_repeat.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__numeric/wide_result.h>
#include <cuda/std/__type_traits/is_unsigned_integer.h>
#include <cuda/std/__type_traits/make_nbit_int.h>
#include <cuda/std/__type_traits/num_bits.h>
#include <cuda/std/cstdint>

#include <nv/target>

#if _CCCL_HAS_BUILTIN(__builtin_elementwise_clmul)
#  define _CCCL_BUILTIN_ELEMENTWISE_CLMUL(...) __builtin_elementwise_clmul(__VA_ARGS__)
#endif // _CCCL_HAS_BUILTIN(__builtin_elementwise_clmul)

// nvcc doesn't implement __builtin_elementwise_clmul.
#if _CCCL_CUDA_COMPILER(NVCC)
#  undef _CCCL_BUILTIN_ELEMENTWISE_CLMUL
#endif // _CCCL_CUDA_COMPILER(NVCC)

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

#if !_CCCL_TILE_COMPILATION()
// Multiply groups of bits whose positions have the same residue modulo the stride. Each integer
// product counts terms of the polynomial product in separate bit fields. Keep their parity bits.
// For 16- and 32-bit operands the largest counts are six and eight, fitting in three and four bits.
template <class _Result, class _Tp>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _Result __clmul_interleaved(const _Tp __x, const _Tp __y) noexcept
{
  constexpr int __nbits  = __num_bits_v<_Tp>;
  constexpr int __stride = __nbits == 8 ? 2 : (__nbits == 16 ? 3 : 4);

  using _Word _CCCL_NODEBUG   = __make_nbit_uint_t<__nbits <= 32 ? 32 : 64>;
  constexpr auto __mask       = ::cuda::std::bit_repeat(_Result{1}, __stride);
  constexpr auto __input_mask = static_cast<_Word>(__mask);

  _Result __product = 0;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __k = 0; __k < __stride; ++__k)
  {
    _Result __partial = 0;

    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < __stride; ++__i)
    {
      const int __j  = (__k + __stride - __i) % __stride;
      const auto __a = __x & (__input_mask << __i);
      const auto __b = __y & (__input_mask << __j);
      __partial ^= _Result{__a} * __b;
    }
    __product |= __partial & (__mask << __k);
  }
  return __product;
}

template <class _Tp>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr wide_result<_Tp>
__widening_clmul_impl_generic(const _Tp __x, const _Tp __y) noexcept
{
  constexpr int __nbits = __num_bits_v<_Tp>;

  if constexpr (__nbits == 8)
  {
    // Limit each group to three multiplier bits so its count fits in two bits.
    const auto __partial = ::cuda::std::__clmul_interleaved<uint32_t>(__x, static_cast<_Tp>(__y & 0x3fu));
    const auto __product = __partial ^ (__x * (__y & 0x40u)) ^ (__x * (__y & 0x80u));
    return {static_cast<_Tp>(__product >> __nbits), static_cast<_Tp>(__product)};
  }
  else if constexpr (__nbits <= 32)
  {
    using _Wide _CCCL_NODEBUG = __make_nbit_uint_t<2 * __nbits>;
    const auto __product      = ::cuda::std::__clmul_interleaved<_Wide>(__x, __y);
    return {static_cast<_Tp>(__product >> __nbits), static_cast<_Tp>(__product)};
  }
  else
  {
    constexpr int __half      = __num_bits_v<_Tp> / 2;
    using _Half _CCCL_NODEBUG = __make_nbit_uint_t<__half>;

    const auto __x_lo = static_cast<_Half>(__x);
    const auto __x_hi = static_cast<_Half>(__x >> __half);
    const auto __y_lo = static_cast<_Half>(__y);
    const auto __y_hi = static_cast<_Half>(__y >> __half);

    // Karatsuba obtains the XOR of the cross products with one additional half-width multiply.
    const auto __ll    = ::cuda::std::__widening_clmul_impl_generic(__x_lo, __y_lo);
    const auto __hh    = ::cuda::std::__widening_clmul_impl_generic(__x_hi, __y_hi);
    const auto __mixed = ::cuda::std::__widening_clmul_impl_generic(__x_lo ^ __x_hi, __y_lo ^ __y_hi);
    const auto __midlo = __mixed.low() ^ __ll.low() ^ __hh.low() ^ __ll.high();
    const auto __midhi = __mixed.high() ^ __ll.high() ^ __hh.high() ^ __hh.low();
    return {(_Tp{__hh.high()} << __half) | __midhi, (_Tp{__midlo} << __half) | __ll.low()};
  }
}

template <class _Tp>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _Tp __clmul_impl_generic(const _Tp __x, const _Tp __y) noexcept
{
  constexpr auto __nbits = __num_bits_v<_Tp>;

  if constexpr (__nbits == 8)
  {
    _Tp __ret = 0;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = __nbits - 1; __i >= 0; --__i)
    {
      __ret = static_cast<_Tp>((__ret << 1) ^ (((__y >> __i) & 1) ? __x : 0));
    }
    return __ret;
  }
  else if constexpr (__nbits <= 64)
  {
    // For 64-bit operands, sixteen terms first coincide at bit 60. The carry into bit 64 is discarded.
    using _Word _CCCL_NODEBUG = __make_nbit_uint_t<__nbits <= 32 ? 32 : 64>;
    return static_cast<_Tp>(::cuda::std::__clmul_interleaved<_Word>(__x, __y));
  }
  else
  {
    constexpr int __half      = __nbits / 2;
    using _Half _CCCL_NODEBUG = __make_nbit_uint_t<__half>;

    const auto __x_lo = static_cast<_Half>(__x);
    const auto __x_hi = static_cast<_Half>(__x >> __half);
    const auto __y_lo = static_cast<_Half>(__y);
    const auto __y_hi = static_cast<_Half>(__y >> __half);

    const auto __ll = ::cuda::std::__widening_clmul_impl_generic(__x_lo, __y_lo);
    const auto __lh = ::cuda::std::__clmul_impl_generic(__x_lo, __y_hi);
    const auto __hl = ::cuda::std::__clmul_impl_generic(__x_hi, __y_lo);
    return (_Tp{__ll.high() ^ __lh ^ __hl} << __half) | __ll.low();
  }
}

#endif // !_CCCL_TILE_COMPILATION()

#if __cccl_ptx_isa >= 930 && !_CCCL_TILE_COMPILATION()
[[nodiscard]] _CCCL_CONST
  _CCCL_DEVICE_API inline uint64_t __clmad64_lo(const uint64_t __x, const uint64_t __y, const uint64_t __a) noexcept
{
  uint64_t __ret;
  asm("clmad.lo.u64 %0, %1, %2, %3;" : "=l"(__ret) : "l"(__x), "l"(__y), "l"(__a));
  return __ret;
}

[[nodiscard]] _CCCL_CONST _CCCL_DEVICE_API inline uint64_t
__clmad64_hi(const uint64_t __x, const uint64_t __y, const uint64_t __a) noexcept
{
  uint64_t __ret;
  asm("clmad.hi.u64 %0, %1, %2, %3;" : "=l"(__ret) : "l"(__x), "l"(__y), "l"(__a));
  return __ret;
}

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_NVHPC(nodiscard_doesnt_apply)

template <bool _Widen, class _Tp>
[[nodiscard]] _CCCL_DEVICE_API auto __clmul_impl_sm80(const _Tp __x, const _Tp __y) noexcept
{
  constexpr int __nbits = __num_bits_v<_Tp>;

  if constexpr (__nbits <= 64)
  {
    const auto __lo = ::cuda::std::__clmad64_lo(__x, __y, 0);
    if constexpr (!_Widen)
    {
      return static_cast<_Tp>(__lo);
    }
    else if constexpr (__nbits == 64)
    {
      return wide_result<_Tp>{::cuda::std::__clmad64_hi(__x, __y, 0), __lo};
    }
    else
    {
      return wide_result<_Tp>{static_cast<_Tp>(__lo >> __nbits), static_cast<_Tp>(__lo)};
    }
  }
  else
  {
    static_assert(__nbits == 128, "Unsupported unsigned integer width");
    const auto __x_lo = static_cast<uint64_t>(__x);
    const auto __x_hi = static_cast<uint64_t>(__x >> 64);
    const auto __y_lo = static_cast<uint64_t>(__y);
    const auto __y_hi = static_cast<uint64_t>(__y >> 64);

    const auto __limb0 = ::cuda::std::__clmad64_lo(__x_lo, __y_lo, 0);
    const auto __ll_hi = ::cuda::std::__clmad64_hi(__x_lo, __y_lo, 0);

    if constexpr (!_Widen)
    {
      // Both cross products start at bit 64.
      auto __limb1 = ::cuda::std::__clmad64_lo(__x_hi, __y_lo, __ll_hi);
      __limb1      = ::cuda::std::__clmad64_lo(__x_lo, __y_hi, __limb1);
      return (_Tp{__limb1} << 64) | __limb0;
    }
    else
    {
      // Fold the overlap into the accumulators of the third Karatsuba product.
      const auto __hh_lo   = ::cuda::std::__clmad64_lo(__x_hi, __y_hi, 0);
      const auto __limb3   = ::cuda::std::__clmad64_hi(__x_hi, __y_hi, 0);
      const auto __overlap = __ll_hi ^ __hh_lo;
      const auto __x_mix   = __x_lo ^ __x_hi;
      const auto __y_mix   = __y_lo ^ __y_hi;
      const auto __limb1   = ::cuda::std::__clmad64_lo(__x_mix, __y_mix, __overlap ^ __limb0);
      const auto __limb2   = ::cuda::std::__clmad64_hi(__x_mix, __y_mix, __overlap ^ __limb3);
      return wide_result<_Tp>{(_Tp{__limb3} << 64) | __limb2, (_Tp{__limb1} << 64) | __limb0};
    }
  }
}

_CCCL_DIAG_POP
#endif // __cccl_ptx_isa >= 930 && !_CCCL_TILE_COMPILATION()

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__cccl_is_unsigned_integer_v<_Tp>)
[[nodiscard]] _CCCL_API constexpr wide_result<_Tp> widening_clmul(const _Tp __x, const _Tp __y) noexcept
{
#if _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION()
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
#  if __cccl_ptx_isa >= 930
    if constexpr (sizeof(_Tp) >= sizeof(uint32_t))
    {
      NV_IF_TARGET(NV_PROVIDES_SM_80, (return ::cuda::std::__clmul_impl_sm80<true>(__x, __y);))
    }
#  endif // __cccl_ptx_isa >= 930
    NV_IF_TARGET(NV_IS_DEVICE, (return ::cuda::std::__widening_clmul_impl_generic(__x, __y);))
  }
#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION()

#ifdef _CCCL_BUILTIN_ELEMENTWISE_CLMUL
  constexpr int __nbits = __num_bits_v<_Tp>;
  if constexpr (__nbits <= (_CCCL_HAS_INT128() ? 64 : 32))
  {
    using _Wide _CCCL_NODEBUG = __make_nbit_uint_t<2 * __nbits>;
    const auto __product      = _CCCL_BUILTIN_ELEMENTWISE_CLMUL(_Wide{__x}, _Wide{__y});
    return {static_cast<_Tp>(__product >> __nbits), static_cast<_Tp>(__product)};
  }
  else
  {
    constexpr int __half      = __nbits / 2;
    using _Half _CCCL_NODEBUG = __make_nbit_uint_t<__half>;
    const _Tp __x_lo          = static_cast<_Half>(__x);
    const _Tp __y_lo          = static_cast<_Half>(__y);
    const _Tp __x_hi          = __x >> __half;
    const _Tp __y_hi          = __y >> __half;

    // Each half-width product fits in _Tp, including the mixed product in Karatsuba's identity.
    const auto __ll  = _CCCL_BUILTIN_ELEMENTWISE_CLMUL(__x_lo, __y_lo);
    const auto __hh  = _CCCL_BUILTIN_ELEMENTWISE_CLMUL(__x_hi, __y_hi);
    const auto __mid = _CCCL_BUILTIN_ELEMENTWISE_CLMUL(__x_lo ^ __x_hi, __y_lo ^ __y_hi) ^ __ll ^ __hh;
    return {__hh ^ (__mid >> __half), __ll ^ (__mid << __half)};
  }
#else // ^^^ _CCCL_BUILTIN_ELEMENTWISE_CLMUL ^^^ / vvv !_CCCL_BUILTIN_ELEMENTWISE_CLMUL vvv
  return ::cuda::std::__widening_clmul_impl_generic(__x, __y);
#endif // ^^^ !_CCCL_BUILTIN_ELEMENTWISE_CLMUL ^^^
}

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__cccl_is_unsigned_integer_v<_Tp>)
[[nodiscard]] _CCCL_API constexpr _Tp clmul(const _Tp __x, const _Tp __y) noexcept
{
#if _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION()
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
#  if __cccl_ptx_isa >= 930
    if constexpr (sizeof(_Tp) >= sizeof(uint64_t))
    {
      NV_IF_TARGET(NV_PROVIDES_SM_80, (return ::cuda::std::__clmul_impl_sm80<false>(__x, __y);))
    }
#  endif // __cccl_ptx_isa >= 930
    NV_IF_TARGET(NV_IS_DEVICE, (return ::cuda::std::__clmul_impl_generic(__x, __y);))
  }
#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION()

#ifdef _CCCL_BUILTIN_ELEMENTWISE_CLMUL
  return _CCCL_BUILTIN_ELEMENTWISE_CLMUL(__x, __y);
#else // ^^^ _CCCL_BUILTIN_ELEMENTWISE_CLMUL ^^^ / vvv !_CCCL_BUILTIN_ELEMENTWISE_CLMUL vvv
  return ::cuda::std::__clmul_impl_generic(__x, __y);
#endif // ^^^ !_CCCL_BUILTIN_ELEMENTWISE_CLMUL ^^^
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___NUMERIC_CLMUL_H
