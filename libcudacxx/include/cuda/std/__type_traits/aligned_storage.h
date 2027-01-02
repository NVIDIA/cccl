//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___TYPE_TRAITS_ALIGNED_STORAGE_H
#define _CUDA_STD___TYPE_TRAITS_ALIGNED_STORAGE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/type_list.h>
#include <cuda/std/cstddef>

#include <cuda/std/__cccl/prologue.h>

#if !_CCCL_CUDA_COMPILER(NVRTC)
#  define _CCCL_PREFERRED_ALIGNOF(_Tp) __alignof(_Tp)
#else // ^^^ !_CCCL_CUDA_COMPILER(NVRTC) ^^^ / vvv _CCCL_CUDA_COMPILER(NVRTC) vvv
#  define _CCCL_PREFERRED_ALIGNOF(_Tp) alignof(_Tp)
#endif // ^^^^ _CCCL_CUDA_COMPILER(NVRTC) ^^^

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class _Tp>
struct __align_type
{
  static const size_t value = _CCCL_PREFERRED_ALIGNOF(_Tp);
  using type                = _Tp;
};

struct __struct_double
{
  long double __lx;
};
struct __struct_double4
{
  double __lx[4];
};

using __all_types _CCCL_NODEBUG =
  __type_list<__align_type<unsigned char>,
              __align_type<unsigned short>,
              __align_type<unsigned int>,
              __align_type<unsigned long>,
              __align_type<unsigned long long>,
              __align_type<double>,
              __align_type<long double>,
              __align_type<__struct_double>,
              __align_type<__struct_double4>,
              __align_type<int*>>;

template <size_t _Align>
struct _CCCL_ALIGNAS(_Align) __fallback_overaligned
{
  static const size_t value = _Align;
  using type                = __fallback_overaligned;
};

template <size_t _Align>
struct __has_align
{
  template <class _Ty>
  using __call _CCCL_NODEBUG = bool_constant<_Align == _Ty::value>;
};

template <class _TL, size_t _Align>
struct __find_pod
    : public __type_front<__type_find_if<__type_push_back<_TL, __fallback_overaligned<_Align>>, __has_align<_Align>>>
{};

_CCCL_API constexpr size_t __select_align_fn_2_(size_t __len, size_t __min, size_t __max)
{
  return __len < __max ? __min : __max;
}

_CCCL_API constexpr size_t __select_align_fn_(size_t __len, size_t __a1, size_t __a2)
{
  return ::cuda::std::__select_align_fn_2_(__len, __a2 < __a1 ? __a2 : __a1, __a1 < __a2 ? __a2 : __a1);
}

template <class... _Tys>
_CCCL_API constexpr size_t __find_max_align_fn(size_t __len, __type_list<_Tys...>*) noexcept
{
  size_t __result = 0;
  ((__result = ::cuda::std::__select_align_fn_(__len, __result, _Tys::value)), ...);
  return __result;
}

template <class _TL, size_t _Len>
struct __find_max_align
    : public integral_constant<size_t, ::cuda::std::__find_max_align_fn(_Len, static_cast<_TL*>(nullptr))>
{};

template <size_t _Len, size_t _Align = __find_max_align<__all_types, _Len>::value>
struct _CCCL_DEPRECATED_IN_CXX23 _CCCL_TYPE_VISIBILITY_DEFAULT aligned_storage
{
  using _Aligner _CCCL_NODEBUG = typename __find_pod<__all_types, _Align>::type;
  union type
  {
    _Aligner __align;
    unsigned char __data[(_Len + _Align - 1) / _Align * _Align];
  };
};

_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG

template <size_t _Len, size_t _Align = __find_max_align<__all_types, _Len>::value>
using aligned_storage_t _CCCL_NODEBUG _CCCL_DEPRECATED_IN_CXX23 = typename aligned_storage<_Len, _Align>::type;

#define _CREATE_ALIGNED_STORAGE_SPECIALIZATION(n)               \
  template <size_t _Len>                                        \
  struct _CCCL_TYPE_VISIBILITY_DEFAULT aligned_storage<_Len, n> \
  {                                                             \
    struct _CCCL_ALIGNAS(n) type                                \
    {                                                           \
      unsigned char __lx[(_Len + n - 1) / n * n];               \
    };                                                          \
  }

_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x1);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x2);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x4);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x8);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x10);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x20);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x40);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x80);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x100);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x200);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x400);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x800);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x1000);
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x2000);
// PE/COFF does not support alignment beyond 8192 (=0x2000)
#ifndef _WIN32
_CREATE_ALIGNED_STORAGE_SPECIALIZATION(0x4000);
#endif // !defined(_WIN32)

#undef _CREATE_ALIGNED_STORAGE_SPECIALIZATION

_CCCL_SUPPRESS_DEPRECATED_POP

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___TYPE_TRAITS_ALIGNED_STORAGE_H
