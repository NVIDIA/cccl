//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDA__TYPE_TRAITS_IS_TRIVIALLY_COPYABLE_H
#define __CUDA__TYPE_TRAITS_IS_TRIVIALLY_COPYABLE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__fwd/complex.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/array.h>
#include <cuda/std/__fwd/complex.h>
#include <cuda/std/__fwd/pair.h>
#include <cuda/std/__fwd/tuple.h>
#include <cuda/std/__type_traits/aggregate_members_all_of.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_aggregate.h>
#include <cuda/std/__type_traits/is_assignable.h>
#include <cuda/std/__type_traits/is_constructible.h>
#include <cuda/std/__type_traits/is_copy_constructible.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_trivially_copy_constructible.h>
#include <cuda/std/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__type_traits/is_trivially_destructible.h>
#include <cuda/std/__type_traits/remove_cv.h>
#include <cuda/std/__utility/integer_sequence.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

template <typename _Tp>
[[nodiscard]] _CCCL_NODEBUG_API _CCCL_CONSTEVAL bool __is_trivially_copyable_impl() noexcept;

template <typename _Tp>
inline constexpr bool __is_trivially_copyable_v = ::cuda::__is_trivially_copyable_impl<_Tp>();

#if _CCCL_HAS_NVFP16()

// __half is a forward declaration, cuda::std::is_trivially_copyable_v needs a complete type
template <>
inline constexpr bool __is_trivially_copyable_v<::__half> = true;

template <>
inline constexpr bool __is_trivially_copyable_v<::__half2> = true;

#endif // _CCCL_HAS_NVFP16()

#if _CCCL_HAS_NVBF16()

// __nv_bfloat16 is a forward declaration, cuda::std::is_trivially_copyable_v needs a complete type
template <>
inline constexpr bool __is_trivially_copyable_v<::__nv_bfloat16> = true;
template <>
inline constexpr bool __is_trivially_copyable_v<::__nv_bfloat162> = true;

#endif // _CCCL_HAS_NVBF16()

template <typename _Tp>
inline constexpr bool __is_trivially_copyable_v<_Tp[]> = __is_trivially_copyable_v<_Tp>;

template <typename _Tp, ::cuda::std::size_t _Size>
inline constexpr bool __is_trivially_copyable_v<_Tp[_Size]> = __is_trivially_copyable_v<_Tp>;

template <typename _Tp, ::cuda::std::size_t _Size>
inline constexpr bool __is_trivially_copyable_v<::cuda::std::array<_Tp, _Size>> = __is_trivially_copyable_v<_Tp>;

template <typename _T1, typename _T2>
inline constexpr bool __is_trivially_copyable_v<::cuda::std::pair<_T1, _T2>> =
  __is_trivially_copyable_v<_T1> && __is_trivially_copyable_v<_T2>;

template <typename... _Ts>
inline constexpr bool __is_trivially_copyable_v<::cuda::std::tuple<_Ts...>> = (__is_trivially_copyable_v<_Ts> && ...);

template <typename _Tp>
inline constexpr bool __is_trivially_copyable_v<complex<_Tp>> = true;

template <typename _Tp>
inline constexpr bool __is_trivially_copyable_v<::cuda::std::complex<_Tp>> = true;

template <typename _Tp>
using __is_trivially_copyable_callable _CCCL_NODEBUG = ::cuda::std::bool_constant<__is_trivially_copyable_v<_Tp>>;

#if _CCCL_COMPILER(MSVC)
// MSVC can select the copy constructor even when both constructors are present. Deduce the
// return type to require a move assignment that an assignment template alone cannot supply.
template <typename _Tp, typename _Up>
_CCCL_NODEBUG_API _CCCL_CONSTEVAL auto __match_move_assignment(_Up (_Tp::*)(_Tp&&)) -> ::cuda::std::is_same<_Up, _Tp&>;

template <typename _Tp>
_CCCL_NODEBUG_API _CCCL_CONSTEVAL auto __has_move_assignment(int)
  -> decltype(::cuda::__match_move_assignment<_Tp>(&_Tp::operator=));

#else // ^^^^ _CCCL_COMPILER(MSVC) / vvvv !_CCCL_COMPILER(MSVC) vvvv

template <typename _Tp>
_CCCL_NODEBUG_API _CCCL_CONSTEVAL auto __has_move_assignment(int)
  -> decltype(static_cast<_Tp& (_Tp::*)(_Tp&&)>(&_Tp::operator=), ::cuda::std::true_type{});

// A user-declared copy or move assignment suppresses the implicit move constructor. This argument can
// call a copy constructor alone. Adding a move constructor makes the call ill-formed.
template <typename _Tp>
struct __aggregate_copy_or_move
{
  _CCCL_NODEBUG_API _CCCL_CONSTEVAL operator _Tp&() const;
  operator _Tp&&() const = delete;
};
#endif // ^^^^ !_CCCL_COMPILER(MSVC)

template <typename>
_CCCL_NODEBUG_API _CCCL_CONSTEVAL auto __has_move_assignment(...) -> ::cuda::std::false_type;

template <typename _Tp>
inline constexpr bool __has_aggregate_move_v =
#if _CCCL_COMPILER(MSVC)
  decltype(::cuda::__has_move_assignment<_Tp>(0))::value;
#else // _CCCL_COMPILER(MSVC)
  !::cuda::std::is_constructible_v<_Tp, __aggregate_copy_or_move<_Tp>>
  && (!::cuda::std::is_assignable_v<_Tp&, _Tp&> || decltype(::cuda::__has_move_assignment<_Tp>(0))::value);
#endif // _CCCL_COMPILER(MSVC)

struct __copyable_member_arg
{
  template <typename _Tp>
  _CCCL_NODEBUG_API _CCCL_CONSTEVAL operator _Tp() &&;
#if !_CCCL_COMPILER(MSVC)
  template <typename _Tp>
  _CCCL_NODEBUG_API _CCCL_CONSTEVAL operator _Tp&() const&;
#endif // !_CCCL_COMPILER(MSVC)
};

// Test one initializer at a time. A probe restricted to accepted types could use brace elision
// to bypass a nested aggregate's assignment operator.
template <template <typename> class _Trait>
struct __noncopyable_member_arg
{
  template <typename _Tp,
            ::cuda::std::size_t                                                          = sizeof(_Tp),
            ::cuda::std::enable_if_t<!_Trait<::cuda::std::remove_cv_t<_Tp>>::value, int> = 0>
  _CCCL_NODEBUG_API _CCCL_CONSTEVAL operator _Tp() &&;
#if !_CCCL_COMPILER(MSVC)
  // Copying a reference does not copy the referred-to object. On MSVC, a reference member
  // already excludes the aggregate from the move assignment check.
  template <typename _Tp>
  operator _Tp&() const& = delete;
#endif // !_CCCL_COMPILER(MSVC)
};

template <typename _Tp, template <typename> class _Trait, ::cuda::std::size_t _Index, ::cuda::std::size_t... _Is>
_CCCL_NODEBUG_API _CCCL_CONSTEVAL auto __has_noncopyable_member(::cuda::std::index_sequence<_Is...>, int)
  -> decltype(static_cast<void>(_Tp{
                ::cuda::std::conditional_t<_Is == _Index, __noncopyable_member_arg<_Trait>, __copyable_member_arg>{}...}),
              ::cuda::std::true_type{});

template <typename _Tp, template <typename> class _Trait, ::cuda::std::size_t _Index>
_CCCL_NODEBUG_API _CCCL_CONSTEVAL auto __has_noncopyable_member(...) -> ::cuda::std::false_type;

// check recursively that all members are copyable (__is_trivially_copyable_callable or
// cuda::std::is_trivially_copyable)
template <typename _Tp, template <typename> class _Trait, ::cuda::std::size_t... _Is>
_CCCL_NODEBUG_API _CCCL_CONSTEVAL bool __all_copyable_members(::cuda::std::index_sequence<_Is...> __indices) noexcept
{
  return !(decltype(::cuda::__has_noncopyable_member<_Tp, _Trait, _Is>(__indices, 0))::value || ...);
}

template <typename _Tp, bool _CheckStdMembers, ::cuda::std::size_t... _Is>
_CCCL_NODEBUG_API _CCCL_CONSTEVAL auto
__trivially_copyable_aggregate(::cuda::std::index_sequence<_Is...> __indices, int) noexcept
  -> decltype(static_cast<void>(_Tp{(static_cast<void>(_Is), __copyable_member_arg{})...}), bool{})
{
  if constexpr (sizeof...(_Is) <= ::cuda::std::__aggregate_max_arity)
  {
    const bool __all_cuda_copyable = ::cuda::__all_copyable_members<_Tp, __is_trivially_copyable_callable>(__indices);
    if constexpr (_CheckStdMembers) // i.e. is trivially copy constructible, so if all members are STD trivially
                                    // copyable, it means there is another reason that prevents trivially copyable. For
                                    // example a user-defined operator=
    {
      // NOLINTNEXTLINE(cccl-prefer-cuda-traits)
      return __all_cuda_copyable && !::cuda::__all_copyable_members<_Tp, ::cuda::std::is_trivially_copyable>(__indices);
    }
    // if T is not is trivially copy constructible, e.g. struct A { int&& x; }, we already checked that it supports
    // trivial move constructor, so it is trivially copyable if all members are trivially copyable
    return __all_cuda_copyable;
  }
  return false;
}

// long overload: it is called when _Tp{...} of the above function fails (SFINAE), for example struct A { __half2 x; },
// the search starts with __aggregate_max_arity initializers, but only 1 is needed
template <typename _Tp, bool _CheckStdMembers, ::cuda::std::size_t... _Is>
_CCCL_NODEBUG_API _CCCL_CONSTEVAL bool __trivially_copyable_aggregate(::cuda::std::index_sequence<_Is...>, long) noexcept
{
  if constexpr (sizeof...(_Is) > 1)
  {
    using __indices_t = ::cuda::std::make_index_sequence<sizeof...(_Is) - 1>;
    return ::cuda::__trivially_copyable_aggregate<_Tp, _CheckStdMembers>(__indices_t{}, 0);
  }
  return false;
}

template <typename _Tp>
[[nodiscard]] _CCCL_NODEBUG_API _CCCL_CONSTEVAL bool __is_trivially_copyable_impl() noexcept
{
  constexpr bool __std_trivially_copyable =
    ::cuda::std::is_trivially_copyable_v<_Tp>; // NOLINT(cccl-prefer-cuda-traits)
  if constexpr (__std_trivially_copyable || !::cuda::std::is_aggregate_v<_Tp>)
  {
    return __std_trivially_copyable;
  }
  // When the type is not trivially copyable and an aggregate, check that it is
  // - copy constructible (trivially copyable requirement)
  // - trivially destructible (trivially copyable requirement)
  // - has a move operations (a user-declared copy assignment operator suppresses the implicit move constructor)
  else if constexpr (::cuda::std::is_copy_constructible_v<_Tp> && ::cuda::std::is_trivially_destructible_v<_Tp>
                     && __has_aggregate_move_v<_Tp>)
  {
    using __indices_t = ::cuda::std::make_index_sequence<::cuda::std::__aggregate_max_arity + 1>;
    // If copy construction is trivial, at least one member must need the cuda-specific check
    constexpr bool __check_std_members = ::cuda::std::is_trivially_copy_constructible_v<_Tp>;
    return ::cuda::__trivially_copyable_aggregate<_Tp, __check_std_members>(__indices_t{}, 0);
  }
  return false;
}

//----------------------------------------------------------------------------------------------------------------------
// public traits

template <typename _Tp>
inline constexpr bool is_trivially_copyable_v = __is_trivially_copyable_v<_Tp>;

template <typename _Tp>
inline constexpr bool is_trivially_copyable_v<const _Tp> = is_trivially_copyable_v<_Tp>;

// defined as alias so users cannot specialize it (they should specialize the variable template instead)
template <typename _Tp>
using is_trivially_copyable = ::cuda::std::bool_constant<is_trivially_copyable_v<_Tp>>;

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // __CUDA__TYPE_TRAITS_IS_TRIVIALLY_COPYABLE_H
