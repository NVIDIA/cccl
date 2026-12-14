//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___TUPLE_TUPLE_LEAF_H
#define _CUDA_STD___TUPLE_TUPLE_LEAF_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/get.h>
#include <cuda/std/__memory/allocator_arg_t.h>
#include <cuda/std/__tuple_dir/make_tuple_types.h>
#include <cuda/std/__tuple_dir/sfinae_helpers.h>
#include <cuda/std/__tuple_dir/tuple_constraints.h>
#include <cuda/std/__tuple_dir/tuple_element.h>
#include <cuda/std/__type_traits/copy_cvref.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_assignable.h>
#include <cuda/std/__type_traits/is_empty.h>
#include <cuda/std/__type_traits/is_final.h>
#include <cuda/std/__type_traits/is_nothrow_assignable.h>
#include <cuda/std/__type_traits/is_nothrow_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_default_constructible.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_swappable.h>
#include <cuda/std/__type_traits/reference_constructs_from_temporary.h>
#include <cuda/std/__type_traits/remove_const.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/type_list.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/integer_sequence.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/__utility/swap.h>

#include <cuda/std/__cccl/prologue.h>

// Some code bases define `empty_bases` as a macro, which would break _CCCL_DECLSPEC_EMPTY_BASES.
#ifdef empty_bases
#  pragma push_macro("empty_bases")
#  undef empty_bases
#  define _LIBCUDACXX_POP_MACRO_empty_bases
#endif // defined(empty_bases)

_CCCL_BEGIN_NAMESPACE_CUDA_STD

struct __tuple_leaf_default_constructor_tag
{};

//! @brief Different types of `__tuple_leaf` specialization. We need those to ensure we are trivially copyable
enum class __tuple_leaf_specialization
{
  __default,
  __synthesize_assignment,
  __empty_non_final,
};

//! @brief Detects whether we need to synthesize the assignment operator for reference types or can use EBCO
template <class _Tp>
inline constexpr __tuple_leaf_specialization __tuple_leaf_choose =
  is_empty_v<_Tp> && !is_final_v<_Tp> ? __tuple_leaf_specialization::__empty_non_final
  : __must_synthesize_assignment_v<_Tp>
    ? __tuple_leaf_specialization::__synthesize_assignment
    : __tuple_leaf_specialization::__default;

template <size_t _Ip, class _Hp, __tuple_leaf_specialization = __tuple_leaf_choose<_Hp>>
class __tuple_leaf;

_CCCL_EXEC_CHECK_DISABLE
template <size_t _Ip, class _Hp, __tuple_leaf_specialization _Ep>
_CCCL_API constexpr void
swap(__tuple_leaf<_Ip, _Hp, _Ep>& __x, __tuple_leaf<_Ip, _Hp, _Ep>& __y) noexcept(is_nothrow_swappable_v<_Hp>)
{
  swap(__x.__get(), __y.__get()); // NOLINT(cccl-avoid-adl)
}

_CCCL_EXEC_CHECK_DISABLE
template <size_t _Ip, class _Hp, __tuple_leaf_specialization _Ep>
_CCCL_API constexpr void swap(const __tuple_leaf<_Ip, _Hp, _Ep>& __x,
                              const __tuple_leaf<_Ip, _Hp, _Ep>& __y) noexcept(is_nothrow_swappable_v<const _Hp>)
{
  swap(__x.__get(), __y.__get()); // NOLINT(cccl-avoid-adl)
}

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_MSVC(4244) // conversion from '_Tp' to '_Hp', possible loss of data

template <class _Tp, class _Up, class _Current, bool = !is_same_v<remove_cvref_t<_Tp>, _Current>>
inline constexpr bool __tuple_leaf_can_forward = false;

template <class _Tp, class _Up, class _Current>
inline constexpr bool __tuple_leaf_can_forward<_Tp, _Up, _Current, true> = is_constructible_v<_Up, _Tp>;

template <size_t _Ip, class _Hp>
class __tuple_leaf<_Ip, _Hp, __tuple_leaf_specialization::__default>
{
  _Hp __value_;

#ifdef _CCCL_BUILTIN_REFERENCE_CONSTRUCTS_FROM_TEMPORARY
  template <class _Up>
  static constexpr bool __can_bind_reference = !reference_constructs_from_temporary_v<_Hp&, _Up>;
#else
  template <class _Up>
  static constexpr bool __can_bind_reference = true;
#endif // !_CCCL_BUILTIN_REFERENCE_CONSTRUCTS_FROM_TEMPORARY

public:
  // The compiler-generated constructor would not value-initialize trivial types, but the
  // standard requires that we do.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr __tuple_leaf() // NOLINT(modernize-use-equals-default)
    noexcept(is_nothrow_default_constructible_v<_Hp>)
      : __value_()
  {}

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr __tuple_leaf(__tuple_leaf_default_constructor_tag) noexcept(
    is_nothrow_default_constructible_v<_Hp>)
      : __value_()
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Alloc>
  _CCCL_API constexpr __tuple_leaf(__select_uses_allocator_none, const _Alloc&)
      : __value_()
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Alloc>
  _CCCL_API constexpr __tuple_leaf(__select_uses_allocator_arg, const _Alloc& __a)
      : __value_(allocator_arg_t(), __a)
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Alloc>
  _CCCL_API constexpr __tuple_leaf(__select_uses_allocator_last, const _Alloc& __a)
      : __value_(__a)
  {}

  // NOLINTBEGIN(bugprone-forwarding-reference-overload)
  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, enable_if_t<__tuple_leaf_can_forward<_Tp, _Hp, __tuple_leaf>, int> = 0>
  _CCCL_API explicit constexpr __tuple_leaf(_Tp&& __t) noexcept(is_nothrow_constructible_v<_Hp, _Tp>)
      : __value_(::cuda::std::forward<_Tp>(__t))
  {}
  // NOLINTEND(bugprone-forwarding-reference-overload)

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, class _Alloc>
  _CCCL_API explicit constexpr __tuple_leaf(__select_uses_allocator_none, const _Alloc&, _Tp&& __t)
      : __value_(::cuda::std::forward<_Tp>(__t))
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, class _Alloc>
  _CCCL_API explicit constexpr __tuple_leaf(__select_uses_allocator_arg, const _Alloc& __a, _Tp&& __t)
      : __value_(allocator_arg_t(), __a, ::cuda::std::forward<_Tp>(__t))
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, class _Alloc>
  _CCCL_API explicit constexpr __tuple_leaf(__select_uses_allocator_last, const _Alloc& __a, _Tp&& __t)
      : __value_(::cuda::std::forward<_Tp>(__t), __a)
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp>
  _CCCL_API inline __tuple_leaf& operator=(_Tp&& __t) noexcept(is_nothrow_assignable_v<_Hp&, _Tp>)
  {
    __value_ = ::cuda::std::forward<_Tp>(__t);
    return *this;
  }

  _CCCL_API constexpr void swap(__tuple_leaf& __t) noexcept(is_nothrow_swappable_v<_Hp>)
  {
    ::cuda::std::swap(*this, __t);
  }

  _CCCL_API constexpr void swap(const __tuple_leaf& __t) const noexcept(is_nothrow_swappable_v<const _Hp>)
  {
    ::cuda::std::swap(*this, __t);
  }

  [[nodiscard]] _CCCL_TRIVIAL_API constexpr _Hp& __get() noexcept
  {
    return __value_;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API constexpr const _Hp& __get() const noexcept
  {
    return __value_;
  }
};

template <size_t _Ip, class _Hp>
class __tuple_leaf<_Ip, _Hp, __tuple_leaf_specialization::__synthesize_assignment>
{
  _Hp __value_;

#ifdef _CCCL_BUILTIN_REFERENCE_CONSTRUCTS_FROM_TEMPORARY
  template <class _Up>
  static constexpr bool __can_bind_reference = !reference_constructs_from_temporary_v<_Hp&, _Up>;
#else
  template <class _Up>
  static constexpr bool __can_bind_reference = true;
#endif // !_CCCL_BUILTIN_REFERENCE_CONSTRUCTS_FROM_TEMPORARY

public:
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr __tuple_leaf() noexcept(is_nothrow_default_constructible_v<_Hp>)
      : __value_()
  {
    static_assert(!is_reference_v<_Hp>, "Attempted to default construct a reference element in a tuple");
  }

  // NOLINTBEGIN(bugprone-forwarding-reference-overload)
  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, enable_if_t<__tuple_leaf_can_forward<_Tp, _Hp, __tuple_leaf>, int> = 0>
  _CCCL_API explicit constexpr __tuple_leaf(_Tp&& __t) noexcept(is_nothrow_constructible_v<_Hp, _Tp>)
      : __value_(::cuda::std::forward<_Tp>(__t))
  {
    static_assert(__can_bind_reference<_Tp&&>,
                  "Attempted construction of reference element "
                  "binds to a temporary whose lifetime has ended");
  }
  // NOLINTEND(bugprone-forwarding-reference-overload)

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, class _Alloc>
  _CCCL_API explicit constexpr __tuple_leaf(__select_uses_allocator_none, const _Alloc&, _Tp&& __t)
      : __value_(::cuda::std::forward<_Tp>(__t))
  {
    static_assert(__can_bind_reference<_Tp&&>,
                  "Attempted construction of reference element binds to a "
                  "temporary whose lifetime has ended");
  }

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_HIDE_FROM_ABI __tuple_leaf(const __tuple_leaf& __t) = default;
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_HIDE_FROM_ABI __tuple_leaf(__tuple_leaf&& __t) = default;

  // Do not use = default here. The value type may be a reference, in which case the defaulted
  // assignment constructor is implicitly deleted (a quirk in the C++ spec meant).
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr __tuple_leaf& operator=(const __tuple_leaf& __t) noexcept // NOLINT(modernize-use-equals-default)
  {
    __value_ = __t.__value_;
    return *this;
  }

  // Do not use = default here. The value type may be a reference, in which case the defaulted
  // assignment constructor is implicitly deleted (a quirk in the C++ spec meant).
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr __tuple_leaf& operator=(__tuple_leaf&& __t) noexcept // NOLINT(modernize-use-equals-default)
  {
    __value_ = ::cuda::std::move(__t.__value_);
    return *this;
  }

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp>
  _CCCL_API inline __tuple_leaf& operator=(_Tp&& __t) noexcept(is_nothrow_assignable_v<_Hp&, _Tp>)
  {
    __value_ = ::cuda::std::forward<_Tp>(__t);
    return *this;
  }

  _CCCL_API constexpr void swap(__tuple_leaf& __t) noexcept(is_nothrow_swappable_v<_Hp>)
  {
    ::cuda::std::swap(*this, __t);
  }

  _CCCL_API constexpr void swap(const __tuple_leaf& __t) const noexcept(is_nothrow_swappable_v<const _Hp>)
  {
    ::cuda::std::swap(*this, __t);
  }

  [[nodiscard]] _CCCL_TRIVIAL_API constexpr _Hp& __get() noexcept
  {
    return __value_;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API constexpr const _Hp& __get() const noexcept
  {
    return __value_;
  }
};

template <size_t _Ip, class _Hp>
class __tuple_leaf<_Ip, _Hp, __tuple_leaf_specialization::__empty_non_final> : private remove_const_t<_Hp>
{
public:
  // The compiler-generated constructor would not value-initialize trivial types, but the
  // standard requires that we do.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr __tuple_leaf() // NOLINT(modernize-use-equals-default)
    noexcept(is_nothrow_default_constructible_v<_Hp>)
      : _Hp()
  {}

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr __tuple_leaf(__tuple_leaf_default_constructor_tag) noexcept(
    is_nothrow_default_constructible_v<_Hp>)
      : _Hp()
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Alloc>
  _CCCL_API constexpr __tuple_leaf(__select_uses_allocator_none, const _Alloc&)
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Alloc>
  _CCCL_API constexpr __tuple_leaf(__select_uses_allocator_arg, const _Alloc& __a)
      : _Hp(allocator_arg_t(), __a)
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Alloc>
  _CCCL_API constexpr __tuple_leaf(__select_uses_allocator_last, const _Alloc& __a)
      : _Hp(__a)
  {}

  // NOLINTBEGIN(bugprone-forwarding-reference-overload)
  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, enable_if_t<__tuple_leaf_can_forward<_Tp, _Hp, __tuple_leaf>, int> = 0>
  _CCCL_API explicit constexpr __tuple_leaf(_Tp&& __t) noexcept(is_nothrow_constructible_v<_Hp, _Tp>)
      : _Hp(::cuda::std::forward<_Tp>(__t))
  {}
  // NOLINTEND(bugprone-forwarding-reference-overload)

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, class _Alloc>
  _CCCL_API explicit constexpr __tuple_leaf(__select_uses_allocator_none, const _Alloc&, _Tp&& __t)
      : _Hp(::cuda::std::forward<_Tp>(__t))
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, class _Alloc>
  _CCCL_API explicit constexpr __tuple_leaf(__select_uses_allocator_arg, const _Alloc& __a, _Tp&& __t)
      : _Hp(allocator_arg_t(), __a, ::cuda::std::forward<_Tp>(__t))
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, class _Alloc>
  _CCCL_API explicit constexpr __tuple_leaf(__select_uses_allocator_last, const _Alloc& __a, _Tp&& __t)
      : _Hp(::cuda::std::forward<_Tp>(__t), __a)
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, enable_if_t<is_assignable_v<_Hp&, const _Tp&>, int> = 0>
  _CCCL_API inline __tuple_leaf& operator=(const _Tp& __t) noexcept(is_nothrow_assignable_v<_Hp&, const _Tp&>)
  {
    _Hp::operator=(__t);
    return *this;
  }

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, enable_if_t<is_assignable_v<_Hp&, _Tp>, int> = 0>
  _CCCL_API inline __tuple_leaf& operator=(_Tp&& __t) noexcept(is_nothrow_assignable_v<_Hp&, _Tp>)
  {
    _Hp::operator=(::cuda::std::forward<_Tp>(__t));
    return *this;
  }

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr void swap(__tuple_leaf& __t) noexcept(is_nothrow_swappable_v<_Hp>)
  {
    ::cuda::std::swap(*this, __t);
  }

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr void swap(const __tuple_leaf& __t) const noexcept(is_nothrow_swappable_v<const _Hp>)
  {
    ::cuda::std::swap(*this, __t);
  }

  [[nodiscard]] _CCCL_TRIVIAL_API constexpr _Hp& __get() noexcept
  {
    return static_cast<_Hp&>(*this);
  }
  [[nodiscard]] _CCCL_TRIVIAL_API constexpr const _Hp& __get() const noexcept
  {
    return static_cast<const _Hp&>(*this);
  }
};

_CCCL_DIAG_POP

struct __tuple_variadic_constructor_tag
{};
struct __tuple_like_constructor_tag
{};

// __tuple_impl

_CCCL_EXEC_CHECK_DISABLE
template <class _Dest, class _Source, size_t... _Indices>
_CCCL_API constexpr void __memberwise_copy_assign(_Dest& __dest, _Source const& __source, __tuple_indices<_Indices...>)
{
  ((void) (::cuda::std::get<_Indices>(__dest) = ::cuda::std::get<_Indices>(__source)), ...);
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Dest, class _Source, class... _Up, size_t... _Indices>
_CCCL_API constexpr void
__memberwise_forward_assign(_Dest& __dest, _Source&& __source, __type_list<_Up...>, __tuple_indices<_Indices...>)
{
  ((void) (::cuda::std::get<_Indices>(__dest) = ::cuda::std::forward<_Up>(::cuda::std::get<_Indices>(__source))), ...);
}

_CCCL_EXEC_CHECK_DISABLE
template <class _Dest, class _Source, size_t... _Indices>
_CCCL_API constexpr void __memberwise_tuple_assign(_Dest& __dest, _Source&& __source, __tuple_indices<_Indices...>)
{
  // clang-tidy incorrectly reports "'__source' used after it was forwarded".
  // Each expansion forwards the tuple only to select get<I>'s cvref-qualified overload for a distinct element.
  // NOLINTNEXTLINE(bugprone-use-after-move)
  ((void) (::cuda::std::get<_Indices>(__dest) = ::cuda::std::get<_Indices>(::cuda::std::forward<_Source>(__source))),
   ...);
}

template <class _Indx, class... _Tp>
struct _CCCL_DECLSPEC_EMPTY_BASES __tuple_impl;

template <size_t... _Indx, class... _Tp>
struct _CCCL_DECLSPEC_EMPTY_BASES __tuple_impl<__tuple_indices<_Indx...>, _Tp...>
    : public __tuple_leaf<_Indx, _Tp>...
    , public __tuple_impl_sfinae_helper<__tuple_impl<__tuple_indices<_Indx...>, _Tp...>,
                                        __tuple_constraints<_Tp...>::__all_copy_assignable,
                                        __tuple_constraints<_Tp...>::__all_move_assignable>
{
  _CCCL_HIDE_FROM_ABI constexpr __tuple_impl() = default;

  // Handle non-allocator, full initialization
  // Old MSVC cannot handle the noexept specifier outside of template arguments
  template <class... _Up, enable_if_t<sizeof...(_Up) == sizeof...(_Tp), int> = 0>
  _CCCL_API explicit constexpr __tuple_impl(__tuple_variadic_constructor_tag,
                                            _Up&&... __u) noexcept((is_nothrow_constructible_v<_Tp, _Up> && ...))
      : __tuple_leaf<_Indx, _Tp>(::cuda::std::forward<_Up>(__u))...
  {}

  // Handle non-allocator, partial default initialization
  // Recursively delegate until we have full rank
  template <class... _Up, enable_if_t<sizeof...(_Up) < sizeof...(_Tp), int> = 0>
  _CCCL_API explicit constexpr __tuple_impl(__tuple_variadic_constructor_tag __tag, _Up&&... __u) noexcept(
    noexcept(__tuple_impl(__tag, ::cuda::std::forward<_Up>(__u)..., __tuple_leaf_default_constructor_tag{})))
      // clang-tidy treats the unevaluated noexcept operand as a forward.
      // NOLINTNEXTLINE(bugprone-use-after-move)
      : __tuple_impl(__tag, ::cuda::std::forward<_Up>(__u)..., __tuple_leaf_default_constructor_tag{})
  {}

  // Handle allocator aware, full initialization
  template <class _Alloc, class... _Up, enable_if_t<sizeof...(_Up) == sizeof...(_Tp), int> = 0>
  _CCCL_API explicit constexpr __tuple_impl(
    allocator_arg_t, const _Alloc& __a, __tuple_variadic_constructor_tag, _Up&&... __u)
      : __tuple_leaf<_Indx, _Tp>(__uses_alloc_ctor<_Tp, _Alloc, _Up>(), __a, ::cuda::std::forward<_Up>(__u))...
  {}

  // Handle allocator aware, full default initialization
  template <class _Alloc>
  _CCCL_API explicit constexpr __tuple_impl(allocator_arg_t, const _Alloc& __a)
      : __tuple_leaf<_Indx, _Tp>(__uses_alloc_ctor<_Tp, _Alloc>(), __a)...
  {}

  template <class _Tuple, size_t _Indx2>
  using __tuple_elem_at _CCCL_NODEBUG = __copy_cvref_t<_Tuple, tuple_element_t<_Indx2, __make_tuple_types_t<_Tuple>>>;

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tuple>
  _CCCL_API constexpr __tuple_impl(__tuple_like_constructor_tag, _Tuple&& __t)
      // clang-tidy incorrectly reports "'__t' used after it was forwarded".
      // Each expansion forwards the tuple only to select get<I>'s cvref-qualified overload for a distinct
      // element. NOLINTNEXTLINE(bugprone-use-after-move)
      : __tuple_leaf<_Indx, _Tp>(::cuda::std::get<_Indx>(::cuda::std::forward<_Tuple>(__t)))...
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Alloc, class _Tuple>
  _CCCL_API constexpr __tuple_impl(__tuple_like_constructor_tag, allocator_arg_t, const _Alloc& __a, _Tuple&& __t)
      : __tuple_leaf<_Indx, _Tp>(__uses_alloc_ctor<_Tp, _Alloc, __tuple_elem_at<_Tuple, _Indx>>(),
                                 __a,
                                 ::cuda::std::get<_Indx>(::cuda::std::forward<_Tuple>(__t)))...
  {}

  _CCCL_HIDE_FROM_ABI __tuple_impl(const __tuple_impl&)            = default;
  _CCCL_HIDE_FROM_ABI __tuple_impl(__tuple_impl&&)                 = default;
  _CCCL_HIDE_FROM_ABI __tuple_impl& operator=(const __tuple_impl&) = default;
  _CCCL_HIDE_FROM_ABI __tuple_impl& operator=(__tuple_impl&&)      = default;

  template <class _Constraints = __tuple_swap_constraints<_Tp...>, enable_if_t<_Constraints::__all_swappable, int> = 0>
  _CCCL_API constexpr void swap(__tuple_impl& __t) noexcept(_Constraints::__all_nothrow_swappable)
  {
    (__tuple_leaf<_Indx, _Tp>::swap(static_cast<__tuple_leaf<_Indx, _Tp>&>(__t)), ...);
  }

  template <class _Constraints                                    = __tuple_swap_constraints<_Tp...>,
            enable_if_t<_Constraints::__all_const_swappable, int> = 0>
  _CCCL_API constexpr void swap(const __tuple_impl& __t) const noexcept(_Constraints::__all_nothrow_const_swappable)
  {
    (__tuple_leaf<_Indx, _Tp>::swap(static_cast<const __tuple_leaf<_Indx, _Tp>&>(__t)), ...);
  }
};

_CCCL_END_NAMESPACE_CUDA_STD

#ifdef _LIBCUDACXX_POP_MACRO_empty_bases
#  pragma pop_macro("empty_bases")
#  undef _LIBCUDACXX_POP_MACRO_empty_bases
#endif // defined(_LIBCUDACXX_POP_MACRO_empty_bases)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___TUPLE_TUPLE_LEAF_H
