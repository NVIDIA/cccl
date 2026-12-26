// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//
#ifndef _CUDA_STD___RANGES_TRANSFORM_VIEW_H
#define _CUDA_STD___RANGES_TRANSFORM_VIEW_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
#  include <cuda/std/__compare/three_way_comparable.h>
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/constructible.h>
#include <cuda/std/__concepts/convertible_to.h>
#include <cuda/std/__concepts/derived_from.h>
#include <cuda/std/__concepts/equality_comparable.h>
#include <cuda/std/__concepts/invocable.h>
#include <cuda/std/__concepts/referenceable.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/movable_box.h>
#include <cuda/std/__ranges/range_adaptor.h>
#include <cuda/std/__ranges/reserve_hint.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_nothrow_constructible.h>
#include <cuda/std/__type_traits/is_object.h>
#include <cuda/std/__type_traits/is_reference.h>
#include <cuda/std/__type_traits/maybe_const.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/in_place.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

template <class _Fn, class _View>
_CCCL_CONCEPT __regular_invocable_with_range_ref = regular_invocable<_Fn, range_reference_t<_View>>;

template <class _View, class _Fn>
_CCCL_CONCEPT __transform_view_constraints = _CCCL_REQUIRES_EXPR((_View, _Fn))(
  requires(view<_View>),
  requires(is_object_v<_Fn>),
  requires(regular_invocable<_Fn&, range_reference_t<_View>>),
  requires(__referenceable<invoke_result_t<_Fn&, range_reference_t<_View>>>));

template <class, class, class = void>
struct __transform_view_iterator_category_base
{};

template <class _View, class _Fn>
struct __transform_view_iterator_category_base<_View, _Fn, enable_if_t<forward_range<_View>>>
{
  using _Cat _CCCL_NODEBUG = typename iterator_traits<iterator_t<_View>>::iterator_category;

  using iterator_category =
    conditional_t<is_reference_v<invoke_result_t<_Fn&, range_reference_t<_View>>>,
                  conditional_t<derived_from<_Cat, contiguous_iterator_tag>, random_access_iterator_tag, _Cat>,
                  input_iterator_tag>;
};

template <class _Fn, class _View, class = void>
inline constexpr bool __nothrow_subscript = false;

template <class _Fn, class _View>
inline constexpr bool __nothrow_subscript<_Fn, _View, enable_if_t<random_access_range<_View>>> =
  is_nothrow_invocable_v<_Fn&, range_reference_t<_View>>;

#if _CCCL_HAS_CONCEPTS()
template <input_range _View, move_constructible _Fn>
  requires __transform_view_constraints<_View, _Fn>
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class _View,
          class _Fn,
          class = enable_if_t<input_range<_View>>,
          class = enable_if_t<move_constructible<_Fn>>,
          class = enable_if_t<__transform_view_constraints<_View, _Fn>>>
#endif // ^^^ !_CCCL_HAS_CONCEPTS() ^^^
class transform_view : public view_interface<transform_view<_View, _Fn>>
{
  _CCCL_NO_UNIQUE_ADDRESS _View __base_ = _View();
  _CCCL_NO_UNIQUE_ADDRESS __movable_box<_Fn> __func_;

public:
  template <bool>
  class __sentinel;

  template <bool _Const>
  class __iterator : public __transform_view_iterator_category_base<_View, _Fn>
  {
    using _Parent _CCCL_NODEBUG = __maybe_const<_Const, transform_view>;
    using _Base _CCCL_NODEBUG   = __maybe_const<_Const, _View>;

    _Parent* __parent_ = nullptr;

    template <bool>
    friend class __iterator;

    template <bool>
    friend class __sentinel;

  public:
    // Non-member friend operators of __sentinel require access.
    // NOLINTNEXTLINE(cppcoreguidelines-non-private-member-variables-in-classes)
    iterator_t<_Base> __current_ = iterator_t<_Base>();

    using iterator_concept =
      conditional_t<random_access_range<_Base>,
                    random_access_iterator_tag,
                    conditional_t<bidirectional_range<_Base>,
                                  bidirectional_iterator_tag,
                                  conditional_t<forward_range<_Base>, forward_iterator_tag, input_iterator_tag>>>;
    using value_type      = remove_cvref_t<invoke_result_t<__maybe_const<_Const, _Fn>&, range_reference_t<_Base>>>;
    using difference_type = range_difference_t<_Base>;

#if _CCCL_HAS_CONCEPTS()
    _CCCL_HIDE_FROM_ABI __iterator()
      requires default_initializable<iterator_t<_Base>>
    = default;
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(default_initializable<iterator_t<_Base2>>)
    _CCCL_API constexpr __iterator() noexcept(is_nothrow_default_constructible_v<_Base2>) {}
#endif // ^^^ !_CCCL_HAS_CONCEPTS() ^^^

    _CCCL_API constexpr __iterator(_Parent& __parent, iterator_t<_Base> __current)
        : __parent_(::cuda::std::addressof(__parent))
        , __current_(::cuda::std::move(__current))
    {}

    // Note: `__i` should always be `__iterator<false>`, but directly using
    // `__iterator<false>` is ill-formed when `_Const` is false
    // (see http://wg21.link/class.copy.ctor#5).
    _CCCL_TEMPLATE(bool _OtherConst = _Const)
    _CCCL_REQUIRES(_OtherConst _CCCL_AND convertible_to<iterator_t<_View>, iterator_t<_Base>>)
    _CCCL_API constexpr __iterator(__iterator<!_OtherConst> __i)
        : __parent_(__i.__parent_)
        , __current_(::cuda::std::move(__i.__current_))
    {}

    [[nodiscard]] _CCCL_API constexpr const iterator_t<_Base>& base() const& noexcept
    {
      return __current_;
    }

    [[nodiscard]] _CCCL_API constexpr iterator_t<_Base> base() &&
    {
      return ::cuda::std::move(__current_);
    }

    _CCCL_EXEC_CHECK_DISABLE
    [[nodiscard]] _CCCL_API constexpr decltype(auto) operator*() const
      noexcept(noexcept(::cuda::std::invoke(*__parent_->__func_, *__current_)))
    {
      return ::cuda::std::invoke(*__parent_->__func_, *__current_);
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_API constexpr __iterator& operator++()
    {
      ++__current_;
      return *this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES((!forward_range<_Base2>) )
    _CCCL_API constexpr void operator++(int)
    {
      ++__current_;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(forward_range<_Base2>)
    _CCCL_API constexpr __iterator operator++(int)
    {
      auto __tmp = *this;
      ++*this;
      return __tmp;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(bidirectional_range<_Base2>)
    _CCCL_API constexpr __iterator& operator--()
    {
      --__current_;
      return *this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(bidirectional_range<_Base2>)
    _CCCL_API constexpr __iterator operator--(int)
    {
      auto __tmp = *this;
      --*this;
      return __tmp;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    _CCCL_API constexpr __iterator& operator+=(difference_type __n)
    {
      __current_ += __n;
      return *this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    _CCCL_API constexpr __iterator& operator-=(difference_type __n)
    {
      __current_ -= __n;
      return *this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    [[nodiscard]] _CCCL_API constexpr decltype(auto) operator[](difference_type __n) const
      noexcept(__nothrow_subscript<_Fn, _Base2>)
    {
      return ::cuda::std::invoke(*__parent_->__func_, __current_[__n]);
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator==(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(equality_comparable<iterator_t<_Base2>>)
    {
      return __x.__current_ == __y.__current_;
    }
#if _CCCL_STD_VER <= 2017
    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator!=(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(equality_comparable<iterator_t<_Base2>>)
    {
      return __x.__current_ != __y.__current_;
    }
#endif // _CCCL_STD_VER <= 2017

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator<(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(random_access_range<_Base2>)
    {
      return __x.__current_ < __y.__current_;
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator>(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(random_access_range<_Base2>)
    {
      return __x.__current_ > __y.__current_;
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator<=(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(random_access_range<_Base2>)
    {
      return __x.__current_ <= __y.__current_;
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator>=(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(random_access_range<_Base2>)
    {
      return __x.__current_ >= __y.__current_;
    }

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2> _CCCL_AND three_way_comparable<iterator_t<_Base>>)
    [[nodiscard]] _CCCL_API friend constexpr auto operator<=>(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ <=> __y.__current_;
    }
#endif // !_LIBCUDACXX_HAS_NO_SPACESHIP_OPERATOR

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator+(__iterator __i, difference_type __n)
      _CCCL_TRAILING_REQUIRES(__iterator)(random_access_range<_Base2>)
    {
      return __iterator{*__i.__parent_, __i.__current_ + __n};
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator+(difference_type __n, __iterator __i)
      _CCCL_TRAILING_REQUIRES(__iterator)(random_access_range<_Base2>)
    {
      return __iterator{*__i.__parent_, __i.__current_ + __n};
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator-(__iterator __i, difference_type __n)
      _CCCL_TRAILING_REQUIRES(__iterator)(random_access_range<_Base2>)
    {
      return __iterator{*__i.__parent_, __i.__current_ - __n};
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator-(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(difference_type)(sized_sentinel_for<iterator_t<_Base2>, iterator_t<_Base2>>)
    {
      return __x.__current_ - __y.__current_;
    }
  };

  template <bool _Const>
  class __sentinel
  {
    using _Parent _CCCL_NODEBUG = __maybe_const<_Const, transform_view>;
    using _Base _CCCL_NODEBUG   = __maybe_const<_Const, _View>;

    sentinel_t<_Base> __end_ = sentinel_t<_Base>();

    template <bool>
    friend class __iterator;

    template <bool>
    friend class __sentinel;

  public:
    _CCCL_HIDE_FROM_ABI __sentinel() = default;

    _CCCL_API constexpr explicit __sentinel(sentinel_t<_Base> __end)
        : __end_(__end)
    {}

    // Note: `__i` should always be `__sentinel<false>`, but directly using
    // `__sentinel<false>` is ill-formed when `_Const` is false
    // (see http://wg21.link/class.copy.ctor#5).
    _CCCL_TEMPLATE(bool _OtherConst = _Const)
    _CCCL_REQUIRES(_OtherConst&& convertible_to<sentinel_t<_View>, sentinel_t<_Base>>)
    _CCCL_API constexpr __sentinel(__sentinel<!_OtherConst> __i)
        : __end_(::cuda::std::move(__i.__end_))
    {}

    [[nodiscard]] _CCCL_API constexpr sentinel_t<_Base> base() const
    {
      return __end_;
    }

    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator==(const __iterator<_OtherConst>& __x, const __sentinel& __y)
      _CCCL_TRAILING_REQUIRES(bool)(sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return __x.__current_ == __y.__end_;
    }
#if _CCCL_STD_VER <= 2017
    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator==(const __sentinel& __x, const __iterator<_OtherConst>& __y)
      _CCCL_TRAILING_REQUIRES(bool)(sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return __x.__end_ == __y.__current_;
    }

    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator!=(const __iterator<_OtherConst>& __x, const __sentinel& __y)
      _CCCL_TRAILING_REQUIRES(bool)(sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return __x.__current_ != __y.__end_;
    }

    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator!=(const __sentinel& __x, const __iterator<_OtherConst>& __y)
      _CCCL_TRAILING_REQUIRES(bool)(sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return __x.__end_ != __y.__current_;
    }
#endif // _CCCL_STD_VER <= 2017

    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator-(const __iterator<_OtherConst>& __x, const __sentinel& __y)
      _CCCL_TRAILING_REQUIRES(range_difference_t<__maybe_const<_OtherConst, _View>>)(
        sized_sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return __x.__current_ - __y.__end_;
    }

    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator-(const __sentinel& __x, const __iterator<_OtherConst>& __y)
      _CCCL_TRAILING_REQUIRES(range_difference_t<__maybe_const<_OtherConst, _View>>)(
        sized_sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return __x.__end_ - __y.__current_;
    }
  };

#if _CCCL_HAS_CONCEPTS()
  _CCCL_HIDE_FROM_ABI transform_view()
    requires default_initializable<_View> && default_initializable<_Fn>
  = default;
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(default_initializable<_View2>&& default_initializable<_Fn>)
  _CCCL_API constexpr transform_view() noexcept(is_nothrow_default_constructible_v<_View2>
                                                && is_nothrow_default_constructible_v<_Fn>)
  {}
#endif // ^^^ !_CCCL_HAS_CONCEPTS() ^^^

  _CCCL_API constexpr transform_view(_View __base, _Fn __func)
      : view_interface<transform_view<_View, _Fn>>()
      , __base_(::cuda::std::move(__base))
      , __func_(in_place_t{}, ::cuda::std::move(__func))
  {}

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(copy_constructible<_View2>)
  [[nodiscard]] _CCCL_API constexpr _View base() const&
  {
    return __base_;
  }
  [[nodiscard]] _CCCL_API constexpr _View base() &&
  {
    return ::cuda::std::move(__base_);
  }

  [[nodiscard]] _CCCL_API constexpr __iterator<false> begin()
  {
    return __iterator<false>{*this, ::cuda::std::ranges::begin(__base_)};
  }
  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(range<const _View2> _CCCL_AND __regular_invocable_with_range_ref<const _Fn&, const _View2>)
  [[nodiscard]] _CCCL_API constexpr __iterator<true> begin() const
  {
    return __iterator<true>(*this, ::cuda::std::ranges::begin(__base_));
  }

  [[nodiscard]] _CCCL_API constexpr auto end()
  {
    if constexpr (common_range<_View>)
    {
      return __iterator<false>(*this, ::cuda::std::ranges::end(__base_));
    }
    else
    {
      return __sentinel<false>(::cuda::std::ranges::end(__base_));
    }
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(range<const _View2> _CCCL_AND __regular_invocable_with_range_ref<const _Fn&, const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto end() const
  {
    if constexpr (common_range<const _View>)
    {
      return __iterator<true>(*this, ::cuda::std::ranges::end(__base_));
    }
    else
    {
      return __sentinel<true>(::cuda::std::ranges::end(__base_));
    }
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<_View2>)
  [[nodiscard]] _CCCL_API constexpr auto size()
  {
    return ::cuda::std::ranges::size(__base_);
  }
  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto size() const
  {
    return ::cuda::std::ranges::size(__base_);
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(approximately_sized_range<_View2>)
  [[nodiscard]] _CCCL_API constexpr auto reserve_hint()
  {
    return ::cuda::std::ranges::reserve_hint(__base_);
  }
  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(approximately_sized_range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto reserve_hint() const
  {
    return ::cuda::std::ranges::reserve_hint(__base_);
  }
};

template <class _Range, class _Fn>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES transform_view(_Range&&, _Fn)
  -> transform_view<::cuda::std::ranges::views::all_t<_Range>, _Fn>;

// This view preserves the size of its underlying range.
template <class _View, class _Fn>
inline constexpr size_t __static_size_v<transform_view<_View, _Fn>> = __static_size_v<_View>;

template <class _View, class _Fn>
inline constexpr size_t __static_size_v<const transform_view<_View, _Fn>> =
  (range<const transform_view<_View, _Fn>>) ? __static_size_v<const _View> : dynamic_extent;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS

_CCCL_BEGIN_NAMESPACE_CPO(__transform)
struct __fn
{
  template <class _Range, class _Fn>
  [[nodiscard]] _CCCL_API constexpr auto _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, _Fn&& __f) noexcept(
    noexcept(transform_view(::cuda::std::forward<_Range>(__range), ::cuda::std::forward<_Fn>(__f))))
    -> transform_view<all_t<_Range>, remove_cvref_t<_Fn>>
  {
    return transform_view(::cuda::std::forward<_Range>(__range), ::cuda::std::forward<_Fn>(__f));
  }

  _CCCL_TEMPLATE(class _Fn)
  _CCCL_REQUIRES(constructible_from<decay_t<_Fn>, _Fn>)
  [[nodiscard]] _CCCL_API constexpr auto
  _CCCL_STATIC_CALL_OPERATOR(_Fn&& __f) noexcept(is_nothrow_constructible_v<decay_t<_Fn>, _Fn>)
  {
    return ::cuda::std::ranges::__pipeable_bind_back(__fn{}, ::cuda::std::forward<_Fn>(__f));
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
_CCCL_GLOBAL_CONSTANT auto transform = __transform::__fn{};
} // namespace __cpo
_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_TRANSFORM_VIEW_H
