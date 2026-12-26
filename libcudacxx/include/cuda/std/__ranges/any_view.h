//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_ANY_VIEW_H
#define _CUDA_STD___RANGES_ANY_VIEW_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__fwd/iterator.h>
#if __has_include(<cuda/std/__ranges/reserve_hint.h>)
#  include <cuda/std/__ranges/reserve_hint.h>
#endif // __has_include(<cuda/std/__ranges/reserve_hint.h>)
#include <cuda/std/__concepts/common_reference_with.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/copyable.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/incrementable_traits.h>
#include <cuda/std/__iterator/iter_move.h>
#include <cuda/std/__iterator/iterator_tag.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__memory/pointer_traits.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/any_view_storage.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/enable_borrowed_range.h>
#include <cuda/std/__ranges/enable_view.h>
#include <cuda/std/__ranges/owning_view.h>
#include <cuda/std/__ranges/ref_view.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/subrange.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__type_traits/add_pointer.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/is_object.h>
#include <cuda/std/__type_traits/is_reference.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/make_unsigned.h>
#include <cuda/std/__type_traits/reference_converts_from_temporary.h>
#include <cuda/std/__type_traits/remove_cv.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/remove_reference.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/__utility/priority_tag.h>
#include <cuda/std/__utility/swap.h>
#include <cuda/std/__utility/to_underlying.h>
#include <cuda/std/__utility/unreachable.h>
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

//! @brief Traversal, size, lifetime and copy guarantees of an erased view.
enum class any_view_options : uint_least32_t
{
  input               = 1,
  forward             = 3,
  bidirectional       = 7,
  random_access       = 15,
  contiguous          = 31,
  approximately_sized = 32,
  sized               = 96,
  borrowed            = 128,
  copyable            = 256
};

[[nodiscard]] _CCCL_API constexpr any_view_options operator|(any_view_options __a, any_view_options __b) noexcept
{
  return static_cast<any_view_options>(::cuda::std::to_underlying(__a) | ::cuda::std::to_underlying(__b));
}

_CCCL_API constexpr any_view_options& operator|=(any_view_options& __a, any_view_options __b) noexcept
{
  return __a = __a | __b;
}

[[nodiscard]] _CCCL_API constexpr any_view_options operator&(any_view_options __a, any_view_options __b) noexcept
{
  return static_cast<any_view_options>(::cuda::std::to_underlying(__a) & ::cuda::std::to_underlying(__b));
}

_CCCL_API constexpr any_view_options& operator&=(any_view_options& __a, any_view_options __b) noexcept
{
  return __a = __a & __b;
}

[[nodiscard]] _CCCL_API constexpr any_view_options operator^(any_view_options __a, any_view_options __b) noexcept
{
  return static_cast<any_view_options>(::cuda::std::to_underlying(__a) ^ ::cuda::std::to_underlying(__b));
}

_CCCL_API constexpr any_view_options& operator^=(any_view_options& __a, any_view_options __b) noexcept
{
  return __a = __a ^ __b;
}

[[nodiscard]] _CCCL_API constexpr any_view_options operator~(any_view_options __opts) noexcept
{
  return static_cast<any_view_options>(~::cuda::std::to_underlying(__opts));
}

namespace __any_view
{
[[nodiscard]] _CCCL_API constexpr bool __has(any_view_options __opts, any_view_options __flag) noexcept
{
  return (__opts & __flag) == __flag;
}

template <any_view_options _Opts>
using __concept_t = conditional_t<
  __any_view::__has(_Opts, any_view_options::contiguous),
  contiguous_iterator_tag,
  conditional_t<
    __any_view::__has(_Opts, any_view_options::random_access),
    random_access_iterator_tag,
    conditional_t<
      __any_view::__has(_Opts, any_view_options::bidirectional),
      bidirectional_iterator_tag,
      conditional_t<__any_view::__has(_Opts, any_view_options::forward), forward_iterator_tag, input_iterator_tag>>>>;

template <any_view_options _Opts, class _Ref, bool = __any_view::__has(_Opts, any_view_options::forward)>
struct __category
{};

template <any_view_options _Opts, class _Ref>
struct __category<_Opts, _Ref, true>
{
  using iterator_category =
    conditional_t<__any_view::__has(_Opts, any_view_options::contiguous),
                  random_access_iterator_tag,
                  conditional_t<is_reference_v<_Ref>, __concept_t<_Opts>, input_iterator_tag>>;
};

// Use the range customization point when available. Until P2846 is present,
// keep its exact-size, member and ADL lookup local to this view.
#if __has_include(<cuda/std/__ranges/reserve_hint.h>)
template <class _Range>
[[nodiscard]] _CCCL_API constexpr auto __hint(_Range& __range, __priority_tag<2>)
  -> decltype(::cuda::std::ranges::reserve_hint(__range))
{
  return ::cuda::std::ranges::reserve_hint(__range);
}
#else
template <class _Range>
[[nodiscard]]
_CCCL_API constexpr auto __hint(_Range& __range, __priority_tag<2>) -> decltype(::cuda::std::ranges::size(__range))
{
  return ::cuda::std::ranges::size(__range);
}

template <class _Range, class _Result = remove_cvref_t<decltype(::cuda::std::declval<_Range&>().reserve_hint())>>
[[nodiscard]] _CCCL_API constexpr auto __hint(_Range& __range, __priority_tag<1>)
  -> enable_if_t<__integer_like<_Result>, _Result>
{
  return __range.reserve_hint();
}

_CCCL_HOST_DEVICE void reserve_hint();

template <class _Range, class _Result = remove_cvref_t<decltype(reserve_hint(::cuda::std::declval<_Range&>()))>>
[[nodiscard]] _CCCL_API constexpr auto __hint(_Range& __range, __priority_tag<0>)
  -> enable_if_t<__integer_like<_Result>, _Result>
{
  return reserve_hint(__range); // NOLINT(cccl-avoid-adl)
}
#endif // __has_include(<cuda/std/__ranges/reserve_hint.h>)

template <class _Range>
_CCCL_CONCEPT __has_hint = _CCCL_REQUIRES_EXPR((_Range), _Range& __r)(
  ((void) ::cuda::std::ranges::__any_view::__hint(__r, __priority_tag<2>{})));

// ref_view and owning_view acquire hint forwarding alongside P2846.
template <class _View>
inline constexpr bool __forwards_hint = false;
template <class _Range>
inline constexpr bool __forwards_hint<ref_view<_Range>> = __has_hint<_Range>;
template <class _Range>
inline constexpr bool __forwards_hint<owning_view<_Range>> = __has_hint<_Range>;

template <class _To, class _From>
inline constexpr bool __reference_safe =
#ifdef _CCCL_BUILTIN_REFERENCE_CONVERTS_FROM_TEMPORARY
  !reference_converts_from_temporary_v<_To, _From>;
#else
  !is_reference_v<_To> || (is_reference_v<_From> && is_convertible_v<add_pointer_t<_From>, add_pointer_t<_To>>);
#endif // _CCCL_BUILTIN_REFERENCE_CONVERTS_FROM_TEMPORARY

template <class _To, class _From>
inline constexpr bool __can_bind = is_convertible_v<_From, _To> && __reference_safe<_To, _From>;

// A conversion adding cv-qualifiers must keep the original target and iterator
// types. Check conversions against the public references before erasing them,
// then restore exactly the permitted qualifiers at the iterator boundary.
template <class _Ref>
using __erased_ref_t =
  conditional_t<is_lvalue_reference_v<_Ref>,
                const volatile remove_cvref_t<_Ref>&,
                conditional_t<is_reference_v<_Ref>, const volatile remove_cvref_t<_Ref>&&, remove_cv_t<_Ref>>>;

// A proxy may select different conversion operators for T& and const volatile T&.
enum class __cv : unsigned char
{
  __none,
  __const_,
  __volatile_,
  __both
};

template <class _Ref, class _Tp = remove_reference_t<_Ref>, class _Raw = remove_cv_t<_Tp>>
inline constexpr __cv __cv_of =
  is_same_v<_Tp, _Raw>         ? __cv::__none
  : is_same_v<_Tp, const _Raw> ? __cv::__const_
  : is_same_v<_Tp, volatile _Raw>
    ? __cv::__volatile_
    : __cv::__both;

// Direct reference bindings and by-value results need no conversion state.
template <class _Erased,
          class _From,
          bool = is_reference_v<_Erased> && !is_convertible_v<add_pointer_t<_From>, add_pointer_t<_Erased>>>
struct __binding
{
  _CCCL_HOST_DEVICE_API constexpr void __qualify(__cv) noexcept {}

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _Erased __cast(_From&& __value) const
  {
    return static_cast<_Erased>(::cuda::std::forward<_From>(__value));
  }
};

template <class _Erased, class _From>
struct __binding<_Erased, _From, true>
{
  using _Tp = remove_cvref_t<_Erased>;
  template <class _Up>
  using __ref = conditional_t<is_lvalue_reference_v<_Erased>, _Up&, _Up&&>;
  template <class _Up>
  static constexpr bool __supports = __can_bind<__ref<_Up>, _From>;

  __cv __qual_ = __cv::__none;

  // A converted any_view checks the public source references, not the hidden
  // proxy. If the proxy cannot bind the more qualified reference directly,
  // keep the source's working conversion and qualify the reference it returns.
  _CCCL_HOST_DEVICE_API constexpr void __qualify(__cv __requested) noexcept
  {
    if ((__requested == __cv::__none && __supports<_Tp>) || (__requested == __cv::__const_ && __supports<const _Tp>)
        || (__requested == __cv::__volatile_ && __supports<volatile _Tp>)
        || (__requested == __cv::__both && __supports<const volatile _Tp>) )
    {
      __qual_ = __requested;
    }
  }

  template <class _Up>
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr _Erased __cast_as(_From&& __value)
  {
    if constexpr (__supports<_Up>)
    {
      return static_cast<__ref<_Up>>(::cuda::std::forward<_From>(__value));
    }
    else
    {
      ::cuda::std::unreachable();
    }
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _Erased __cast(_From&& __value) const
  {
    switch (__qual_)
    {
      case __cv::__none:
        return __cast_as<_Tp>(::cuda::std::forward<_From>(__value));
      case __cv::__const_:
        return __cast_as<const _Tp>(::cuda::std::forward<_From>(__value));
      case __cv::__volatile_:
        return __cast_as<volatile _Tp>(::cuda::std::forward<_From>(__value));
      case __cv::__both:
        return __cast_as<const volatile _Tp>(::cuda::std::forward<_From>(__value));
    }
    ::cuda::std::unreachable();
  }
};

template <class _Ref, class _RValueRef, class _Diff>
struct __types
{
  using _Size = make_unsigned_t<_Diff>;
  using _Key  = void (*)();

  template <class _Iter>
  _CCCL_HOST_DEVICE_API static void __key() noexcept
  {}

  template <class _Iter>
  struct __bindings
  {
    _CCCL_NO_UNIQUE_ADDRESS __binding<_Ref, iter_reference_t<_Iter>> __read_;
    _CCCL_NO_UNIQUE_ADDRESS __binding<_RValueRef, iter_rvalue_reference_t<_Iter>> __move_;
  };

  struct __cursor : __erased<__cursor>
  {
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 _Key __type() const noexcept            = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 _Ref __read()                           = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 _RValueRef __move()                     = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 void __next()                           = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 void __prev()                           = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 bool __equal(const __cursor&) const     = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 bool __less(const __cursor&) const      = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 void __advance(_Diff, bool)             = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 _Diff __distance(const __cursor&) const = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 add_pointer_t<_Ref> __address() const   = 0;
  };

  struct __sentinel : __erased<__sentinel>
  {
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 bool __at_end(const __cursor&) const = 0;
  };

  struct __target : __erased<__target>
  {
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 void __qualify(__cv, __cv) noexcept = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 __storage<__cursor> __begin()       = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 __storage<__sentinel> __end()       = 0;
    _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 _Size __reserve_hint()              = 0;
  };

  template <class _Iter>
  struct __cursor_model final : __cursor
  {
    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __clone(__storage<__cursor>& __out) const override
    {
      __out.__copy(*this);
    }
    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __relocate(__storage<__cursor>& __out) noexcept override
    {
      __out.template __emplace<__cursor_model>(::cuda::std::move(*this));
    }

    _Iter __it_;
    _CCCL_NO_UNIQUE_ADDRESS __bindings<_Iter> __bindings_;

    _CCCL_HOST_DEVICE_API constexpr __cursor_model(_Iter __it, __bindings<_Iter> __bindings_arg)
        : __it_(::cuda::std::move(__it))
        , __bindings_(__bindings_arg)
    {}

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 _Key __type() const noexcept override
    {
      return &__key<_Iter>;
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 _Ref __read() override
    {
      if constexpr (is_reference_v<_Ref>)
      {
        return __bindings_.__read_.__cast(*__it_);
      }
      else
      {
        return static_cast<_Ref>(*__it_);
      }
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 _RValueRef __move() override
    {
      if constexpr (is_reference_v<_RValueRef>)
      {
        return __bindings_.__move_.__cast(::cuda::std::ranges::iter_move(__it_));
      }
      else
      {
        return static_cast<_RValueRef>(::cuda::std::ranges::iter_move(__it_));
      }
    }

    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __next() override
    {
      ++__it_;
    }

    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __prev() override
    {
      if constexpr (bidirectional_iterator<_Iter>)
      {
        --__it_;
      }
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 bool __equal(const __cursor& __other) const override
    {
      if constexpr (forward_iterator<_Iter>)
      {
        return __other.__type() == __type() && __it_ == static_cast<const __cursor_model&>(__other).__it_;
      }
      return false;
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 bool __less(const __cursor& __other) const override
    {
      if constexpr (random_access_iterator<_Iter>)
      {
        _CCCL_ASSERT(__other.__type() == __type(), "incompatible any_view iterators");
        return __it_ < static_cast<const __cursor_model&>(__other).__it_;
      }
      ::cuda::std::unreachable();
    }

    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __advance(_Diff __n, bool __subtract) override
    {
      if constexpr (random_access_iterator<_Iter>)
      {
        using _Distance = iter_difference_t<_Iter>;
        if (__subtract)
        {
          __it_ -= static_cast<_Distance>(__n);
        }
        else
        {
          __it_ += static_cast<_Distance>(__n);
        }
      }
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 _Diff __distance(const __cursor& __other) const override
    {
      if constexpr (random_access_iterator<_Iter>)
      {
        _CCCL_ASSERT(__other.__type() == __type(), "incompatible any_view iterators");
        return static_cast<_Diff>(__it_ - static_cast<const __cursor_model&>(__other).__it_);
      }
      ::cuda::std::unreachable();
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 add_pointer_t<_Ref> __address() const override
    {
      if constexpr (contiguous_iterator<_Iter>
                    && is_convertible_v<add_pointer_t<iter_reference_t<_Iter>>, add_pointer_t<_Ref>>)
      {
        return ::cuda::std::to_address(__it_);
      }
      ::cuda::std::unreachable();
    }
  };

  template <class _Iter, class _Sent>
  struct __sentinel_model final : __sentinel
  {
    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __clone(__storage<__sentinel>& __out) const override
    {
      __out.__copy(*this);
    }
    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __relocate(__storage<__sentinel>& __out) noexcept override
    {
      __out.template __emplace<__sentinel_model>(::cuda::std::move(*this));
    }

    _Sent __end_;

    _CCCL_HOST_DEVICE_API constexpr explicit __sentinel_model(_Sent __end)
        : __end_(::cuda::std::move(__end))
    {}

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 bool __at_end(const __cursor& __it) const override
    {
      _CCCL_ASSERT(__it.__type() == &__key<_Iter>, "incompatible any_view sentinel");
      return static_cast<const __cursor_model<_Iter>&>(__it).__it_ == __end_;
    }
  };

  template <class _View>
  struct __target_model final : __target
  {
    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __clone(__storage<__target>& __out) const override
    {
      __out.__copy(*this);
    }
    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __relocate(__storage<__target>& __out) noexcept override
    {
      __out.template __emplace<__target_model>(::cuda::std::move(*this));
    }

    _View __view_;
    _CCCL_NO_UNIQUE_ADDRESS __bindings<iterator_t<_View>> __bindings_{};

    _CCCL_HOST_DEVICE_API constexpr explicit __target_model(_View __view)
        : __view_(::cuda::std::move(__view))
    {}

    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __qualify(__cv __read, __cv __move) noexcept override
    {
      __bindings_.__read_.__qualify(__read);
      __bindings_.__move_.__qualify(__move);
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __storage<__cursor> __begin() override
    {
      __storage<__cursor> __result;
      __result.template __emplace<__cursor_model<iterator_t<_View>>>(::cuda::std::ranges::begin(__view_), __bindings_);
      return __result;
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __storage<__sentinel> __end() override
    {
      __storage<__sentinel> __result;
      __result.template __emplace<__sentinel_model<iterator_t<_View>, sentinel_t<_View>>>(
        ::cuda::std::ranges::end(__view_));
      return __result;
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 _Size __reserve_hint() override
    {
      if constexpr (__has_hint<_View>)
      {
        return static_cast<_Size>(::cuda::std::ranges::__any_view::__hint(__view_, __priority_tag<2>{}));
      }
      else if constexpr (__forwards_hint<_View>)
      {
        return static_cast<_Size>(::cuda::std::ranges::__any_view::__hint(__view_.base(), __priority_tag<2>{}));
      }
      return 0;
    }
  };
};
} // namespace __any_view

//! @brief A type-erased view with a selectable traversal category and reference types.
//! Keep the view and its erased iterators in the execution space where they were created.
template <class _Element,
          any_view_options _Opts = any_view_options::input,
          class _Ref             = _Element&,
          class _RValueRef       = conditional_t<is_lvalue_reference_v<_Ref>, remove_reference_t<_Ref>&&, _Ref>,
          class _Diff            = ::cuda::_IotaDiffT<ptrdiff_t>>
class any_view
    : public view_interface<any_view<_Element, _Opts, _Ref, _RValueRef, _Diff>>
    , private __any_view::__copy_control<__any_view::__has(_Opts, any_view_options::copyable)>
{
  template <class, any_view_options, class, class, class>
  friend class any_view;

  using _Types = __any_view::__types<__any_view::__erased_ref_t<_Ref>, __any_view::__erased_ref_t<_RValueRef>, _Diff>;
  using _Size  = make_unsigned_t<_Diff>;

  static constexpr bool __forward     = __any_view::__has(_Opts, any_view_options::forward);
  static constexpr bool __bidir       = __any_view::__has(_Opts, any_view_options::bidirectional);
  static constexpr bool __random      = __any_view::__has(_Opts, any_view_options::random_access);
  static constexpr bool __contiguous  = __any_view::__has(_Opts, any_view_options::contiguous);
  static constexpr bool __sized       = __any_view::__has(_Opts, any_view_options::sized);
  static constexpr bool __approximate = __any_view::__has(_Opts, any_view_options::approximately_sized);
  static constexpr bool __borrowed    = __any_view::__has(_Opts, any_view_options::borrowed);
  static constexpr bool __copyable    = __any_view::__has(_Opts, any_view_options::copyable);

  static_assert(is_object_v<_Element>);
  static_assert(__any_view::__has(_Opts, any_view_options::input));
  static_assert(common_reference_with<_Ref&&, remove_cv_t<_Element>&>);
  static_assert(common_reference_with<_RValueRef&&, const remove_cv_t<_Element>&>);
  static_assert(__signed_integer_like<_Diff> && is_same_v<_Diff, remove_cv_t<_Diff>>);
  static_assert(!__contiguous || (is_same_v<_Ref, _Element&> && is_same_v<_RValueRef, _Element&&>) );

  __any_view::__storage<typename _Types::__target> __target_;

  template <class _Range>
  static constexpr bool __bindable =
    __any_view::__can_bind<_Ref, range_reference_t<_Range>>
    && __any_view::__can_bind<_RValueRef, range_rvalue_reference_t<_Range>>;

  template <class _Range, bool _Stored = false>
  [[nodiscard]] _CCCL_API static _CCCL_CONSTEVAL bool __supports_range() noexcept
  {
    using _Raw = remove_cvref_t<_Range>;
    if constexpr (!input_range<_Range>)
    {
      return false;
    }
    else
    {
      return (!__forward || forward_range<_Range>) && (!__bidir || bidirectional_range<_Range>)
          && (!__random || random_access_range<_Range>) && (!__sized || sized_range<_Range>)
          && (!__approximate || __any_view::__has_hint<_Range> || (_Stored && __any_view::__forwards_hint<_Range>) )
          && (!__contiguous
              || (contiguous_range<_Range>
                  && !__uses_nonqualification_pointer_conversion<add_pointer_t<range_reference_t<_Range>>,
                                                                 add_pointer_t<_Ref>>) )
          && (!__borrowed || (borrowed_range<_Range> && (!enable_view<_Raw> || borrowed_range<_Raw>) ))
          && (sizeof(range_difference_t<_Range>) <= sizeof(_Diff)) && __bindable<_Range>;
    }
  }

  template <class _Range>
  [[nodiscard]] _CCCL_API static _CCCL_CONSTEVAL bool __compatible() noexcept
  {
    using _Raw = remove_cvref_t<_Range>;
    if constexpr (is_same_v<_Raw, any_view>)
    {
      return false;
    }
    else if constexpr (!__supports_range<_Range>())
    {
      return false;
    }
    else if constexpr (!is_same_v<remove_reference_t<_Range>, _Raw> && enable_view<_Raw>)
    {
      // views::all copies a cv-qualified view into a mutable target. Checking
      // all_t here for every argument could make movability depend on itself.
      if constexpr (!__supports_range<_Raw, true>())
      {
        // A non-view lvalue is stored by reference and retains its qualifiers.
        return !view<_Raw>;
      }
    }
    return true;
  }

  template <class _Range>
  struct __same_target : false_type
  {};

  template <class _Other, any_view_options _OtherOpts, class _OtherRef, class _OtherRValueRef>
  struct __same_target<any_view<_Other, _OtherOpts, _OtherRef, _OtherRValueRef, _Diff>>
      : is_same<_Types, typename any_view<_Other, _OtherOpts, _OtherRef, _OtherRValueRef, _Diff>::_Types>
  {};

  class __iterator
      : public __any_view::__category<_Opts, _Ref>
      , private __any_view::__copy_control<__forward>
  {
    __any_view::__storage<typename _Types::__cursor> __pos_;

  public:
    using iterator_concept = __any_view::__concept_t<_Opts>;
    using value_type       = remove_cv_t<_Element>;
    using difference_type  = _Diff;

    _CCCL_TEMPLATE(bool _Enabled = __forward)
    _CCCL_REQUIRES(_Enabled)
    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __iterator() noexcept {}

    _CCCL_HOST_DEVICE_API
    _CCCL_CONSTEXPR_CXX20 explicit __iterator(__any_view::__storage<typename _Types::__cursor>&& __pos)
        : __pos_(::cuda::std::move(__pos))
    {}

    [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto __get() const noexcept -> typename _Types::__cursor*
    {
      return __pos_.__get();
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 _Ref operator*() const
    {
      if constexpr (is_reference_v<_Ref>)
      {
        return const_cast<_Ref>(__get()->__read());
      }
      else
      {
        return __get()->__read();
      }
    }

    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __iterator& operator++()
    {
      __get()->__next();
      return *this;
    }

    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 conditional_t<__forward, __iterator, void> operator++(int)
    {
      if constexpr (__forward)
      {
        auto __old = *this;
        ++*this;
        return __old;
      }
      else
      {
        ++*this;
      }
    }

    _CCCL_TEMPLATE(bool _Enabled = __bidir)
    _CCCL_REQUIRES(_Enabled)
    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __iterator& operator--()
    {
      __get()->__prev();
      return *this;
    }

    _CCCL_TEMPLATE(bool _Enabled = __bidir)
    _CCCL_REQUIRES(_Enabled)
    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __iterator operator--(int)
    {
      auto __old = *this;
      --*this;
      return __old;
    }

    _CCCL_TEMPLATE(bool _Enabled = __random)
    _CCCL_REQUIRES(_Enabled)
    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __iterator& operator+=(_Diff __n)
    {
      __get()->__advance(__n, false);
      return *this;
    }

    template <bool _Enabled = __random>
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend _CCCL_CONSTEXPR_CXX20 auto operator+(__iterator __it, _Diff __n)
      _CCCL_TRAILING_REQUIRES(__iterator)(_Enabled)
    {
      __it += __n;
      return __it;
    }

    _CCCL_TEMPLATE(bool _Enabled = __random)
    _CCCL_REQUIRES(_Enabled)
    _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __iterator& operator-=(_Diff __n)
    {
      __get()->__advance(__n, true);
      return *this;
    }

    template <bool _Enabled = __random>
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend _CCCL_CONSTEXPR_CXX20 auto operator-(__iterator __it, _Diff __n)
      _CCCL_TRAILING_REQUIRES(__iterator)(_Enabled)
    {
      __it -= __n;
      return __it;
    }

    template <bool _Enabled = __random>
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend _CCCL_CONSTEXPR_CXX20 auto operator+(_Diff __n, __iterator __it)
      _CCCL_TRAILING_REQUIRES(__iterator)(_Enabled)
    {
      __it += __n;
      return __it;
    }

    template <bool _Enabled = __random>
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend _CCCL_CONSTEXPR_CXX20 auto
    operator-(const __iterator& __x, const __iterator& __y) _CCCL_TRAILING_REQUIRES(_Diff)(_Enabled)
    {
      if (!__x.__get() && !__y.__get())
      {
        return 0;
      }
      _CCCL_ASSERT(__x.__get() && __y.__get(), "subtracting singular any_view iterators");
      return __x.__get()->__distance(*__y.__get());
    }

    _CCCL_TEMPLATE(bool _Enabled = __random)
    _CCCL_REQUIRES(_Enabled)
    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 _Ref operator[](_Diff __n) const
    {
      return *(*this + __n);
    }

    _CCCL_TEMPLATE(bool _Enabled = __contiguous)
    _CCCL_REQUIRES(_Enabled)
    [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 add_pointer_t<_Ref> operator->() const
    {
      auto* const __pos = __get();
      return __pos ? const_cast<add_pointer_t<_Ref>>(__pos->__address()) : nullptr;
    }

    template <bool _Enabled = __forward>
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend _CCCL_CONSTEXPR_CXX20 auto
    operator==(const __iterator& __x, const __iterator& __y) _CCCL_TRAILING_REQUIRES(bool)(_Enabled)
    {
      if (!__x.__get() || !__y.__get())
      {
        return __x.__get() == __y.__get();
      }
      return __x.__get()->__equal(*__y.__get());
    }
#if _CCCL_STD_VER <= 2017
    template <bool _Enabled = __forward>
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend auto operator!=(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(_Enabled)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017

    template <bool _Enabled = __random>
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend
      _CCCL_CONSTEXPR_CXX20 auto operator<(const __iterator& __x, const __iterator& __y)
        _CCCL_TRAILING_REQUIRES(bool)(_Enabled)
    {
      if (!__x.__get() && !__y.__get())
      {
        return false;
      }
      _CCCL_ASSERT(__x.__get() && __y.__get(), "comparing singular any_view iterators");
      return __x.__get()->__less(*__y.__get());
    }

    template <bool _Enabled = __random>
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend _CCCL_CONSTEXPR_CXX20 auto
    operator>(const __iterator& __x, const __iterator& __y) _CCCL_TRAILING_REQUIRES(bool)(_Enabled)
    {
      return __y < __x;
    }

    template <bool _Enabled = __random>
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend _CCCL_CONSTEXPR_CXX20 auto
    operator<=(const __iterator& __x, const __iterator& __y) _CCCL_TRAILING_REQUIRES(bool)(_Enabled)
    {
      return !(__y < __x);
    }

    template <bool _Enabled = __random>
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend _CCCL_CONSTEXPR_CXX20 auto
    operator>=(const __iterator& __x, const __iterator& __y) _CCCL_TRAILING_REQUIRES(bool)(_Enabled)
    {
      return !(__x < __y);
    }

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
    template <bool _Enabled = __random>
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr auto operator<=>(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(strong_ordering)(_Enabled)
    {
      return __x < __y ? strong_ordering::less : (__y < __x ? strong_ordering::greater : strong_ordering::equal);
    }
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()

    [[nodiscard]] _CCCL_HOST_DEVICE_API friend _CCCL_CONSTEXPR_CXX20 _RValueRef iter_move(const __iterator& __it)
    {
      if constexpr (is_reference_v<_RValueRef>)
      {
        return const_cast<_RValueRef>(__it.__get()->__move());
      }
      else
      {
        return __it.__get()->__move();
      }
    }
  };

  class __sentinel
  {
    __any_view::__storage<typename _Types::__sentinel> __end_;

  public:
    _CCCL_HIDE_FROM_ABI __sentinel() noexcept = default;

    _CCCL_HOST_DEVICE_API
    _CCCL_CONSTEXPR_CXX20 explicit __sentinel(__any_view::__storage<typename _Types::__sentinel>&& __end)
        : __end_(::cuda::std::move(__end))
    {}

    [[nodiscard]] _CCCL_HOST_DEVICE_API friend _CCCL_CONSTEXPR_CXX20 bool
    operator==(const __iterator& __it, const __sentinel& __sent)
    {
      if (!__it.__get() || !__sent.__end_.__get())
      {
        return !__it.__get() && !__sent.__end_.__get();
      }
      return __sent.__end_.__get()->__at_end(*__it.__get());
    }
#if _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_HOST_DEVICE_API friend bool operator==(const __sentinel& __sent, const __iterator& __it)
    {
      return __it == __sent;
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API friend bool operator!=(const __iterator& __it, const __sentinel& __sent)
    {
      return !(__it == __sent);
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API friend bool operator!=(const __sentinel& __sent, const __iterator& __it)
    {
      return !(__it == __sent);
    }
#endif // _CCCL_STD_VER <= 2017
  };

public:
  _CCCL_HIDE_FROM_ABI any_view() noexcept = default;

  _CCCL_TEMPLATE(class _Range)
  _CCCL_REQUIRES((__compatible<_Range>()))
  _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 any_view(_Range&& __range)
  {
    static_assert(viewable_range<_Range>, "any_view requires a viewable range");
    using _View = views::all_t<_Range>;
    static_assert(!__copyable || copyable<_View>, "the target view must be copyable");
    if constexpr (__same_target<remove_cvref_t<_Range>>::value)
    {
      __target_ = ::cuda::std::forward<_Range>(__range).__target_;
    }
    else
    {
      static_assert(__supports_range<_View, true>(), "the stored view must provide the requested range guarantees");
      __target_.template __emplace<typename _Types::template __target_model<_View>>(
        ::cuda::std::ranges::views::all(::cuda::std::forward<_Range>(__range)));
    }
    if (auto* __target = __target_.__get())
    {
      __target->__qualify(__any_view::__cv_of<_Ref>, __any_view::__cv_of<_RValueRef>);
    }
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __iterator begin()
  {
    return __iterator{
      __target_.__get() ? __target_.__get()->__begin() : __any_view::__storage<typename _Types::__cursor>{}};
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __sentinel end()
  {
    return __sentinel{
      __target_.__get() ? __target_.__get()->__end() : __any_view::__storage<typename _Types::__sentinel>{}};
  }

  _CCCL_TEMPLATE(bool _Enabled = __sized)
  _CCCL_REQUIRES(_Enabled)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 _Size size()
  {
    return __target_.__get() ? __target_.__get()->__reserve_hint() : 0;
  }

  _CCCL_TEMPLATE(bool _Enabled = __approximate)
  _CCCL_REQUIRES(_Enabled)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 _Size reserve_hint()
  {
    return __target_.__get() ? __target_.__get()->__reserve_hint() : 0;
  }

  _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void swap(any_view& __other) noexcept
  {
    ::cuda::std::swap(__target_, __other.__target_);
  }

  _CCCL_HOST_DEVICE_API friend _CCCL_CONSTEXPR_CXX20 void swap(any_view& __lhs, any_view& __rhs) noexcept
  {
    __lhs.swap(__rhs);
  }
};

template <class _Element, any_view_options _Opts, class _Ref, class _RValueRef, class _Diff>
inline constexpr bool enable_borrowed_range<any_view<_Element, _Opts, _Ref, _RValueRef, _Diff>> =
  __any_view::__has(_Opts, any_view_options::borrowed);

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_ANY_VIEW_H
