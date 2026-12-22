//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___ARGUMENT_ARGUMENT_H
#define _CUDA___ARGUMENT_ARGUMENT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__argument/argument_bounds.h>
#include <cuda/__type_traits/is_specialization_of.h>
#include <cuda/std/__algorithm/max_element.h>
#include <cuda/std/__algorithm/min_element.h>
#include <cuda/std/__cccl/assert.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__iterator/readable_traits.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_array.h>
#include <cuda/std/__type_traits/is_integer.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/remove_cv.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/void_t.h>
#include <cuda/std/__utility/cmp.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_ARGUMENT

struct __access;

// =====================================================================
// __element_type_of
// =====================================================================

template <class _Tp, class = void>
struct __element_type_from_member_iterator
{
  using type _CCCL_NODEBUG = _Tp;
};

template <class _Tp>
struct __element_type_from_member_iterator<_Tp, ::cuda::std::void_t<::cuda::std::iter_value_t<typename _Tp::iterator>>>
{
  using type _CCCL_NODEBUG = ::cuda::std::iter_value_t<typename _Tp::iterator>;
};

// Fallback: element type is the type itself.
template <class _Tp, class = void>
struct __element_type_of : __element_type_from_member_iterator<_Tp>
{};

template <class _Tp>
struct __element_type_of<_Tp, ::cuda::std::void_t<::cuda::std::iter_value_t<_Tp>>>
{
  using type _CCCL_NODEBUG = ::cuda::std::iter_value_t<_Tp>;
};

template <class _Tp>
using __element_type_of_t _CCCL_NODEBUG = typename __element_type_of<::cuda::std::remove_cvref_t<_Tp>>::type;

// =====================================================================
// __is_sequence_v
// =====================================================================

template <class _Tp>
inline constexpr bool __is_sequence_v =
  (::cuda::std::is_array_v<::cuda::std::remove_cvref_t<_Tp>> || ::cuda::std::ranges::range<_Tp>)
  || ::cuda::std::__has_random_access_traversal<_Tp>;

// =====================================================================
// __static_bound_in_range
// =====================================================================

// Whether `_To` can represent the compile-time value `_Value`. Checked for static bounds and for typed constants.
template <class _To, auto _Value>
_CCCL_API constexpr bool __static_bound_in_range() noexcept
{
  using _RawTo   = ::cuda::std::remove_cv_t<_To>;
  using _RawFrom = ::cuda::std::remove_cv_t<decltype(_Value)>;

  if constexpr (::cuda::std::__cccl_is_integer_v<_RawTo> && ::cuda::std::__cccl_is_integer_v<_RawFrom>)
  {
    return ::cuda::std::in_range<_RawTo>(_Value);
  }
  else if constexpr (::cuda::std::is_arithmetic_v<_RawTo> && ::cuda::std::is_arithmetic_v<_RawFrom>)
  {
    return static_cast<_RawFrom>(static_cast<_RawTo>(_Value)) == _Value;
  }
  else
  {
    return true;
  }
}

// =====================================================================
// constant
// =====================================================================

// Non-sequence wrappers intentionally do not reject types with a distinct element type.
// A pointer or iterator can represent either a single value or a sequence; the wrapper
// spelling carries that intent.

//! @brief Wraps a compile-time constant argument value.
template <auto _Value, class _Tp = ::cuda::std::remove_cvref_t<decltype(_Value)>>
class constant
{
public:
  using value_type                   = ::cuda::std::remove_cvref_t<_Tp>;
  using __element_type _CCCL_NODEBUG = value_type;

  // Only a constant with an explicit type converts its value. A value of its own type is taken as it is.
  static_assert(::cuda::std::is_same_v<value_type, ::cuda::std::remove_cv_t<decltype(_Value)>>
                  || ::cuda::args::__static_bound_in_range<value_type, _Value>(),
                "the value of a cuda::args::constant must be representable by its type");

  [[nodiscard]] _CCCL_API static constexpr value_type __get_value() noexcept
  {
    return static_cast<value_type>(_Value);
  }
};

//! @brief Wraps a compile-time constant argument sequence.
template <auto _Value>
class __constant_sequence
{
public:
  using value_type                   = ::cuda::std::remove_cvref_t<decltype(_Value)>;
  using __element_type _CCCL_NODEBUG = __element_type_of_t<value_type>;

  static_assert(__is_sequence_v<value_type>, "The value type of __constant_sequence must be a sequence");
};

// __assert_in_range
// =====================================================================

template <class _To, class _From>
_CCCL_API constexpr void __assert_in_range([[maybe_unused]] _From __val) noexcept
{
  if constexpr (::cuda::std::__cccl_is_cv_integer_v<_To> && ::cuda::std::__cccl_is_cv_integer_v<_From>)
  {
    _CCCL_ASSERT(::cuda::std::in_range<::cuda::std::remove_cv_t<_To>>(__val),
                 "runtime bound value overflows the element type");
  }
}

template <class _To, class _From>
[[nodiscard]] _CCCL_API constexpr _To __runtime_bound_cast(_From __val) noexcept
{
  ::cuda::args::__assert_in_range<_To>(__val);
  return static_cast<_To>(__val);
}

template <class _ElementType, class _Bounds>
inline constexpr bool __valid_bounds_v = false;

template <class _ElementType>
inline constexpr bool __valid_bounds_v<_ElementType, no_bounds> = true;

template <class _ElementType>
inline constexpr bool __valid_bounds_v<_ElementType, runtime_bounds<_ElementType>> = true;

template <class _ElementType, auto _Lowest, auto _Highest>
inline constexpr bool __valid_bounds_v<_ElementType, static_bounds<_Lowest, _Highest>> =
  ::cuda::args::__static_bound_in_range<_ElementType, _Lowest>()
  && ::cuda::args::__static_bound_in_range<_ElementType, _Highest>();

template <class _ElementType, class _Bounds>
_CCCL_API constexpr _ElementType __wrapper_static_lowest() noexcept
{
  if constexpr (::cuda::std::is_same_v<_Bounds, no_bounds> || __is_runtime_bounds_v<_Bounds>)
  {
    return ::cuda::args::__type_lowest<_ElementType>();
  }
  else
  {
    return static_cast<_ElementType>(_Bounds::lower());
  }
}

template <class _ElementType, class _Bounds>
_CCCL_API constexpr _ElementType __wrapper_static_highest() noexcept
{
  if constexpr (::cuda::std::is_same_v<_Bounds, no_bounds> || __is_runtime_bounds_v<_Bounds>)
  {
    return ::cuda::args::__type_highest<_ElementType>();
  }
  else
  {
    return static_cast<_ElementType>(_Bounds::upper());
  }
}

template <class _ElementType, class _Bounds>
_CCCL_API constexpr _ElementType __effective_lowest(runtime_bounds<_ElementType> __runtime_bounds) noexcept
{
  const auto __static_lowest = ::cuda::args::__wrapper_static_lowest<_ElementType, _Bounds>();
  return __static_lowest < __runtime_bounds.lower() ? __runtime_bounds.lower() : __static_lowest;
}

template <class _ElementType, class _Bounds>
_CCCL_API constexpr _ElementType __effective_highest(runtime_bounds<_ElementType> __runtime_bounds) noexcept
{
  const auto __static_highest = ::cuda::args::__wrapper_static_highest<_ElementType, _Bounds>();
  return __static_highest < __runtime_bounds.upper() ? __static_highest : __runtime_bounds.upper();
}

template <class _ElementType, class _Bounds>
_CCCL_API constexpr bool __has_bounds_intersection(runtime_bounds<_ElementType> __runtime_bounds) noexcept
{
  return ::cuda::args::__bounds_less_equal(::cuda::args::__effective_lowest<_ElementType, _Bounds>(__runtime_bounds),
                                           ::cuda::args::__effective_highest<_ElementType, _Bounds>(__runtime_bounds));
}

template <class _ElementType, class _Bounds>
_CCCL_API constexpr void __validate_bounds_intersection(runtime_bounds<_ElementType> __runtime_bounds) noexcept
{
  static_assert(__valid_bounds_v<_ElementType, _Bounds>,
                "argument wrapper bounds type must be cuda::args::no_bounds, cuda::args::runtime_bounds<element_type>, "
                "or cuda::args::static_bounds with values representable by the element type");
  _CCCL_VERIFY((::cuda::args::__has_bounds_intersection<_ElementType, _Bounds>(__runtime_bounds)),
               "static and runtime argument bounds do not intersect");
}

template <class _ElementType, class _Bounds>
_CCCL_API constexpr void __validate_static_element_bounds([[maybe_unused]] const _ElementType& __val) noexcept
{
  if constexpr (!::cuda::std::is_same_v<_Bounds, no_bounds> && !__is_runtime_bounds_v<_Bounds>)
  {
    _CCCL_ASSERT(
      (::cuda::args::__bounds_greater_equal(__val, ::cuda::args::__wrapper_static_lowest<_ElementType, _Bounds>())),
      "immediate argument value is below static lowest bound");
    _CCCL_ASSERT(
      (::cuda::args::__bounds_less_equal(__val, ::cuda::args::__wrapper_static_highest<_ElementType, _Bounds>())),
      "immediate argument value is above static highest bound");
  }
}

template <class _ElementType>
_CCCL_API constexpr void __validate_runtime_element_bounds(
  [[maybe_unused]] const _ElementType& __val, [[maybe_unused]] runtime_bounds<_ElementType> __runtime_bounds) noexcept
{
  _CCCL_ASSERT((::cuda::args::__bounds_greater_equal(__val, __runtime_bounds.lower())),
               "immediate argument value is below runtime lower bound");
  _CCCL_ASSERT((::cuda::args::__bounds_less_equal(__val, __runtime_bounds.upper())),
               "immediate argument value is above runtime upper bound");
}

// =====================================================================
// immediate
// =====================================================================

//! @brief Wraps a runtime argument value with optional bounds.
//!
//! The value is host-accessible at API call time.
template <class _Arg, class _StaticBounds = no_bounds>
class immediate
{
public:
  using __element_type _CCCL_NODEBUG = __element_type_of_t<_Arg>;

  static_assert(__valid_bounds_v<__element_type, _StaticBounds> && !__is_runtime_bounds_v<_StaticBounds>,
                "argument wrapper bounds type must be cuda::args::no_bounds or cuda::args::static_bounds with "
                "values representable by the element type");

private:
  friend struct __access;

  _Arg __arg_;

  _CCCL_API constexpr void __validate_value() const noexcept
  {
    if constexpr (::cuda::std::is_same_v<::cuda::std::remove_cvref_t<_Arg>, __element_type>
                  && ::cuda::std::is_arithmetic_v<__element_type>)
    {
      ::cuda::args::__validate_static_element_bounds<__element_type, _StaticBounds>(__arg_);
    }
  }

public:
  _CCCL_API constexpr immediate(_Arg __arg) noexcept
      : __arg_{::cuda::std::move(__arg)}
  {
    __validate_value();
  }

  _CCCL_API constexpr immediate(_Arg __arg, _StaticBounds) noexcept
      : __arg_{::cuda::std::move(__arg)}
  {
    __validate_value();
  }
};

#ifndef _CCCL_DOXYGEN_INVOKED
template <class _Arg, auto _Lowest, auto _Highest>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES immediate(_Arg, static_bounds<_Lowest, _Highest>)
  -> immediate<_Arg, static_bounds<_Lowest, _Highest>>;

#endif // _CCCL_DOXYGEN_INVOKED

// =====================================================================
// __immediate_sequence
// =====================================================================

//! @brief Wraps a runtime argument sequence with optional bounds.
template <class _Arg, class _StaticBounds = no_bounds>
class __immediate_sequence
{
public:
  using __element_type _CCCL_NODEBUG = __element_type_of_t<_Arg>;

  static_assert(__is_sequence_v<_Arg>, "immediate sequence arguments must have a distinct element type");
  static_assert(__valid_bounds_v<__element_type, _StaticBounds> && !__is_runtime_bounds_v<_StaticBounds>,
                "argument wrapper bounds type must be cuda::args::no_bounds or cuda::args::static_bounds with "
                "values representable by the element type");

private:
  friend struct __access;

  _Arg __arg_;
  runtime_bounds<__element_type> __runtime_bounds_{};

  _CCCL_API constexpr void __validate_bounds() const noexcept
  {
    ::cuda::args::__validate_bounds_intersection<__element_type, _StaticBounds>(__runtime_bounds_);
  }

  _CCCL_API constexpr void __validate_element(const __element_type& __val) const noexcept
  {
    ::cuda::args::__validate_static_element_bounds<__element_type, _StaticBounds>(__val);
    ::cuda::args::__validate_runtime_element_bounds(__val, __runtime_bounds_);
  }

  _CCCL_API constexpr void __validate_value() const noexcept
  {
    if constexpr (::cuda::std::__has_random_access_traversal<_Arg>)
    { // FIXME: (miscco) This is broken. we do not know the size of the sequence
    }
    else if constexpr (__is_sequence_v<_Arg> && !::cuda::std::__has_random_access_traversal<_Arg>
                       && ::cuda::std::is_arithmetic_v<__element_type>)
    {
      for (const auto& __a : __arg_)
      {
        __validate_element(__a);
      }
    }
  }

public:
  _CCCL_API constexpr __immediate_sequence(_Arg __arg) noexcept
      : __arg_{::cuda::std::move(__arg)}
  {
    __validate_bounds();
    __validate_value();
  }

  _CCCL_API constexpr __immediate_sequence(_Arg __arg, _StaticBounds) noexcept
      : __arg_{::cuda::std::move(__arg)}
  {
    __validate_bounds();
    __validate_value();
  }

  template <class _BoundsTp>
  _CCCL_API constexpr __immediate_sequence(_Arg __arg, runtime_bounds<_BoundsTp> __rb) noexcept
      : __arg_{::cuda::std::move(__arg)}
      , __runtime_bounds_{::cuda::args::__runtime_bound_cast<__element_type>(__rb.lower()),
                          ::cuda::args::__runtime_bound_cast<__element_type>(__rb.upper())}
  {
    __validate_bounds();
    __validate_value();
  }

  template <class _BoundsTp>
  _CCCL_API constexpr __immediate_sequence(_Arg __arg, _StaticBounds, runtime_bounds<_BoundsTp> __rb) noexcept
      : __arg_{::cuda::std::move(__arg)}
      , __runtime_bounds_{::cuda::args::__runtime_bound_cast<__element_type>(__rb.lower()),
                          ::cuda::args::__runtime_bound_cast<__element_type>(__rb.upper())}
  {
    __validate_bounds();
    __validate_value();
  }

  template <class _BoundsTp>
  _CCCL_API constexpr __immediate_sequence(_Arg __arg, runtime_bounds<_BoundsTp> __rb, _StaticBounds __sb) noexcept
      : __immediate_sequence(::cuda::std::move(__arg), __sb, __rb)
  {}
};

#ifndef _CCCL_DOXYGEN_INVOKED
template <class _Arg, auto _Lowest, auto _Highest>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES __immediate_sequence(_Arg, static_bounds<_Lowest, _Highest>)
  -> __immediate_sequence<_Arg, static_bounds<_Lowest, _Highest>>;

template <class _Arg, auto _Lowest, auto _Highest, class _Tp>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES __immediate_sequence(_Arg, static_bounds<_Lowest, _Highest>, runtime_bounds<_Tp>)
  -> __immediate_sequence<_Arg, static_bounds<_Lowest, _Highest>>;

template <class _Arg, class _Tp, auto _Lowest, auto _Highest>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES __immediate_sequence(_Arg, runtime_bounds<_Tp>, static_bounds<_Lowest, _Highest>)
  -> __immediate_sequence<_Arg, static_bounds<_Lowest, _Highest>>;
#endif // _CCCL_DOXYGEN_INVOKED

// =====================================================================
// __deferred_base / deferred / deferred_sequence
// =====================================================================

//! @brief Common base for deferred argument wrappers.
template <class _Arg, class _Bounds = no_bounds>
class __deferred_base
{
public:
  using __element_type _CCCL_NODEBUG = __element_type_of_t<_Arg>;

  static_assert(__valid_bounds_v<__element_type, _Bounds>,
                "argument wrapper bounds type must be cuda::args::no_bounds, cuda::args::runtime_bounds<element_type>, "
                "or cuda::args::static_bounds with values representable by the element type");

private:
  friend struct __access;

  _Arg __arg_;
  runtime_bounds<__element_type> __runtime_bounds_{};

public:
  _CCCL_TEMPLATE(class _BoundsT = _Bounds)
  _CCCL_REQUIRES((!__is_runtime_bounds_v<_BoundsT>) )
  _CCCL_API constexpr __deferred_base(_Arg __arg) noexcept
      : __arg_{::cuda::std::move(__arg)}
  {
    ::cuda::args::__validate_bounds_intersection<__element_type, _Bounds>(__runtime_bounds_);
  }

  _CCCL_TEMPLATE(class _BoundsT = _Bounds)
  _CCCL_REQUIRES((!__is_runtime_bounds_v<_BoundsT>) )
  _CCCL_API constexpr __deferred_base(_Arg __arg, _Bounds) noexcept
      : __arg_{::cuda::std::move(__arg)}
  {
    ::cuda::args::__validate_bounds_intersection<__element_type, _Bounds>(__runtime_bounds_);
  }

  _CCCL_TEMPLATE(class _BoundsTp, class _BoundsT = _Bounds)
  _CCCL_REQUIRES((!::cuda::std::is_same_v<_BoundsT, no_bounds>) )
  _CCCL_API constexpr __deferred_base(_Arg __arg, runtime_bounds<_BoundsTp> __rb) noexcept
      : __arg_{::cuda::std::move(__arg)}
      , __runtime_bounds_{::cuda::args::__runtime_bound_cast<__element_type>(__rb.lower()),
                          ::cuda::args::__runtime_bound_cast<__element_type>(__rb.upper())}
  {
    ::cuda::args::__validate_bounds_intersection<__element_type, _Bounds>(__runtime_bounds_);
  }

  _CCCL_TEMPLATE(class _BoundsTp, class _BoundsT = _Bounds)
  _CCCL_REQUIRES(__is_static_bounds_v<_BoundsT>)
  _CCCL_API constexpr __deferred_base(_Arg __arg, _Bounds, runtime_bounds<_BoundsTp> __rb) noexcept
      : __arg_{::cuda::std::move(__arg)}
      , __runtime_bounds_{::cuda::args::__runtime_bound_cast<__element_type>(__rb.lower()),
                          ::cuda::args::__runtime_bound_cast<__element_type>(__rb.upper())}
  {
    ::cuda::args::__validate_bounds_intersection<__element_type, _Bounds>(__runtime_bounds_);
  }

  _CCCL_TEMPLATE(class _BoundsTp, class _BoundsT = _Bounds)
  _CCCL_REQUIRES(__is_static_bounds_v<_BoundsT>)
  _CCCL_API constexpr __deferred_base(_Arg __arg, runtime_bounds<_BoundsTp> __rb, _Bounds __sb) noexcept
      : __deferred_base(::cuda::std::move(__arg), __sb, __rb)
  {}
};

//! @brief Wraps a reference to a single value that becomes available in stream order.
//!
//! @tparam _Bounds @c no_bounds, @c runtime_bounds<element_type>, or @c static_bounds<Low,High>.
//!
//! Deduction records runtime-only bounds or, when supplied, static bounds. Effective bounds intersect both ranges:
//! the larger lower bound and the smaller upper bound. Runtime bounds require a bounds type other than @c no_bounds.
template <class _Arg, class _Bounds = no_bounds>
class deferred : public __deferred_base<_Arg, _Bounds>
{
public:
  using __deferred_base<_Arg, _Bounds>::__deferred_base;
};

template <class _Tp>
inline constexpr bool __is_deferred_v = ::cuda::__is_specialization_of_v<_Tp, deferred>;

#ifndef _CCCL_DOXYGEN_INVOKED
template <class _Arg>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES deferred(_Arg) -> deferred<_Arg>;

template <class _Arg, auto _Lowest, auto _Highest>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES deferred(_Arg, static_bounds<_Lowest, _Highest>)
  -> deferred<_Arg, static_bounds<_Lowest, _Highest>>;

template <class _Arg, class _Tp>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES deferred(_Arg, runtime_bounds<_Tp>)
  -> deferred<_Arg, runtime_bounds<__element_type_of_t<_Arg>>>;

template <class _Arg, auto _Lowest, auto _Highest, class _Tp>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES deferred(_Arg, static_bounds<_Lowest, _Highest>, runtime_bounds<_Tp>)
  -> deferred<_Arg, static_bounds<_Lowest, _Highest>>;

template <class _Arg, class _Tp, auto _Lowest, auto _Highest>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES deferred(_Arg, runtime_bounds<_Tp>, static_bounds<_Lowest, _Highest>)
  -> deferred<_Arg, static_bounds<_Lowest, _Highest>>;
#endif // _CCCL_DOXYGEN_INVOKED

//! @brief Wraps a reference to a sequence of values that becomes available in stream order.
//!
//! Bounds deduction and effective ranges follow @c deferred.
//! @see deferred
template <class _Arg, class _Bounds = no_bounds>
class deferred_sequence : public __deferred_base<_Arg, _Bounds>
{
public:
  static_assert(__is_sequence_v<_Arg>, "deferred sequence arguments must have a distinct element type");

  using __deferred_base<_Arg, _Bounds>::__deferred_base;
};

#ifndef _CCCL_DOXYGEN_INVOKED
template <class _Arg>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES deferred_sequence(_Arg) -> deferred_sequence<_Arg>;

template <class _Arg, auto _Lowest, auto _Highest>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES deferred_sequence(_Arg, static_bounds<_Lowest, _Highest>)
  -> deferred_sequence<_Arg, static_bounds<_Lowest, _Highest>>;

template <class _Arg, class _Tp>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES deferred_sequence(_Arg, runtime_bounds<_Tp>)
  -> deferred_sequence<_Arg, runtime_bounds<__element_type_of_t<_Arg>>>;

template <class _Arg, auto _Lowest, auto _Highest, class _Tp>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES deferred_sequence(_Arg, static_bounds<_Lowest, _Highest>, runtime_bounds<_Tp>)
  -> deferred_sequence<_Arg, static_bounds<_Lowest, _Highest>>;

template <class _Arg, class _Tp, auto _Lowest, auto _Highest>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES deferred_sequence(_Arg, runtime_bounds<_Tp>, static_bounds<_Lowest, _Highest>)
  -> deferred_sequence<_Arg, static_bounds<_Lowest, _Highest>>;
#endif // _CCCL_DOXYGEN_INVOKED

// =====================================================================
// __access
// =====================================================================

struct __access
{
  template <class _Arg, class _StaticBounds>
  [[nodiscard]] _CCCL_API static constexpr _Arg& __arg(immediate<_Arg, _StaticBounds>& __wrapper) noexcept
  {
    return __wrapper.__arg_;
  }

  template <class _Arg, class _StaticBounds>
  [[nodiscard]] _CCCL_API static constexpr const _Arg& __arg(const immediate<_Arg, _StaticBounds>& __wrapper) noexcept
  {
    return __wrapper.__arg_;
  }

  template <class _Arg, class _StaticBounds>
  [[nodiscard]] _CCCL_API static constexpr _Arg&& __arg(immediate<_Arg, _StaticBounds>&& __wrapper) noexcept
  {
    return ::cuda::std::move(__wrapper.__arg_);
  }

  template <class _Arg, class _StaticBounds>
  [[nodiscard]] _CCCL_API static constexpr _Arg& __arg(__immediate_sequence<_Arg, _StaticBounds>& __wrapper) noexcept
  {
    return __wrapper.__arg_;
  }

  template <class _Arg, class _StaticBounds>
  [[nodiscard]] _CCCL_API static constexpr const _Arg&
  __arg(const __immediate_sequence<_Arg, _StaticBounds>& __wrapper) noexcept
  {
    return __wrapper.__arg_;
  }

  template <class _Arg, class _StaticBounds>
  [[nodiscard]] _CCCL_API static constexpr _Arg&& __arg(__immediate_sequence<_Arg, _StaticBounds>&& __wrapper) noexcept
  {
    return ::cuda::std::move(__wrapper.__arg_);
  }

  template <class _Arg, class _Bounds>
  [[nodiscard]] _CCCL_API static constexpr _Arg& __arg(__deferred_base<_Arg, _Bounds>& __wrapper) noexcept
  {
    return __wrapper.__arg_;
  }

  template <class _Arg, class _Bounds>
  [[nodiscard]] _CCCL_API static constexpr const _Arg& __arg(const __deferred_base<_Arg, _Bounds>& __wrapper) noexcept
  {
    return __wrapper.__arg_;
  }

  template <class _Arg, class _Bounds>
  [[nodiscard]] _CCCL_API static constexpr _Arg&& __arg(__deferred_base<_Arg, _Bounds>&& __wrapper) noexcept
  {
    return ::cuda::std::move(__wrapper.__arg_);
  }

  template <class _Arg, class _StaticBounds>
  [[nodiscard]] _CCCL_API static constexpr runtime_bounds<__element_type_of_t<_Arg>>&
  __runtime_bounds(__immediate_sequence<_Arg, _StaticBounds>& __wrapper) noexcept
  {
    return __wrapper.__runtime_bounds_;
  }

  template <class _Arg, class _StaticBounds>
  [[nodiscard]] _CCCL_API static constexpr const runtime_bounds<__element_type_of_t<_Arg>>&
  __runtime_bounds(const __immediate_sequence<_Arg, _StaticBounds>& __wrapper) noexcept
  {
    return __wrapper.__runtime_bounds_;
  }

  template <class _Arg, class _Bounds>
  [[nodiscard]] _CCCL_API static constexpr runtime_bounds<__element_type_of_t<_Arg>>&
  __runtime_bounds(__deferred_base<_Arg, _Bounds>& __wrapper) noexcept
  {
    return __wrapper.__runtime_bounds_;
  }

  template <class _Arg, class _Bounds>
  [[nodiscard]] _CCCL_API static constexpr const runtime_bounds<__element_type_of_t<_Arg>>&
  __runtime_bounds(const __deferred_base<_Arg, _Bounds>& __wrapper) noexcept
  {
    return __wrapper.__runtime_bounds_;
  }
};

// =====================================================================
// __unwrap
// =====================================================================

template <class _Tp>
inline constexpr bool __is_wrapper_v = false;
template <class _Arg, class _StaticBounds>
inline constexpr bool __is_wrapper_v<immediate<_Arg, _StaticBounds>> = true;
template <auto _Value, class _Tp>
inline constexpr bool __is_wrapper_v<constant<_Value, _Tp>> = true;
template <auto _Value>
inline constexpr bool __is_wrapper_v<__constant_sequence<_Value>> = true;
template <class _Arg, class _StaticBounds>
inline constexpr bool __is_wrapper_v<__immediate_sequence<_Arg, _StaticBounds>> = true;
template <class _Arg, class _Bounds>
inline constexpr bool __is_wrapper_v<deferred<_Arg, _Bounds>> = true;
template <class _Arg, class _Bounds>
inline constexpr bool __is_wrapper_v<deferred_sequence<_Arg, _Bounds>> = true;

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES((!__is_wrapper_v<::cuda::std::remove_cvref_t<_Tp>>) )
[[nodiscard]] _CCCL_API constexpr _Tp&& __unwrap(_Tp&& __arg) noexcept
{
  return ::cuda::std::forward<_Tp>(__arg);
}

template <class _Arg, class _StaticBounds>
[[nodiscard]] _CCCL_API constexpr _Arg& __unwrap(immediate<_Arg, _StaticBounds>& __arg) noexcept
{
  return __access::__arg(__arg);
}

template <class _Arg, class _StaticBounds>
[[nodiscard]] _CCCL_API constexpr const _Arg& __unwrap(const immediate<_Arg, _StaticBounds>& __arg) noexcept
{
  return __access::__arg(__arg);
}

template <class _Arg, class _StaticBounds>
[[nodiscard]] _CCCL_API constexpr _Arg __unwrap(immediate<_Arg, _StaticBounds>&& __arg) noexcept
{
  return __access::__arg(::cuda::std::move(__arg));
}

template <auto _Value, class _Tp>
[[nodiscard]]
_CCCL_API constexpr typename constant<_Value, _Tp>::value_type __unwrap(const constant<_Value, _Tp>&) noexcept
{
  return constant<_Value, _Tp>::__get_value();
}

template <auto _Value>
[[nodiscard]] _CCCL_API constexpr ::cuda::std::remove_cvref_t<decltype(_Value)>
__unwrap(const __constant_sequence<_Value>&) noexcept
{
  return _Value;
}

template <class _Arg, class _StaticBounds>
[[nodiscard]] _CCCL_API constexpr _Arg& __unwrap(__immediate_sequence<_Arg, _StaticBounds>& __arg) noexcept
{
  return __access::__arg(__arg);
}

template <class _Arg, class _StaticBounds>
[[nodiscard]] _CCCL_API constexpr const _Arg& __unwrap(const __immediate_sequence<_Arg, _StaticBounds>& __arg) noexcept
{
  return __access::__arg(__arg);
}

template <class _Arg, class _StaticBounds>
[[nodiscard]] _CCCL_API constexpr _Arg __unwrap(__immediate_sequence<_Arg, _StaticBounds>&& __arg) noexcept
{
  return __access::__arg(::cuda::std::move(__arg));
}

template <class _Arg, class _Bounds>
[[nodiscard]] _CCCL_API constexpr _Arg& __unwrap(deferred<_Arg, _Bounds>& __arg) noexcept
{
  return __access::__arg(__arg);
}

template <class _Arg, class _Bounds>
[[nodiscard]] _CCCL_API constexpr const _Arg& __unwrap(const deferred<_Arg, _Bounds>& __arg) noexcept
{
  return __access::__arg(__arg);
}

template <class _Arg, class _Bounds>
[[nodiscard]] _CCCL_API constexpr _Arg __unwrap(deferred<_Arg, _Bounds>&& __arg) noexcept
{
  return __access::__arg(::cuda::std::move(__arg));
}

template <class _Arg, class _Bounds>
[[nodiscard]] _CCCL_API constexpr _Arg& __unwrap(deferred_sequence<_Arg, _Bounds>& __arg) noexcept
{
  return __access::__arg(__arg);
}

template <class _Arg, class _Bounds>
[[nodiscard]] _CCCL_API constexpr const _Arg& __unwrap(const deferred_sequence<_Arg, _Bounds>& __arg) noexcept
{
  return __access::__arg(__arg);
}

template <class _Arg, class _Bounds>
[[nodiscard]] _CCCL_API constexpr _Arg __unwrap(deferred_sequence<_Arg, _Bounds>&& __arg) noexcept
{
  return __access::__arg(::cuda::std::move(__arg));
}

template <auto _Value, class _Tp>
_CCCL_API constexpr auto __constant_compute_lowest() noexcept
{
  return constant<_Value, _Tp>::__get_value();
}

template <auto _Value, class _Tp>
_CCCL_API constexpr auto __constant_compute_highest() noexcept
{
  return constant<_Value, _Tp>::__get_value();
}

template <auto _Value>
_CCCL_API constexpr auto __constant_sequence_compute_lowest() noexcept
{
  using _ElementType = __element_type_of_t<::cuda::std::remove_cvref_t<decltype(_Value)>>;
  auto __first       = _Value.begin();
  auto __last        = _Value.end();

  if (__first == __last)
  {
    return ::cuda::args::__type_lowest<_ElementType>();
  }
  return static_cast<_ElementType>(*::cuda::std::min_element(__first, __last));
}

template <auto _Value>
_CCCL_API constexpr auto __constant_sequence_compute_highest() noexcept
{
  using _ElementType = __element_type_of_t<::cuda::std::remove_cvref_t<decltype(_Value)>>;
  auto __first       = _Value.begin();
  auto __last        = _Value.end();

  if (__first == __last)
  {
    return ::cuda::args::__type_highest<_ElementType>();
  }
  return static_cast<_ElementType>(*::cuda::std::max_element(__first, __last));
}

// =====================================================================
// __traits
// =====================================================================

//! @brief Traits for argument wrappers and plain argument values.
//!
//! Models @c numeric_limits for bounds: @c lowest is the lower bound, @c highest is the upper bound.
//! @c has_bounds is true when the argument type guarantees bounds. @c has_static_bounds is true when those bounds
//! are known at compile time. A plain item count has both flags set to false because it carries the count itself.
//! An immediate sequence can store runtime bounds even when its type has @c has_bounds set to false.
//! To require bounds only for deferred counts, check <tt>!traits::is_deferred || traits::has_bounds</tt>.
template <class _Tp>
struct __traits_impl
{
  using value_type                        = _Tp;
  using element_type                      = __element_type_of_t<_Tp>;
  static constexpr bool has_static_bounds = false;
  static constexpr bool has_bounds        = has_static_bounds;
  static constexpr bool is_constant       = false;
  static constexpr bool is_deferred       = false;
  static constexpr bool is_single_value   = true;
  static constexpr element_type lowest    = ::cuda::args::__type_lowest<element_type>();
  static constexpr element_type highest   = ::cuda::args::__type_highest<element_type>();
};

template <auto _Value, class _Tp>
struct __traits_impl<constant<_Value, _Tp>>
{
  using value_type                        = typename constant<_Value, _Tp>::value_type;
  using element_type                      = value_type;
  static constexpr bool has_static_bounds = true;
  static constexpr bool has_bounds        = has_static_bounds;
  static constexpr bool is_constant       = true;
  static constexpr bool is_deferred       = false;
  static constexpr bool is_single_value   = true;
  static constexpr element_type lowest    = ::cuda::args::__constant_compute_lowest<_Value, _Tp>();
  static constexpr element_type highest   = ::cuda::args::__constant_compute_highest<_Value, _Tp>();
};

template <class _Arg, class _StaticBounds>
struct __traits_impl<immediate<_Arg, _StaticBounds>>
{
  using value_type   = _Arg;
  using element_type = __element_type_of_t<_Arg>;
  static_assert(__valid_bounds_v<element_type, _StaticBounds> && !__is_runtime_bounds_v<_StaticBounds>,
                "argument wrapper bounds type must be cuda::args::no_bounds or cuda::args::static_bounds with "
                "values representable by the element type");

  static constexpr bool has_static_bounds = __is_static_bounds_v<_StaticBounds>;
  static constexpr bool has_bounds        = has_static_bounds;
  static constexpr bool is_constant       = false;
  static constexpr bool is_deferred       = false;
  static constexpr bool is_single_value   = true;
  static constexpr element_type lowest    = ::cuda::args::__wrapper_static_lowest<element_type, _StaticBounds>();
  static constexpr element_type highest   = ::cuda::args::__wrapper_static_highest<element_type, _StaticBounds>();
};

template <auto _Value>
struct __traits_impl<__constant_sequence<_Value>>
{
  using value_type   = ::cuda::std::remove_cvref_t<decltype(_Value)>;
  using element_type = __element_type_of_t<value_type>;
  static_assert(__is_sequence_v<value_type>, "The value type of __constant_sequence must be a sequence");
  static constexpr bool has_static_bounds = true;
  static constexpr bool has_bounds        = has_static_bounds;
  static constexpr bool is_constant       = true;
  static constexpr bool is_deferred       = false;
  static constexpr bool is_single_value   = false;
  static constexpr element_type lowest    = ::cuda::args::__constant_sequence_compute_lowest<_Value>();
  static constexpr element_type highest   = ::cuda::args::__constant_sequence_compute_highest<_Value>();
};

template <class _Arg, class _StaticBounds>
struct __traits_impl<__immediate_sequence<_Arg, _StaticBounds>>
{
  using value_type   = _Arg;
  using element_type = __element_type_of_t<_Arg>;
  static_assert(__is_sequence_v<value_type>, "immediate sequence arguments must have a distinct element type");
  static_assert(__valid_bounds_v<element_type, _StaticBounds> && !__is_runtime_bounds_v<_StaticBounds>,
                "argument wrapper bounds type must be cuda::args::no_bounds or cuda::args::static_bounds with "
                "values representable by the element type");

  static constexpr bool has_static_bounds = __is_static_bounds_v<_StaticBounds>;
  static constexpr bool has_bounds        = has_static_bounds;
  static constexpr bool is_constant       = false;
  static constexpr bool is_deferred       = false;
  static constexpr bool is_single_value   = false;
  static constexpr element_type lowest    = ::cuda::args::__wrapper_static_lowest<element_type, _StaticBounds>();
  static constexpr element_type highest   = ::cuda::args::__wrapper_static_highest<element_type, _StaticBounds>();
};

// Flags classify _Bounds, not stored values. Runtime-only tags have has_bounds && !has_static_bounds.
template <class _Arg, class _Bounds>
struct __traits_impl<deferred<_Arg, _Bounds>>
{
  using value_type   = _Arg;
  using element_type = __element_type_of_t<_Arg>;
  static_assert(__valid_bounds_v<element_type, _Bounds>,
                "argument wrapper bounds type must be cuda::args::no_bounds, cuda::args::runtime_bounds<element_type>, "
                "or cuda::args::static_bounds with values representable by the element type");

  static constexpr bool has_bounds        = !::cuda::std::is_same_v<_Bounds, no_bounds>;
  static constexpr bool has_static_bounds = __is_static_bounds_v<_Bounds>;
  static constexpr bool is_constant       = false;
  static constexpr bool is_deferred       = true;
  static constexpr bool is_single_value   = true;
  static constexpr element_type lowest    = ::cuda::args::__wrapper_static_lowest<element_type, _Bounds>();
  static constexpr element_type highest   = ::cuda::args::__wrapper_static_highest<element_type, _Bounds>();
};

template <class _Arg, class _Bounds>
struct __traits_impl<deferred_sequence<_Arg, _Bounds>>
{
  using value_type   = _Arg;
  using element_type = __element_type_of_t<_Arg>;
  static_assert(__is_sequence_v<value_type>, "deferred sequence arguments must have a distinct element type");
  static_assert(__valid_bounds_v<element_type, _Bounds>,
                "argument wrapper bounds type must be cuda::args::no_bounds, cuda::args::runtime_bounds<element_type>, "
                "or cuda::args::static_bounds with values representable by the element type");

  static constexpr bool has_bounds        = !::cuda::std::is_same_v<_Bounds, no_bounds>;
  static constexpr bool has_static_bounds = __is_static_bounds_v<_Bounds>;
  static constexpr bool is_constant       = false;
  static constexpr bool is_deferred       = true;
  static constexpr bool is_single_value   = false;
  static constexpr element_type lowest    = ::cuda::args::__wrapper_static_lowest<element_type, _Bounds>();
  static constexpr element_type highest   = ::cuda::args::__wrapper_static_highest<element_type, _Bounds>();
};

template <class _Tp>
struct __traits : __traits_impl<::cuda::std::remove_cvref_t<_Tp>>
{};

// =====================================================================
// __lowest_ / __highest_ — free functions
// =====================================================================

//! @brief Returns the effective lowest bound, combining static and runtime bounds.
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES((!__is_wrapper_v<::cuda::std::remove_cv_t<_Tp>>) )
[[nodiscard]] _CCCL_API constexpr auto __lowest_(_Tp __arg) noexcept
{
  if constexpr (__is_sequence_v<_Tp>)
  {
    return ::cuda::args::__type_lowest<__element_type_of_t<_Tp>>();
  }
  else
  {
    return __arg;
  }
}

template <auto _Value, class _Tp>
[[nodiscard]] _CCCL_API constexpr auto __lowest_(constant<_Value, _Tp>) noexcept
{
  return ::cuda::args::__constant_compute_lowest<_Value, _Tp>();
}

template <auto _Value>
[[nodiscard]] _CCCL_API constexpr auto __lowest_(__constant_sequence<_Value>) noexcept
{
  return ::cuda::args::__constant_sequence_compute_lowest<_Value>();
}

template <class _Arg, class _StaticBounds>
[[nodiscard]] _CCCL_API constexpr auto __lowest_(immediate<_Arg, _StaticBounds> __arg) noexcept
{
  return __access::__arg(__arg);
}

template <class _Arg, class _StaticBounds>
[[nodiscard]] _CCCL_API constexpr auto __lowest_(__immediate_sequence<_Arg, _StaticBounds> __arg) noexcept
{
  using _ET                    = __element_type_of_t<_Arg>;
  const auto& __runtime_bounds = __access::__runtime_bounds(__arg);
  ::cuda::args::__validate_bounds_intersection<_ET, _StaticBounds>(__runtime_bounds);
  return ::cuda::args::__effective_lowest<_ET, _StaticBounds>(__runtime_bounds);
}

template <class _Arg, class _Bounds>
[[nodiscard]] _CCCL_API constexpr auto __lowest_(deferred<_Arg, _Bounds> __arg) noexcept
{
  using _ET                    = __element_type_of_t<_Arg>;
  const auto& __runtime_bounds = __access::__runtime_bounds(__arg);
  ::cuda::args::__validate_bounds_intersection<_ET, _Bounds>(__runtime_bounds);
  return ::cuda::args::__effective_lowest<_ET, _Bounds>(__runtime_bounds);
}

template <class _Arg, class _Bounds>
[[nodiscard]] _CCCL_API constexpr auto __lowest_(deferred_sequence<_Arg, _Bounds> __arg) noexcept
{
  using _ET                    = __element_type_of_t<_Arg>;
  const auto& __runtime_bounds = __access::__runtime_bounds(__arg);
  ::cuda::args::__validate_bounds_intersection<_ET, _Bounds>(__runtime_bounds);
  return ::cuda::args::__effective_lowest<_ET, _Bounds>(__runtime_bounds);
}

//! @brief Returns the effective highest bound, combining static and runtime bounds.
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES((!__is_wrapper_v<::cuda::std::remove_cv_t<_Tp>>) )
[[nodiscard]] _CCCL_API constexpr auto __highest_(_Tp __arg) noexcept
{
  if constexpr (__is_sequence_v<_Tp>)
  {
    return ::cuda::args::__type_highest<__element_type_of_t<_Tp>>();
  }
  else
  {
    return __arg;
  }
}

template <auto _Value, class _Tp>
[[nodiscard]] _CCCL_API constexpr auto __highest_(constant<_Value, _Tp>) noexcept
{
  return ::cuda::args::__constant_compute_highest<_Value, _Tp>();
}

template <auto _Value>
[[nodiscard]] _CCCL_API constexpr auto __highest_(__constant_sequence<_Value>) noexcept
{
  return ::cuda::args::__constant_sequence_compute_highest<_Value>();
}

template <class _Arg, class _StaticBounds>
[[nodiscard]] _CCCL_API constexpr auto __highest_(immediate<_Arg, _StaticBounds> __arg) noexcept
{
  return __access::__arg(__arg);
}

template <class _Arg, class _StaticBounds>
[[nodiscard]] _CCCL_API constexpr auto __highest_(__immediate_sequence<_Arg, _StaticBounds> __arg) noexcept
{
  using _ET                    = __element_type_of_t<_Arg>;
  const auto& __runtime_bounds = __access::__runtime_bounds(__arg);
  ::cuda::args::__validate_bounds_intersection<_ET, _StaticBounds>(__runtime_bounds);
  return ::cuda::args::__effective_highest<_ET, _StaticBounds>(__runtime_bounds);
}

template <class _Arg, class _Bounds>
[[nodiscard]] _CCCL_API constexpr auto __highest_(deferred<_Arg, _Bounds> __arg) noexcept
{
  using _ET                    = __element_type_of_t<_Arg>;
  const auto& __runtime_bounds = __access::__runtime_bounds(__arg);
  ::cuda::args::__validate_bounds_intersection<_ET, _Bounds>(__runtime_bounds);
  return ::cuda::args::__effective_highest<_ET, _Bounds>(__runtime_bounds);
}

template <class _Arg, class _Bounds>
[[nodiscard]] _CCCL_API constexpr auto __highest_(deferred_sequence<_Arg, _Bounds> __arg) noexcept
{
  using _ET                    = __element_type_of_t<_Arg>;
  const auto& __runtime_bounds = __access::__runtime_bounds(__arg);
  ::cuda::args::__validate_bounds_intersection<_ET, _Bounds>(__runtime_bounds);
  return ::cuda::args::__effective_highest<_ET, _Bounds>(__runtime_bounds);
}

_CCCL_END_NAMESPACE_CUDA_ARGUMENT

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___ARGUMENT_ARGUMENT_H
