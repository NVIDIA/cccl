// SPDX-FileCopyrightText: Copyright (c) 2008-2018, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <thrust/detail/raw_reference_cast.h>
#include <thrust/detail/reference_forward_declaration.h>
#include <thrust/detail/type_traits.h>

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/tuple.h>
#include <cuda/std/__tuple_dir/get.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__tuple_dir/tuple_element.h>
#include <cuda/std/__tuple_dir/tuple_indices.h>
#include <cuda/std/__tuple_dir/tuple_like.h>
#include <cuda/std/__tuple_dir/tuple_size.h>
#include <cuda/std/__type_traits/common_reference.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__utility/delegate_constructors.h>
#include <cuda/std/__utility/integer_sequence.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/__utility/pair.h>

THRUST_NAMESPACE_BEGIN

namespace detail
{
template <typename... Ts>
class tuple_of_iterator_references;

// is_compatible_tuple_normalize:
//   device_reference<T> --> T
//   tuple_of_iterator_references<Ts...> --> tuple<Ts...>
//   T& --> T

template <typename T>
struct is_compatible_tuple_normalize
{
  using type _CCCL_NODEBUG = T;
};

template <typename... Ts>
struct is_compatible_tuple_normalize<tuple_of_iterator_references<Ts...>>
{
  using type _CCCL_NODEBUG = ::cuda::std::tuple<Ts...>;
};

template <typename T>
struct is_compatible_tuple_normalize<thrust::device_reference<T>>
{
  using type _CCCL_NODEBUG = T;
};

template <typename T>
struct is_compatible_tuple_normalize<T&>
{
  using type _CCCL_NODEBUG = T;
};

template <typename T>
using is_compatible_tuple_normalize_t = typename is_compatible_tuple_normalize<T>::type;

// is_compatible_tuple_v:
//  - checks if the tuple structure matches
//  - rather than just testing the top-level size, this handles nesting with length-1 tuples,

// is_compatible_tuple_v:
//  - case of two non-tuple types are compatible
//  - case of mixing tuples is not compatible
template <typename U, typename T>
inline constexpr bool is_compatible_tuple_v = ::cuda::std::__tuple_like<U> == ::cuda::std::__tuple_like<T>;

// is_compatible_tuple_helper_v: verifies that the outer-most tuple_size matches prior to recursing further
//  - case1: non-viable, sizes don't even match, do not recurse
template <typename U, typename T, bool TupleSizeMatches>
inline constexpr bool is_compatible_tuple_helper_v = false;

// is_compatible_tuple_helper_v: viable, sizes match, recurse further but unwrap references
template <template <class...> class Tuple1, template <class...> class Tuple2, typename... Ts, typename... Us>
inline constexpr bool is_compatible_tuple_helper_v<Tuple1<Us...>, Tuple2<Ts...>, true> =
  (is_compatible_tuple_v<is_compatible_tuple_normalize_t<Us>, is_compatible_tuple_normalize_t<Ts>> && ...);

// is_compatible_tuple_v: recurse via is_compatible_tuple_helper_v to see if the two tuples are compatible
template <template <class...> class Tuple1, template <class...> class Tuple2, typename... Ts, typename... Us>
inline constexpr bool is_compatible_tuple_v<Tuple1<Us...>, Tuple2<Ts...>> =
  is_compatible_tuple_helper_v<Tuple1<Us...>, Tuple2<Ts...>, sizeof...(Us) == sizeof...(Ts)>;

// is_compatible_tuple_v: recurse via is_compatible_tuple_helper_v to see if the two tuples are compatible
template <typename... Us, typename... Ts>
inline constexpr bool is_compatible_tuple_v<::cuda::std::tuple<Us...>, ::cuda::std::tuple<Ts...>> =
  is_compatible_tuple_helper_v<::cuda::std::tuple<Us...>, ::cuda::std::tuple<Ts...>, sizeof...(Us) == sizeof...(Ts)>;

template <class U, class T, class Enable = void>
struct maybe_unwrap_nested
{
  _CCCL_HOST_DEVICE_API U operator()(const T& t) const
  {
    return t;
  }
};

template <class... Us, class... Ts>
struct maybe_unwrap_nested<
  ::cuda::std::tuple<Us...>,
  tuple_of_iterator_references<Ts...>,
  ::cuda::std::enable_if_t<is_compatible_tuple_v<::cuda::std::tuple<Us...>, ::cuda::std::tuple<Ts...>>, int>>
{
  _CCCL_HOST_DEVICE_API ::cuda::std::tuple<Us...> operator()(const tuple_of_iterator_references<Ts...>& t) const
  {
    return t.template to_tuple<Us...>(::cuda::std::__make_tuple_indices_t<sizeof...(Ts)>{});
  }
};

template <typename... Ts>
class tuple_of_iterator_references : public ::cuda::std::tuple<Ts...>
{
public:
  using super_t = ::cuda::std::tuple<Ts...>;
  _CCCL_DELEGATE_CONSTRUCTORS(tuple_of_iterator_references, ::cuda::std::tuple, Ts...);

  // allow implicit construction from cuda::std::tuple<refs>
  _CCCL_HOST_DEVICE_API tuple_of_iterator_references(const super_t& other)
      : super_t(other)
  {}

  _CCCL_HOST_DEVICE_API tuple_of_iterator_references(super_t&& other)
      : super_t(::cuda::std::move(other))
  {}

  // allow assignment from tuples
  // XXX might be worthwhile to guard this with an enable_if is_assignable
  _CCCL_EXEC_CHECK_DISABLE
  template <typename... Us>
  _CCCL_HOST_DEVICE_API tuple_of_iterator_references& operator=(const ::cuda::std::tuple<Us...>& other)
  {
    super_t::operator=(other);
    return *this;
  }

  // allow assignment from pairs
  // XXX might be worthwhile to guard this with an enable_if is_assignable
  _CCCL_EXEC_CHECK_DISABLE
  template <typename U1, typename U2>
  _CCCL_HOST_DEVICE_API tuple_of_iterator_references& operator=(const ::cuda::std::pair<U1, U2>& other)
  {
    super_t::operator=(other);
    return *this;
  }

  // allow assignment from reference<tuple>
  // XXX perhaps we should generalize to reference<T> we could captures reference<pair> this way
  _CCCL_EXEC_CHECK_DISABLE
  template <typename Pointer, typename Derived, typename... Us>
  _CCCL_HOST_DEVICE_API tuple_of_iterator_references&
  operator=(const reference<::cuda::std::tuple<Us...>, Pointer, Derived>& other)
  {
    using tuple_type = ::cuda::std::tuple<Us...>;

    // XXX perhaps this could be accelerated
    super_t::operator=(tuple_type{other});
    return *this;
  }

  template <
    class... Us,
    ::cuda::std::enable_if_t<is_compatible_tuple_v<::cuda::std::tuple<Us...>, ::cuda::std::tuple<Ts...>>, int> = 0>
  _CCCL_HOST_DEVICE_API constexpr operator ::cuda::std::tuple<Us...>() const
  {
    return to_tuple<Us...>(::cuda::std::__make_tuple_indices_t<sizeof...(Ts)>{});
  }

  template <class... Us>
  _CCCL_HOST_DEVICE_API friend void swap(tuple_of_iterator_references& x, tuple_of_iterator_references<Us...>& y)
  {
    x.swap(y);
  }

  // this overload of swap() permits swapping tuple_of_iterator_references returned as temporaries from
  // iterator dereferences
  template <class... Us>
  _CCCL_HOST_DEVICE_API friend void
  swap(tuple_of_iterator_references&& x, // NOLINT(cppcoreguidelines-rvalue-reference-param-not-moved)
       tuple_of_iterator_references<Us...>&& y) // NOLINT(cppcoreguidelines-rvalue-reference-param-not-moved)
  {
    x.swap(y);
  }

  template <
    class... Us,
    size_t... Id,
    ::cuda::std::enable_if_t<is_compatible_tuple_v<::cuda::std::tuple<Us...>, ::cuda::std::tuple<Ts...>>, int> = 0>
  _CCCL_HOST_DEVICE_API constexpr ::cuda::std::tuple<Us...> to_tuple(::cuda::std::__tuple_indices<Id...>) const
  {
    return {maybe_unwrap_nested<Us, Ts>{}(::cuda::std::get<Id>(*this))...};
  }
};
} // namespace detail

THRUST_NAMESPACE_END

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class... Ts>
inline constexpr bool
  __is_tuple_of_iterator_references_v<THRUST_NS_QUALIFIER::detail::tuple_of_iterator_references<Ts...>> = true;

// define tuple_size, tuple_element, etc.
template <class... Ts>
struct tuple_size<THRUST_NS_QUALIFIER::detail::tuple_of_iterator_references<Ts...>>
    : integral_constant<size_t, sizeof...(Ts)>
{};

template <size_t Id, class... Ts>
struct tuple_element<Id, THRUST_NS_QUALIFIER::detail::tuple_of_iterator_references<Ts...>>
    : tuple_element<Id, tuple<Ts...>>
{};

// tuple_of_iterator_references<TTypes...> implicitly converts to tuple<UTypes...> if is_compatible_tuple_v holds.
// Compute the common reference from the actual element types (not by substituting UTypes/TTypes on both sides),
// so proxy reference elements (e.g. __transform_input_output_proxy) participate correctly.
template <class... TTypes, class... UTypes, template <class> class TQual, template <class> class UQual>
struct basic_common_reference<
  THRUST_NS_QUALIFIER::detail::tuple_of_iterator_references<TTypes...>,
  tuple<UTypes...>,
  TQual,
  UQual,
  enable_if_t<THRUST_NS_QUALIFIER::detail::is_compatible_tuple_v<tuple<TTypes...>, tuple<UTypes...>>>>
    : basic_common_reference<tuple<TTypes...>, tuple<UTypes...>, TQual, UQual>
{};

template <class... TTypes, class... UTypes, template <class> class TQual, template <class> class UQual>
struct basic_common_reference<
  tuple<TTypes...>,
  THRUST_NS_QUALIFIER::detail::tuple_of_iterator_references<UTypes...>,
  TQual,
  UQual,
  enable_if_t<THRUST_NS_QUALIFIER::detail::is_compatible_tuple_v<tuple<TTypes...>, tuple<UTypes...>>>>
    : basic_common_reference<tuple<TTypes...>, tuple<UTypes...>, TQual, UQual>
{};

_CCCL_END_NAMESPACE_CUDA_STD

// structured bindings support
namespace std
{
template <class... Ts>
struct tuple_size<THRUST_NS_QUALIFIER::detail::tuple_of_iterator_references<Ts...>>
    : ::cuda::std::integral_constant<::cuda::std::size_t, sizeof...(Ts)>
{};

template <::cuda::std::size_t Id, class... Ts>
struct tuple_element<Id, THRUST_NS_QUALIFIER::detail::tuple_of_iterator_references<Ts...>>
    : ::cuda::std::tuple_element<Id, ::cuda::std::tuple<Ts...>>
{};
} // namespace std
