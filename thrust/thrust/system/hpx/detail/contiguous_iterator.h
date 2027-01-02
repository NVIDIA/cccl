// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <thrust/detail/config.h>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header
#include <thrust/type_traits/is_contiguous_iterator.h>
#include <thrust/type_traits/unwrap_contiguous_iterator.h>

#include <iterator>
#include <type_traits>
#include <utility>

#include <hpx/iterator_support/traits/is_iterator.hpp>

THRUST_NAMESPACE_BEGIN
namespace system::hpx::detail
{
template <typename Iterator, typename = void>
struct is_hpx_compatible_iterator : std::false_type
{};

template <typename Iterator>
struct is_hpx_compatible_iterator<Iterator,
                                  std::void_t<typename std::iterator_traits<Iterator>::iterator_category,
                                              typename std::iterator_traits<Iterator>::reference>>
{
  using cat_t = typename std::iterator_traits<Iterator>::iterator_category;
  static constexpr bool value =
    ::hpx::traits::is_forward_iterator_v<Iterator>
    && (std::is_same_v<cat_t, std::forward_iterator_tag> || std::is_same_v<cat_t, std::bidirectional_iterator_tag>
        || std::is_same_v<cat_t, std::random_access_iterator_tag>
#if _CCCL_STD_VER >= 2020
        || std::is_same_v<cat_t, std::contiguous_iterator_tag>
#endif
        )
#if _CCCL_STD_VER >= 2020
    && std::forward_iterator<Iterator>
#endif
    && std::is_reference_v<typename std::iterator_traits<Iterator>::reference>;
};

template <typename Iterator>
inline constexpr bool is_hpx_compatible_iterator_v = is_hpx_compatible_iterator<
  std::decay_t<decltype(THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(std::declval<Iterator>()))>>::value;

template <typename Pointer, typename Iterator>
[[nodiscard]] constexpr Iterator rewrap_contiguous_iterator(Pointer it, Iterator base)
{
  return base + (it - THRUST_NS_QUALIFIER::unwrap_contiguous_iterator(base));
}

template <typename Iterator>
[[nodiscard]] constexpr Iterator rewrap_contiguous_iterator(Iterator it, Iterator /*base*/)
{
  return it;
}
} // namespace system::hpx::detail

THRUST_NAMESPACE_END
