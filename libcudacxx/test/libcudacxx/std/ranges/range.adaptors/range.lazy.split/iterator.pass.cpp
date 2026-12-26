//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/string_view>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

TEST_FUNC constexpr bool test()
{
  int values[] = {1, 2, 0, 3, 4};
  ranges::lazy_split_view v{values, 0};
  using View  = decltype(v);
  using Inner = ranges::range_value_t<View>;
  static_assert(cuda::std::same_as<View, decltype(views::lazy_split(values, 0))>);
  static_assert(ranges::common_range<View>);
  static_assert(ranges::forward_range<const View>);
  static_assert(!ranges::bidirectional_range<View>);
  static_assert(!ranges::borrowed_range<View>);
  static_assert(ranges::forward_range<Inner>);
  static_assert(!ranges::common_range<Inner>);
  static_assert(cuda::std::same_as<ranges::range_reference_t<Inner>, int&>);
  static_assert(cuda::std::same_as<ranges::range_rvalue_reference_t<Inner>, int&&>);
  assert(v.base().begin() == values);
  auto it    = v.begin();
  auto first = (*it++).begin();
  assert(first.base() == values);
  auto second = (*it).begin();
  assert(second.base() == values + 3);
  assert(ranges::iter_move(first) == 1);
  ranges::iter_swap(first, second);
  assert(values[0] == 3 && values[3] == 1);
  assert(*first++ == 3);
  assert(*first == 2);
  assert(++first == cuda::std::default_sentinel);
  assert(cuda::std::move(second).base() == values + 3);
  assert(++it == v.end());

  auto owned  = views::lazy_split(views::single(0), 0);
  using Owned = decltype(owned);
  static_assert(cuda::std::convertible_to<ranges::iterator_t<Owned>, ranges::iterator_t<const Owned>>);
  static_assert(!cuda::std::convertible_to<ranges::iterator_t<const Owned>, ranges::iterator_t<Owned>>);
  auto trailing = owned.begin();
  ++trailing;
  ranges::iterator_t<const Owned> converted = trailing;
  assert(converted != cuda::std::as_const(owned).end());
  assert((*converted).empty());
  assert(++converted == cuda::std::as_const(owned).end());
  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif
  return 0;
}
