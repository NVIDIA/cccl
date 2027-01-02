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
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

using Product = decltype(views::cartesian_product);
using Iter    = cpp20_input_iterator<int*>;
using Input   = ranges::subrange<Iter, sentinel_wrapper<Iter>>;
using Array   = int (&)[2];
static_assert(__cccl_lib_ranges_cartesian_product == 202207L);
static_assert(!cuda::std::is_invocable_v<Product, int>);
static_assert(!cuda::std::is_invocable_v<Product, Array, int>);
static_assert(!cuda::std::is_invocable_v<Product, Array, Input>);
static_assert(cuda::std::is_invocable_v<Product, Input, Array>);

TEST_FUNC constexpr bool test()
{
  auto unit = views::cartesian_product();
  static_assert(cuda::std::same_as<decltype(unit), ranges::single_view<cuda::std::tuple<>>>);
  assert(unit.size() == 1);
  assert(*unit.begin() == cuda::std::tuple<>{});

  int a[]        = {1, 2};
  const long b[] = {3, 4, 5};
  auto one       = views::cartesian_product(a);
  static_assert(cuda::std::same_as<ranges::range_reference_t<decltype(one)>, cuda::std::tuple<int&>>);
  assert(one.size() == 2);
  assert(cuda::std::get<0>(one[1]) == 2);
  ranges::cartesian_product_view p{a, b};
  using View = decltype(p);
  static_assert(cuda::std::same_as<View, decltype(views::cartesian_product(a, b))>);
  static_assert(ranges::view<View>);
  static_assert(!ranges::borrowed_range<View>);
  static_assert(ranges::random_access_range<const View>);
  static_assert(!ranges::contiguous_range<View>);
  static_assert(ranges::common_range<View>);
  static_assert(ranges::__static_size_v<View> == 6);
  static_assert(ranges::__static_size_v<const View> == 6);
  static_assert(cuda::std::same_as<ranges::range_reference_t<View>, cuda::std::tuple<int&, const long&>>);
  static_assert(cuda::std::same_as<ranges::range_value_t<View>, cuda::std::tuple<int, long>>);
  static_assert(cuda::std::same_as<ranges::range_rvalue_reference_t<View>, cuda::std::tuple<int&&, const long&&>>);
  assert(p.size() == 6);
  auto ref = *p.begin();
  assert(&cuda::std::get<0>(ref) == a);
  assert(&cuda::std::get<1>(ref) == b);
  cuda::std::get<0>(ref) = 9;
  assert(a[0] == 9);
  auto owned  = views::cartesian_product(views::single(4), views::single(5));
  using Owned = decltype(owned);
  static_assert(cuda::std::convertible_to<ranges::iterator_t<Owned>, ranges::iterator_t<const Owned>>);
  static_assert(!cuda::std::convertible_to<ranges::iterator_t<const Owned>, ranges::iterator_t<Owned>>);
  ranges::iterator_t<const Owned> it = owned.begin();
  assert(cuda::std::get<0>(*it) == 4);
  assert(++it == cuda::std::as_const(owned).end());

  // The static size of a nonempty product may exceed size_t.
  int block[256]{};
  auto p2 = views::cartesian_product(block, block);
  auto p4 = views::cartesian_product(p2, p2);
  auto p8 = views::cartesian_product(p4, p4);
  static_assert(ranges::__static_size_v<decltype(p8)> == cuda::std::dynamic_extent);
  static_assert(ranges::__static_size_v<const decltype(p8)> == cuda::std::dynamic_extent);
  static_assert(ranges::__static_size_v<decltype(views::cartesian_product(p4, p4, views::empty<int>))> == 0);
  assert(p8.begin() != p8.end());
  return true;
}

int main(int, char**)
{
  test();
#if defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif
  return 0;
}
