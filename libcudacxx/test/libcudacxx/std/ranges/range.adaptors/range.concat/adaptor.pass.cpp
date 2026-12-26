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
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

using Concat = decltype(views::concat);
using Array  = int (&)[2];
struct Other
{};
static_assert(__cccl_lib_ranges_concat == 202403L);
static_assert(!cuda::std::is_invocable_v<Concat>);
static_assert(!cuda::std::is_invocable_v<Concat, int>);
static_assert(!cuda::std::is_invocable_v<Concat, Array, int>);
static_assert(!cuda::std::is_invocable_v<Concat, Array, Other (&)[1]>);
static_assert(cuda::std::is_invocable_v<Concat, Array, Array>);

TEST_FUNC constexpr bool test()
{
  int a[]       = {1, 2};
  const int b[] = {3};
  auto one      = views::concat(a);
  static_assert(cuda::std::same_as<decltype(one), views::all_t<Array>>);
  assert(one.begin() == a);
  ranges::concat_view both{a, b};
  using Both = decltype(both);
  static_assert(cuda::std::same_as<Both, decltype(views::concat(a, b))>);
  static_assert(ranges::view<Both>);
  static_assert(!ranges::borrowed_range<Both>);
  static_assert(ranges::random_access_range<const Both>);
  static_assert(!ranges::contiguous_range<Both>);
  static_assert(ranges::common_range<Both>);
  static_assert(ranges::__static_size_v<Both> == 3);
  static_assert(ranges::__static_size_v<const Both> == 3);
  static_assert(cuda::std::same_as<ranges::range_reference_t<Both>, const int&>);
  static_assert(cuda::std::same_as<ranges::range_rvalue_reference_t<Both>, const int&&>);
  assert(both.size() == 3);
  assert(&*both.begin() == a);
  assert(&both[2] == b);
  auto hetero  = views::concat(a, views::single(3L));
  using Hetero = decltype(hetero);
  static_assert(cuda::std::same_as<ranges::range_reference_t<Hetero>, long>);
  static_assert(cuda::std::same_as<ranges::range_value_t<Hetero>, long>);
  static_assert(
    cuda::std::same_as<typename ranges::iterator_t<Hetero>::iterator_category, cuda::std::input_iterator_tag>);
  static_assert(ranges::random_access_range<Hetero>);
  assert(hetero[2] == 3L);
  assert(ranges::iter_move(hetero.begin()) == 1L);
  auto owned  = views::concat(views::single(4), views::single(5));
  using Owned = decltype(owned);
  static_assert(cuda::std::convertible_to<ranges::iterator_t<Owned>, ranges::iterator_t<const Owned>>);
  static_assert(!cuda::std::convertible_to<ranges::iterator_t<const Owned>, ranges::iterator_t<Owned>>);
  ranges::iterator_t<const Owned> it = ++owned.begin();
  assert(*it == 5);
  assert(++it == cuda::std::as_const(owned).end());
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
