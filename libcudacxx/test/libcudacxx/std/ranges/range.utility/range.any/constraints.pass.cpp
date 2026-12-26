//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// Tile code does not support virtual calls or function pointers.

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
using opts       = ranges::any_view_options;

using input         = ranges::any_view<int>;
using forward       = ranges::any_view<int, opts::forward>;
using bidirectional = ranges::any_view<int, opts::bidirectional>;
using random_access = ranges::any_view<int, opts::random_access>;
using contiguous    = ranges::any_view<int, opts::contiguous>;
using sized         = ranges::any_view<int, opts::input | opts::sized>;
using copyable      = ranges::any_view<int, opts::input | opts::copyable>;
using borrowed      = ranges::any_view<int, opts::input | opts::borrowed>;
using prvalues      = ranges::any_view<int, opts::random_access, int>;

static_assert(ranges::view<input>);
static_assert(ranges::input_range<input>);
static_assert(!ranges::forward_range<input>);
static_assert(!ranges::range<const input>);
static_assert(!ranges::common_range<input>);
static_assert(!ranges::sized_range<input>);
static_assert(!ranges::borrowed_range<input>);
static_assert(!cuda::std::copyable<input>);
static_assert(!cuda::std::is_default_constructible_v<ranges::iterator_t<input>>);
static_assert(!cuda::std::is_copy_constructible_v<ranges::iterator_t<input>>);
static_assert(ranges::forward_range<forward> && !ranges::bidirectional_range<forward>);
static_assert(ranges::bidirectional_range<bidirectional> && !ranges::random_access_range<bidirectional>);
static_assert(ranges::random_access_range<random_access> && !ranges::contiguous_range<random_access>);
static_assert(ranges::contiguous_range<contiguous>);
static_assert(!ranges::sized_range<contiguous>);
static_assert(ranges::sized_range<sized>);
static_assert(cuda::std::copyable<copyable>);
static_assert(ranges::borrowed_range<borrowed>);
static_assert(cuda::std::is_nothrow_move_constructible_v<copyable>);
static_assert(cuda::std::is_nothrow_move_assignable_v<input>);
static_assert(cuda::std::same_as<ranges::range_value_t<ranges::any_view<const int>>, int>);
static_assert(cuda::std::same_as<ranges::range_reference_t<input>, int&>);
static_assert(cuda::std::same_as<ranges::range_rvalue_reference_t<input>, int&&>);
static_assert(cuda::std::same_as<ranges::range_reference_t<prvalues>, int>);
static_assert(cuda::std::same_as<ranges::range_rvalue_reference_t<prvalues>, int>);
static_assert(cuda::std::same_as<ranges::iterator_t<prvalues>::iterator_category, cuda::std::input_iterator_tag>);
static_assert(
  cuda::std::same_as<ranges::iterator_t<contiguous>::iterator_category, cuda::std::random_access_iterator_tag>);

struct base_type
{};
struct derived : base_type
{};
struct non_borrowed : ranges::view_base
{
  TEST_HOST_DEVICE_FUNC int* begin();
  TEST_HOST_DEVICE_FUNC int* end();
};

using narrow   = ranges::any_view<int, opts::input, int&, int&&, signed char>;
using integers = decltype(cuda::std::views::iota(0, 5));
static_assert(cuda::std::is_constructible_v<input, int (&)[3]>);
static_assert(!cuda::std::is_constructible_v<input, const int (&)[3]>);
static_assert(!cuda::std::is_constructible_v<contiguous, integers>);
static_assert(!cuda::std::is_constructible_v<narrow, int (&)[3]>);
static_assert(!cuda::std::is_constructible_v<borrowed, non_borrowed&>);
static_assert(!cuda::std::is_constructible_v<ranges::any_view<base_type, opts::contiguous>, derived (&)[2]>);
static_assert(!cuda::std::is_constructible_v<ranges::any_view<const int>, integers>);
static_assert(cuda::std::is_constructible_v<prvalues, integers>);

TEST_HOST_DEVICE_FUNC constexpr bool test_flags()
{
  auto flags = opts::forward;
  flags |= opts::copyable;
  assert((flags & opts::input) == opts::input);
  flags ^= opts::sized;
  assert((flags & opts::approximately_sized) == opts::approximately_sized);
  flags &= ~opts::sized;
  return flags == (opts::forward | opts::copyable);
}

int main(int, char**)
{
  assert(test_flags());
  static_assert(test_flags());
  return 0;
}
