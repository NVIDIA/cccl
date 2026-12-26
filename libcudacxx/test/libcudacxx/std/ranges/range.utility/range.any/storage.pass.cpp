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

struct unsized
{
  int* data;
  TEST_HOST_DEVICE_FUNC constexpr forward_iterator<int*> begin() const
  {
    return forward_iterator<int*>{data};
  }
  TEST_HOST_DEVICE_FUNC constexpr sentinel_wrapper<forward_iterator<int*>> end() const
  {
    return sentinel_wrapper<forward_iterator<int*>>{forward_iterator<int*>{data + 2}};
  }
};

struct member_hint : unsized
{
  TEST_HOST_DEVICE_FUNC constexpr int reserve_hint() const
  {
    return 5;
  }
};

struct adl_hint : unsized
{
  TEST_HOST_DEVICE_FUNC friend constexpr int reserve_hint(const adl_hint&)
  {
    return 7;
  }
};

struct small_view : ranges::view_base
{
  int* live;

  TEST_HOST_DEVICE_FUNC explicit small_view(int& count) noexcept
      : live(&count)
  {
    ++*live;
  }
  TEST_HOST_DEVICE_FUNC small_view(small_view&& other) noexcept
      : small_view(*other.live)
  {}
  TEST_HOST_DEVICE_FUNC small_view& operator=(small_view&& other) noexcept
  {
    --*live;
    live = other.live;
    ++*live;
    return *this;
  }
  TEST_HOST_DEVICE_FUNC ~small_view()
  {
    --*live;
  }

  TEST_HOST_DEVICE_FUNC int* begin() const
  {
    return live;
  }
  TEST_HOST_DEVICE_FUNC int* end() const
  {
    return live + 1;
  }
};

static_assert(sizeof(small_view) == sizeof(void*));
static_assert(cuda::std::is_nothrow_move_constructible_v<small_view>);

TEST_HOST_DEVICE_FUNC void test_inline_lifetime()
{
  int first  = 0;
  int second = 0;
  {
    ranges::any_view<int> source = small_view{first};
    assert(first == 1);
    auto moved = cuda::std::move(source);
    assert(first == 1 && &*moved.begin() == &first);

    ranges::any_view<int> target = small_view{second};
    assert(second == 1);
    target = cuda::std::move(moved);
    assert(first == 1 && second == 0);
    assert(&*target.begin() == &first);

    ranges::any_view<int> other = small_view{second};
    swap(other, target);
    assert(first == 1 && second == 1);
    assert(&*target.begin() == &second && &*other.begin() == &first);
  }
  assert(first == 0 && second == 0);
}

struct large_view : ranges::view_base
{
  int values[16] = {};
  int* live;
  TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 explicit large_view(int& count)
      : live(&count)
  {
    ++*live;
  }
  TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 large_view(const large_view& other)
      : live(other.live)
  {
    ++*live;
    values[0] = other.values[0];
  }
  TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 large_view& operator=(const large_view& other)
  {
    values[0] = other.values[0];
    return *this;
  }
  TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 ~large_view()
  {
    --*live;
  }
  TEST_HOST_DEVICE_FUNC constexpr int* begin()
  {
    return values;
  }
  TEST_HOST_DEVICE_FUNC constexpr int* end()
  {
    return values + 16;
  }
};

using approximate = ranges::any_view<int, opts::forward | opts::approximately_sized>;
static_assert(!ranges::sized_range<approximate>);
static_assert(!cuda::std::is_constructible_v<approximate, unsized&>);
static_assert(cuda::std::is_constructible_v<approximate, member_hint&>);
static_assert(cuda::std::is_constructible_v<approximate, adl_hint&>);
static_assert(!cuda::std::is_constructible_v<ranges::any_view<int, opts::forward | opts::sized>, adl_hint&>);
static_assert(!cuda::std::is_constructible_v<ranges::any_view<int, opts::bidirectional>, member_hint&>);

TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 bool test()
{
  int data[] = {1, 2};
  member_hint with_member{{data}};
  approximate a = with_member;
  assert(a.reserve_hint() == 5);
  approximate b = adl_hint{{data}};
  assert(b.reserve_hint() == 7);
  assert(a.begin() == b.begin());
  auto first = a.begin();
  auto last  = a.end();
  assert(*first++ == 1 && *first++ == 2);
  assert(first == last);

  int live = 0;
  {
    using owning = ranges::any_view<int, opts::random_access | opts::sized | opts::copyable>;
    owning owner = large_view{live};
    assert(live == 1 && owner.size() == 16);
    *owner.begin() = 3;
    auto copy      = owner;
    assert(live == 2 && *copy.begin() == 3);
    *copy.begin() = 9;
    assert(*owner.begin() == 3);
    owner = cuda::std::move(copy);
    assert(live == 1 && *owner.begin() == 9 && copy.size() == 0);
    owner.swap(owner);
    assert(*owner.begin() == 9);
  }
  assert(live == 0);
  return true;
}

int main(int, char**)
{
  test_inline_lifetime();
  test();
#if TEST_STD_VER >= 2020
  static_assert(test());
#endif // TEST_STD_VER >= 2020
  return 0;
}
