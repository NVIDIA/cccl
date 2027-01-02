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

using Iter  = cpp20_input_iterator<int*>;
using Input = ranges::subrange<Iter, sized_sentinel<Iter>>;
TEST_FUNC constexpr bool test()
{
  int values[] = {1, 2, 3, 4, 5};
  auto chunks  = views::chunk(Input{Iter{values}, sized_sentinel<Iter>{Iter{values + 5}}, 5}, 2);
  using View   = decltype(chunks);
  using Outer  = ranges::iterator_t<View>;
  using Inner  = ranges::iterator_t<ranges::range_value_t<View>>;
  static_assert(ranges::input_range<View>);
  static_assert(!ranges::forward_range<View>);
  static_assert(!ranges::range<const View>);
  static_assert(!ranges::borrowed_range<View>);
  static_assert(!ranges::common_range<View>);
  static_assert(!cuda::std::copy_constructible<Outer>);
  static_assert(!cuda::std::copy_constructible<Inner>);
  auto outer = chunks.begin();
  assert(chunks.end() - outer == 3);
  auto part  = *outer;
  auto inner = part.begin();
  assert(part.size() == 2);
  assert(base(inner.base()) == values);
  assert(ranges::iter_move(inner) == 1);
  ++inner;
  assert(part.end() - inner == 1);
  assert(*inner == 2);
  // Advancing the outer iterator skips the unread part of this chunk.
  outer++;
  assert(outer - chunks.end() == -2);
  auto middle = (*outer).begin();
  assert(*middle == 3);
  ++middle;
  assert(*middle == 4);
  middle++;
  assert(middle == cuda::std::default_sentinel);
  assert(chunks.end() - outer == 2);
  ++outer;
  auto tail = (*outer).begin();
  assert((*outer).size() == 1);
  assert(*tail == 5);
  assert(++tail == cuda::std::default_sentinel);
  assert(outer != chunks.end());
  assert(++outer == chunks.end());
  assert(chunks.end() - outer == 0);

  auto source  = ranges::subrange{Iter{values}, sentinel_wrapper<Iter>{Iter{values + 5}}};
  auto unsized = cuda::std::move(source) | views::chunk(3);
  static_assert(!ranges::sized_range<decltype(unsized)>);
  int count = 0;
  for (auto block : unsized)
  {
    assert(*block.begin() == values[3 * count]);
    ++count;
  }
  assert(count == 2);

  // Subtracting two narrow distances promotes them to int.
  auto repeated = views::repeat(1, short{5});
  using Narrow  = cpp20_input_iterator<ranges::iterator_t<decltype(repeated)>>;
  auto narrow   = ranges::subrange{Narrow{repeated.begin()}, sized_sentinel<Narrow>{Narrow{repeated.end()}}, 5};
  auto groups   = views::chunk(cuda::std::move(narrow), 2);
  auto current  = groups.begin();
  static_assert(cuda::std::same_as<decltype(groups.end() - current), short>);
  assert(groups.end() - current == 3);
  ++current;
  assert(current - groups.end() == -2);
  return true;
}

// A copyable, single-pass iterator whose destruction releases a resource.
struct tracked_input
{
  using value_type       = int;
  using difference_type  = int;
  using iterator_concept = cuda::std::input_iterator_tag;

  int* live;

  TEST_FUNC explicit tracked_input(int& count)
      : live(&count)
  {
    ++*live;
  }
  TEST_FUNC tracked_input(const tracked_input& other)
      : tracked_input(*other.live)
  {}
  TEST_FUNC tracked_input& operator=(const tracked_input&) = default;
  TEST_FUNC ~tracked_input()
  {
    --*live;
  }

  TEST_FUNC int operator*() const
  {
    return 1;
  }
  TEST_FUNC tracked_input& operator++()
  {
    return *this;
  }
  TEST_FUNC void operator++(int) {}
};

TEST_FUNC void test_repeated_begin()
{
  int live = 0;
  {
    auto base = ranges::subrange{tracked_input(live), cuda::std::unreachable_sentinel};
    auto view = views::chunk(base, 2);
    static_assert(!ranges::forward_range<decltype(view)>);
    (void) view.begin();
    const auto after_first = live;
    (void) view.begin();
    assert(live == after_first);
  }
  assert(live == 0);
}

int main(int, char**)
{
  test_repeated_begin();
  test();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif
  return 0;
}
