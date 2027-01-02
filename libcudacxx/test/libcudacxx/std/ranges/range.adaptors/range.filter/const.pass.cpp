//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// P3725R3: const iteration for single-pass ranges.

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/version>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;

static_assert(__cccl_lib_ranges_filter >= 202603L);

struct Even
{
  TEST_FUNC constexpr bool operator()(int i) const
  {
    return i % 2 == 0;
  }
};

struct Mutable
{
  TEST_FUNC bool operator()(int);
};

template <class Iter>
using Input = ranges::subrange<Iter, sentinel_wrapper<Iter>>;

using In = Input<cpp17_input_iterator<int*>>;
static_assert(!ranges::range<const ranges::filter_view<In, Mutable>>);
static_assert(!ranges::range<const ranges::filter_view<ranges::subrange<int*>, Even>>);

struct Mixed : ranges::view_base
{
  int* first;
  int* last;

  TEST_FUNC constexpr int* begin()
  {
    return first;
  }
  TEST_FUNC constexpr int* end()
  {
    return last;
  }
  TEST_FUNC constexpr cpp20_input_iterator<const int*> begin() const
  {
    return cpp20_input_iterator<const int*>{first};
  }
  TEST_FUNC constexpr sentinel_wrapper<cpp20_input_iterator<const int*>> end() const
  {
    return sentinel_wrapper<cpp20_input_iterator<const int*>>{cpp20_input_iterator<const int*>{last}};
  }
};

TEST_FUNC constexpr bool test()
{
  int values[] = {1, 2, 3, 4};
  {
    using Iter     = cpp17_input_iterator<int*>;
    auto view      = cuda::std::views::filter(In{Iter{values}, sentinel_wrapper<Iter>{Iter{values + 4}}}, Even{});
    using View     = decltype(view);
    const auto& cv = view;
    static_assert(ranges::input_range<const View>);
    static_assert(!ranges::forward_range<const View>);
    static_assert(!ranges::common_range<const View>);
    static_assert(cuda::std::same_as<ranges::range_reference_t<const View>, int&>);
    static_assert(cuda::std::convertible_to<ranges::iterator_t<View>, ranges::iterator_t<const View>>);
    static_assert(cuda::std::convertible_to<ranges::sentinel_t<View>, ranges::sentinel_t<const View>>);
    static_assert(!cuda::std::convertible_to<ranges::iterator_t<const View>, ranges::iterator_t<View>>);
    static_assert(!cuda::std::convertible_to<ranges::sentinel_t<const View>, ranges::sentinel_t<View>>);

    ranges::iterator_t<const View> it   = view.begin();
    ranges::sentinel_t<const View> last = view.end();
    assert(it == cv.begin());
    assert(base(it.base()) == values + 1);
    assert(base(base(last.base())) == values + 4);
    assert(it != view.end());
    assert(cv.end() != view.begin());
    *it = 5;
    // A fresh const begin must search again after the first match changes.
    assert(*cv.begin() == 4);
    it++;
    assert(*it == 4);
    ++it;
    assert(it == last);
    assert(view.end() == it);
  }
  {
    auto view      = Mixed{{}, values, values + 4} | cuda::std::views::filter(Even{});
    using View     = decltype(view);
    const auto& cv = view;
    static_assert(ranges::bidirectional_range<View>);
    static_assert(ranges::input_range<const View>);
    static_assert(!ranges::forward_range<const View>);
    static_assert(cuda::std::same_as<ranges::range_reference_t<const View>, const int&>);
    static_assert(cuda::std::same_as<ranges::range_rvalue_reference_t<const View>, const int&&>);
    static_assert(!cuda::std::convertible_to<ranges::iterator_t<View>, ranges::iterator_t<const View>>);
    auto it = cv.begin();
    assert(ranges::iter_move(it) == 4);
    assert(++it == cv.end());
    const auto empty = Mixed{{}, values, values} | cuda::std::views::filter(Even{});
    assert(empty.begin() == empty.end());
  }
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
