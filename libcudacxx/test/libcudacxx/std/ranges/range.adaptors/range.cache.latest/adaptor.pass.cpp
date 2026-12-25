//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// cuda::std::ranges::cache_latest_view and cuda::std::views::cache_latest

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_convertible.h"
#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

static_assert(__cccl_lib_ranges_cache_latest == 202411L);

template <class View>
_CCCL_CONCEPT CanFormView = _CCCL_REQUIRES_EXPR((View), )(typename(ranges::cache_latest_view<View>));

template <class View>
_CCCL_CONCEPT HasLvalueBase = _CCCL_REQUIRES_EXPR((View), View& view)((view.base()));

struct Square
{
  int* calls;

  TEST_FUNC constexpr int operator()(int value) const
  {
    ++*calls;
    return value * value;
  }
};

struct GreaterThanOne
{
  TEST_FUNC constexpr bool operator()(int value) const
  {
    return value > 1;
  }
};

using Ref        = ranges::ref_view<int[3]>;
using View       = ranges::cache_latest_view<Ref>;
using Output     = cpp20_output_iterator<int*>;
using OutputView = ranges::subrange<Output, sentinel_wrapper<Output>>;
static_assert(ranges::view<OutputView> && !ranges::input_range<OutputView>);
static_assert(!CanFormView<OutputView>);
static_assert(!cuda::std::is_invocable_v<decltype(views::cache_latest), OutputView>);
static_assert(CanFormView<Ref>);
static_assert(!CanFormView<int[3]>);
static_assert(!CanFormView<int>);
static_assert(!cuda::std::is_invocable_v<decltype(views::cache_latest), int>);
static_assert(!cuda::std::default_initializable<View>);
static_assert(!test_convertible<View, Ref>());

TEST_FUNC constexpr bool test()
{
  ranges::cache_latest_view<ranges::empty_view<int>> empty;
  assert(empty.begin() == empty.end());
  assert(empty.size() == 0);

  int values[] = {1, 2, 3};
  ranges::cache_latest_view direct(values);
  auto adapted = views::cache_latest(values);
  auto piped   = values | views::cache_latest;
  static_assert(cuda::std::same_as<decltype(direct), View>);
  static_assert(cuda::std::same_as<decltype(adapted), View>);
  static_assert(cuda::std::same_as<decltype(piped), View>);
  static_assert(cuda::std::same_as<decltype(direct.base()), Ref>);
  static_assert(cuda::std::same_as<decltype(piped | views::cache_latest), decltype(ranges::cache_latest_view(piped))>);
  assert(direct.base().begin() == values);
  assert(adapted.size() == 3);
  assert(cuda::std::as_const(piped).size() == 3);

  auto owned = views::cache_latest(cuda::std::array<int, 2>{4, 5});
  static_assert(!HasLvalueBase<decltype(owned)>);
  auto base = cuda::std::move(owned).base();
  static_assert(cuda::std::same_as<decltype(base), ranges::owning_view<cuda::std::array<int, 2>>>);
  assert(*base.begin() == 4);

  // The predicate and the consumer share the same transformed value.
  int calls     = 0;
  auto pipeline = views::transform(Square{&calls}) | views::cache_latest | views::filter(GreaterThanOne{});
  auto squares  = values | pipeline;
  assert(calls == 0);
  auto it = squares.begin();
  assert(*it == 4);
  assert(calls == 2);
  ++it;
  assert(*it == 9);
  assert(calls == 3);
  ++it;
  assert(it == squares.end());
  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif // TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  return 0;
}
