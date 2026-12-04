//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

// <ranges>

// class enumerate_view

// class enumerate_view::sentinel

// sentinel() = default;

#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/tuple>

#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"

struct PODSentinel
{
  int i; // deliberately uninitialised

  TEST_FUNC friend constexpr bool operator==(cuda::std::tuple<int>*, const PODSentinel&)
  {
    return true;
  }
#if TEST_STD_VER <= 2017
  TEST_FUNC friend constexpr bool operator==(const PODSentinel&, cuda::std::tuple<int>*)
  {
    return true;
  }
  TEST_FUNC friend constexpr bool operator!=(cuda::std::tuple<int>*, const PODSentinel&)
  {
    return false;
  }
  TEST_FUNC friend constexpr bool operator!=(const PODSentinel&, cuda::std::tuple<int>*)
  {
    return false;
  }
#endif // TEST_STD_VER <= 2017
};

template <typename Iterator, typename Sentinel>
struct PODSentinelView : MinimalView<Iterator, Sentinel>
{
  TEST_FUNC cuda::std::tuple<int>* begin() const;
  TEST_FUNC PODSentinel end();
};

template <class Iterator>
TEST_FUNC constexpr void test()
{
  using Sentinel          = sentinel_wrapper<Iterator>;
  using View              = PODSentinelView<Iterator, Sentinel>;
  using EnumerateView     = cuda::std::ranges::enumerate_view<View>;
  using EnumerateSentinel = cuda::std::ranges::sentinel_t<EnumerateView>;

  {
    EnumerateSentinel s;

    assert(s.base().i == 0);
  }

  {
    EnumerateSentinel s = {};

    assert(s.base().i == 0);
  }

  static_assert(noexcept(EnumerateSentinel()));
}

TEST_FUNC constexpr bool tests()
{
  test<cpp17_input_iterator<int*>>();
  test<cpp20_input_iterator<int*>>();
  test<forward_iterator<int*>>();
  test<bidirectional_iterator<int*>>();
  test<random_access_iterator<int*>>();
  test<contiguous_iterator<int*>>();
  test<int*>();

  return true;
}

int main(int, char**)
{
  tests();
  static_assert(tests());

  return 0;
}
