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

// constexpr sentinel_t<Base> base() const;

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/memory>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"

template <class Iterator, class Sentinel = sentinel_wrapper<Iterator>>
TEST_FUNC constexpr void test()
{
  using View              = MinimalView<Iterator, Sentinel>;
  using EnumerateView     = cuda::std::ranges::enumerate_view<View>;
  using EnumerateSentinel = cuda::std::ranges::sentinel_t<EnumerateView>;

  cuda::std::array<int, 5> array{0, 1, 2, 3, 84};

  View mv{Iterator(cuda::std::to_address(base(array.begin()))),
          Sentinel(Iterator(cuda::std::to_address(base(array.end()))))};
  EnumerateView ev{cuda::std::move(mv)};

  EnumerateSentinel const s = ev.end();
  decltype(auto) result     = s.base();
  static_assert(cuda::std::same_as<decltype(result), Sentinel>);
  assert(base(base(result)) == cuda::std::to_address(base(array.end())));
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
