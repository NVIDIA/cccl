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

TEST_FUNC constexpr bool test()
{
  int values[] = {1, 2, 3, 4, 5};
  using Fwd    = forward_iterator<int*>;
  auto fwd     = ranges::subrange{Fwd{values}, Fwd{values + 5}};
  auto cached  = fwd | views::slide(3);
  static_assert(ranges::forward_range<decltype(cached)>);
  static_assert(!ranges::range<const decltype(cached)>);
  static_assert(ranges::common_range<decltype(cached)>);
  assert(cached.begin() == cached.begin());
  assert(ranges::distance(cached) == 3);
  auto copy = cached;
  assert(*(*copy.begin()).begin() == 1);
  assert((fwd | views::slide(6)).empty());

  using Bidi = bidirectional_iterator<int*>;
  auto bidi  = ranges::subrange{Bidi{values}, Bidi{values + 5}};
  auto last  = bidi | views::slide(3);
  static_assert(ranges::bidirectional_range<decltype(last)>);
  static_assert(ranges::common_range<decltype(last)>);
  assert(last.end() == last.end());
  auto i = last.end();
  assert(*(*--i).begin() == 3);
  assert(*(*--i).begin() == 2);
  assert((bidi | views::slide(8)).empty());

  auto source = ranges::subrange{Fwd{values}, sized_sentinel<Fwd>{Fwd{values + 5}}};
  auto sized  = source | views::slide(2);
  static_assert(!ranges::common_range<decltype(sized)>);
  assert(sized.end() - sized.begin() == 4);
  auto first = sized.begin();
  ++first;
  assert(first - sized.end() == -3);
  auto tail = views::slide(ranges::subrange{values, sentinel_wrapper<int*>{values + 5}}, 2);
  static_assert(ranges::random_access_range<decltype(tail)>);
  static_assert(!ranges::common_range<decltype(tail)>);
  assert(tail.begin() + 4 == tail.end());
  assert((tail.begin() + 3) - tail.begin() == 3);
  assert(tail[3][1] == 5);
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
