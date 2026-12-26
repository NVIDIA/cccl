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
  auto common  = views::chunk(ranges::subrange{Fwd{values}, Fwd{values + 5}}, 2);
  static_assert(ranges::common_range<decltype(common)>);
  static_assert(ranges::forward_range<decltype(common)>);
  static_assert(!ranges::bidirectional_range<decltype(common)>);
  auto a = common.begin();
  auto b = a++;
  assert(*(*a).begin() == 3);
  assert(*(*b).begin() == 1);
  using Bidi = bidirectional_iterator<int*>;
  auto bidi  = views::chunk(ranges::subrange{Bidi{values}, Bidi{values + 5}}, 3);
  static_assert(!ranges::common_range<decltype(bidi)>);
  static_assert(ranges::bidirectional_range<decltype(bidi)>);
  auto i = bidi.begin();
  ++i;
  assert(*(*i).begin() == 4);
  assert(++i == bidi.end());
  --i;
  assert(*(*i).begin() == 4);

  auto sub   = ranges::subrange{values, sized_sentinel<int*>{values + 5}};
  auto sized = sub | views::chunk(2);
  static_assert(!ranges::common_range<decltype(sized)>);
  assert(sized.end() - sized.begin() == 3);
  assert((sized.begin() + 1) - sized.end() == -2);
  assert(sized.begin() + 3 == sized.end());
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
