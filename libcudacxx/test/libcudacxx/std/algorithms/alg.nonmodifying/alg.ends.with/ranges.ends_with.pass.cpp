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
// The ranges algorithm objects are not available in tile code.

#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/functional>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "almost_satisfies_types.h"
#include "test_iterators.h"
#include "test_macros.h"

static_assert(__cccl_lib_ranges_starts_ends_with >= 202106L);

using EndsWith   = decltype(cuda::std::ranges::ends_with);
using Input      = cpp20_input_iterator<int*>;
using Sent       = sentinel_wrapper<Input>;
using SizedSent  = sized_sentinel<Input>;
using Range      = cuda::std::ranges::subrange<Input, Sent>;
using SizedRange = cuda::std::ranges::subrange<Input, Sent, cuda::std::ranges::subrange_kind::sized>;

static_assert(cuda::std::is_invocable_v<EndsWith, Input, SizedSent, Input, SizedSent>);
static_assert(!cuda::std::is_invocable_v<EndsWith, Input, Sent, int*, int*>);
static_assert(!cuda::std::is_invocable_v<EndsWith, int*, int*, Input, Sent>);
static_assert(!cuda::std::is_invocable_v<EndsWith, int*, int*, int*, SentinelForNotSemiregular>);
static_assert(cuda::std::is_invocable_v<EndsWith, SizedRange, SizedRange>);
static_assert(!cuda::std::is_invocable_v<EndsWith, Range, SizedRange>);
static_assert(!cuda::std::is_invocable_v<EndsWith, SizedRange, Range>);
static_assert(!cuda::std::is_invocable_v<EndsWith, SizedRange, SizedRange, int>);
static_assert(!cuda::std::is_invocable_v<EndsWith, int*, int*, int*, int*, cuda::std::ranges::equal_to, int>);

struct CountEqual
{
  int& calls;

  TEST_HOST_DEVICE_FUNC constexpr bool operator()(int a, int b) const
  {
    ++calls;
    return a == b;
  }
};

TEST_HOST_DEVICE_FUNC constexpr bool test_projections()
{
  struct Record
  {
    int key;
    int value;
  };
  Record a[] = {{1, 8}, {2, 9}, {3, 10}};
  Record b[] = {{1, 3}, {2, 4}};
  assert(cuda::std::ranges::ends_with(a, b, cuda::std::ranges::less{}, &Record::key, &Record::value));
  assert(!cuda::std::ranges::ends_with(a, b, cuda::std::ranges::less{}, &Record::value, &Record::key));
  assert(cuda::std::ranges::ends_with(a, a + 3, b, b + 2, cuda::std::ranges::less{}, &Record::key, &Record::value));
  return true;
}

TEST_HOST_DEVICE_FUNC constexpr bool test()
{
  int a[]   = {1, 2, 3, 4};
  short b[] = {3, 4};
  static_assert(cuda::std::is_same_v<decltype(cuda::std::ranges::ends_with(a, b)), bool>);
  assert(cuda::std::ranges::ends_with(a, a));
  assert(cuda::std::ranges::ends_with(a, b));
  assert(cuda::std::ranges::ends_with(a, a, b, b));
  assert(cuda::std::ranges::ends_with(a, a + 4, b, b));
  assert(!cuda::std::ranges::ends_with(a, a, b, b + 1));
  assert(!cuda::std::ranges::ends_with(a, a + 4, a, a + 2));
  assert(!cuda::std::ranges::ends_with(cuda::std::array{3, 4}, cuda::std::array{2, 3, 4}));

  using Forward = forward_iterator<int*>;
  assert(cuda::std::ranges::ends_with(Forward(a), sentinel_wrapper<Forward>(Forward(a + 4)), b, b + 2));
  assert(cuda::std::ranges::ends_with(Input(a), SizedSent(Input(a + 4)), Input(a + 2), SizedSent(Input(a + 4))));

  // Only the ranges know their sizes. Obtaining begin() consumes each move-only iterator.
  SizedRange whole{Input(a), Sent(Input(a + 4)), 4};
  SizedRange suffix{Input(a + 2), Sent(Input(a + 4)), 2};
  assert(cuda::std::ranges::ends_with(whole, suffix));

  int calls = 0;
  assert(!cuda::std::ranges::ends_with(b, a, CountEqual{calls}));
  assert(calls == 0);
  assert(!cuda::std::ranges::ends_with(a, a + 4, a, a + 2, CountEqual{calls}));
  assert(calls == 1);

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  test_projections();
#if !TEST_COMPILER(GCC, <, 10)
  // Older GCC cannot apply a member pointer in a constant expression.
  static_assert(test_projections());
#endif // !TEST_COMPILER(GCC, <, 10)
  return 0;
}
