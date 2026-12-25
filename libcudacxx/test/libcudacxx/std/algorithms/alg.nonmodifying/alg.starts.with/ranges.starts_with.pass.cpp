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

using StartsWith = decltype(cuda::std::ranges::starts_with);
using Input      = cpp20_input_iterator<int*>;
using Sent       = sentinel_wrapper<Input>;
using Range      = cuda::std::ranges::subrange<Input, Sent>;

static_assert(cuda::std::is_invocable_v<StartsWith, Input, Sent, Input, Sent>);
static_assert(cuda::std::is_invocable_v<StartsWith, Range, Range>);
static_assert(!cuda::std::is_invocable_v<StartsWith, Input, int*, int*, int*>);
static_assert(!cuda::std::is_invocable_v<StartsWith, int*, int*, Input, SentinelForNotSemiregular>);
static_assert(!cuda::std::is_invocable_v<StartsWith, InputRangeNotIndirectlyReadable, Range>);
static_assert(!cuda::std::is_invocable_v<StartsWith, Range, int>);
static_assert(!cuda::std::is_invocable_v<StartsWith, Range, Range, int>);
static_assert(!cuda::std::is_invocable_v<StartsWith, int*, int*, int*, int*, cuda::std::ranges::equal_to, int>);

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
  Record b[] = {{0, 2}, {1, 3}};
  assert(cuda::std::ranges::starts_with(a, b, cuda::std::ranges::less{}, &Record::key, &Record::value));
  assert(!cuda::std::ranges::starts_with(a, b, cuda::std::ranges::less{}, &Record::value, &Record::key));
  assert(cuda::std::ranges::starts_with(a, a + 3, b, b + 2, cuda::std::ranges::less{}, &Record::key, &Record::value));
  return true;
}

TEST_HOST_DEVICE_FUNC constexpr bool test()
{
  int a[]   = {1, 2, 3, 4};
  short b[] = {1, 2, 5};
  static_assert(cuda::std::is_same_v<decltype(cuda::std::ranges::starts_with(a, b)), bool>);
  assert(cuda::std::ranges::starts_with(a, a));
  assert(!cuda::std::ranges::starts_with(a, b));
  assert(cuda::std::ranges::starts_with(a, a, b, b));
  assert(cuda::std::ranges::starts_with(a, a + 4, b, b));
  assert(!cuda::std::ranges::starts_with(a, a, b, b + 1));
  assert(!cuda::std::ranges::starts_with(a, a + 1, b, b + 2));
  assert(cuda::std::ranges::starts_with(a, a + 4, b, b + 2));
  assert(cuda::std::ranges::starts_with(cuda::std::array{1, 2, 3}, cuda::std::array{1, 2}));

  // Neither input iterator can be copied or traversed twice.
  assert(cuda::std::ranges::starts_with(Input(a), Sent(Input(a + 4)), Input(a), Sent(Input(a + 2))));
  assert(!cuda::std::ranges::starts_with(Range{Input(a), Sent(Input(a + 4))}, Range{Input(a + 1), Sent(Input(a + 3))}));

  int calls = 0;
  assert(!cuda::std::ranges::starts_with(a, a + 4, a + 1, a + 4, CountEqual{calls}));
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
