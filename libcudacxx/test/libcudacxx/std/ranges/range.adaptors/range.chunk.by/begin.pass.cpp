//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// cuda::std::ranges::chunk_by_view::begin()

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/functional>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "test_macros.h"

namespace ranges = cuda::std::ranges;

struct CountingPred
{
  int* calls;

  TEST_FUNC constexpr explicit CountingPred(int& count)
      : calls(&count)
  {}

  TEST_FUNC constexpr bool operator()(int left, int right)
  {
    ++*calls;
    return left < right;
  }
};

TEST_FUNC constexpr bool test()
{
  ranges::chunk_by_view<ranges::empty_view<int>, ranges::less> empty;
  assert(empty.begin() == empty.end());

  int values[] = {1, 2, 3, 0, 1};
  int calls    = 0;
  ranges::chunk_by_view chunks(values, CountingPred{calls});
  static_assert(!cuda::std::default_initializable<ranges::chunk_by_view<ranges::empty_view<int>, CountingPred>>);
  assert(chunks.pred().calls == &calls);
  assert(calls == 0);

  auto first = chunks.begin();
  assert((*first).end() == values + 3);
  assert(calls == 3);
  assert(++first != chunks.end());
  assert(calls == 4);
  assert((*chunks.begin()).end() == values + 3);
  assert(calls == 4);

  // Copies and moves must rediscover their own first boundary.
  auto copy = chunks;
  assert((*copy.begin()).end() == values + 3);
  assert(calls == 7);
  assert((*chunks.begin()).end() == values + 3);
  assert(calls == 7);
  auto moved = cuda::std::move(copy);
  assert((*moved.begin()).end() == values + 3);
  assert(calls == 10);

  ranges::chunk_by_view singleton(ranges::subrange(values, values + 1), CountingPred{calls});
  assert((*singleton.begin()).end() == values + 1);
  assert(++singleton.begin() == singleton.end());
  assert(calls == 10);
  return true;
}

#if TEST_HAS_EXCEPTIONS() && !TEST_CUDA_COMPILATION()
void test_exception()
{
  int values[] = {1, 2, 3};
  bool fail    = true;
  auto chunks  = cuda::std::views::chunk_by(values, [&](int left, int right) {
    if (fail)
    {
      throw 42;
    }
    return left < right;
  });
  try
  {
    (void) chunks.begin();
    assert(false);
  }
  catch (int error)
  {
    assert(error == 42);
  }
  // A failed search must leave the cache empty.
  fail = false;
  assert((*chunks.begin()).end() == values + 3);
}
#endif // TEST_HAS_EXCEPTIONS() && !TEST_CUDA_COMPILATION()

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif // TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
#if TEST_HAS_EXCEPTIONS() && !TEST_CUDA_COMPILATION()
  test_exception();
#endif // TEST_HAS_EXCEPTIONS() && !TEST_CUDA_COMPILATION()
  return 0;
}
