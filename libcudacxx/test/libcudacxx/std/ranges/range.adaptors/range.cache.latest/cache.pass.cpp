//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// cuda::std::ranges::cache_latest_view::iterator::operator*()

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

template <class Result>
struct CountReads
{
  int* reads;

  TEST_FUNC constexpr Result operator()(int& value) const
  {
    ++*reads;
    return static_cast<Result>(value);
  }
};

template <class Reference>
TEST_FUNC constexpr void test_reference()
{
  int values[] = {3, 4};
  int reads    = 0;
  auto view    = values | views::transform(CountReads<Reference>{&reads}) | views::cache_latest;
  auto it      = view.begin();
  static_assert(cuda::std::same_as<decltype(*it), int&>);
  assert(&*it == values);
  assert(&*it == values);
  assert(reads == 1);
  *it = 5;
  assert(values[0] == 5);
  ++it;
  assert(&*it == values + 1);
  assert(reads == 2);
}

TEST_FUNC constexpr bool test_value()
{
  test_reference<int&>();
  test_reference<int&&>();

  int values[] = {1, 2, 3};
  int reads    = 0;
  auto view    = values | views::transform(CountReads<int>{&reads}) | views::cache_latest;
  auto it      = view.begin();
  static_assert(cuda::std::same_as<decltype(*it), int&>);
  static_assert(cuda::std::same_as<decltype(ranges::iter_move(it)), int>);
  assert(reads == 0);
  *it = 42;
  assert(*it == 42);
  assert(values[0] == 1);
  assert(reads == 1);
  // iter_move bypasses the cached value.
  assert(ranges::iter_move(it) == 1);
  assert(reads == 2);
  assert(*it == 42);

  auto copy = view;
  auto pos  = copy.begin();
  assert(*pos == 1);
  assert(reads == 3);
  assert(*it == 42);
  *pos       = 7;
  auto moved = cuda::std::move(copy);
  assert(*moved.begin() == 1);
  assert(reads == 4);

  ++it;
  it++;
  assert(reads == 4);
  assert(*it == 3);
  assert(reads == 5);
  return true;
}

struct Immovable
{
  int* alive;

  TEST_FUNC constexpr explicit Immovable(int& count)
      : alive(&count)
  {
    ++*alive;
  }

  Immovable(const Immovable&) = delete;
  Immovable(Immovable&&)      = delete;

  TEST_FUNC TEST_CONSTEXPR_CXX20 ~Immovable()
  {
    --*alive;
  }
};

struct MakeImmovable
{
  int* alive;

  TEST_FUNC TEST_CONSTEXPR_CXX20 Immovable operator()(int) const
  {
    return Immovable(*alive);
  }
};

TEST_FUNC TEST_CONSTEXPR_CXX20 bool test_lifetime()
{
  int alive = 0;
  {
    int values[] = {1, 2};
    auto view    = values | views::transform(MakeImmovable{&alive}) | views::cache_latest;
    auto it      = view.begin();
    assert(alive == 0);
    Immovable& current = *it;
    assert(&current == &*it);
    assert(alive == 1);
    ++it;
    assert(alive == 0);
    (void) *it;
    assert(alive == 1);
  }
  assert(alive == 0);
  return true;
}

#if TEST_HAS_EXCEPTIONS() && !TEST_CUDA_COMPILATION()
void test_exception()
{
  int values[] = {5};
  int calls    = 0;
  auto read    = [&](int n) {
    if (++calls == 1)
    {
      throw 42;
    }
    return n;
  };
  auto view = values | views::transform(read) | views::cache_latest;
  auto it   = view.begin();
  try
  {
    (void) *it;
    assert(false);
  }
  catch (int error)
  {
    assert(error == 42);
  }
  // A failed dereference leaves the cache empty. A successful retry fills it.
  assert(*it == 5);
  assert(*it == 5);
  assert(calls == 2);
}
#endif // TEST_HAS_EXCEPTIONS() && !TEST_CUDA_COMPILATION()

int main(int, char**)
{
  test_value();
  test_lifetime();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test_value());
  static_assert(test_lifetime());
#endif // TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
#if TEST_HAS_EXCEPTIONS() && !TEST_CUDA_COMPILATION()
  test_exception();
#endif // TEST_HAS_EXCEPTIONS() && !TEST_CUDA_COMPILATION()
  return 0;
}
