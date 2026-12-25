//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// P2231R1 constexpr support for variant

#include <cuda/std/cassert>
#include <cuda/std/initializer_list>
#include <cuda/std/utility>
#include <cuda/std/variant>
#include <cuda/std/version>

#include "test_macros.h"

struct NonTrivial
{
  int value;
  int* destroyed;

  TEST_FUNC constexpr NonTrivial(int v, int& count)
      : value(v)
      , destroyed(&count)
  {}

  TEST_FUNC constexpr NonTrivial(cuda::std::initializer_list<int> values, int& count)
      : NonTrivial(*values.begin(), count)
  {}

  TEST_FUNC constexpr NonTrivial(const NonTrivial& other)
      : NonTrivial(other.value, *other.destroyed)
  {}

  TEST_FUNC constexpr NonTrivial(NonTrivial&& other)
      : NonTrivial(cuda::std::exchange(other.value, -1), *other.destroyed)
  {}

  TEST_FUNC constexpr NonTrivial& operator=(const NonTrivial& other)
  {
    value = other.value;
    return *this;
  }

  TEST_FUNC constexpr NonTrivial& operator=(NonTrivial&& other)
  {
    value = cuda::std::exchange(other.value, -1);
    return *this;
  }

  TEST_FUNC TEST_CONSTEXPR_CXX20 ~NonTrivial()
  {
    ++*destroyed;
  }
};

TEST_FUNC TEST_CONSTEXPR_CXX20 bool test()
{
  cuda::std::variant<int, long> trivial;
  trivial = 42L;
  assert(cuda::std::get<1>(trivial) == 42L);
  trivial.emplace<int>(1);
  assert(cuda::std::get<int>(trivial) == 1);

  int destroyed = 0;
  using V       = cuda::std::variant<int, long, NonTrivial>;
  V a;
  auto& first = a.emplace<2>({5, 6}, destroyed);
  assert(&first == &cuda::std::get<2>(a));
  assert(first.value == 5);
  auto& second = a.emplace<NonTrivial>({7, 8}, destroyed);
  assert(second.value == 7);
  assert(destroyed == 1);

  V b(a);
  V c(cuda::std::move(b));
  assert(cuda::std::get<2>(c).value == 7);
  assert(cuda::std::get<2>(b).value == -1);

  b = a;
  assert(cuda::std::get<2>(b).value == 7);
  c = cuda::std::move(b);
  assert(cuda::std::get<2>(b).value == -1);
  assert(cuda::std::get<2>(c).value == 7);
  b.emplace<0>(42);
  assert(destroyed == 2);

  // Only the int alternative has a non-throwing move. Try both operand orders.
  b.swap(a);
  assert(cuda::std::get<0>(a) == 42);
  assert(cuda::std::get<2>(b).value == 7);
  cuda::std::swap(b, a);
  assert(cuda::std::get<0>(b) == 42);
  assert(cuda::std::get<2>(a).value == 7);

  b = a;
  assert(cuda::std::get<2>(b).value == 7);
  c.emplace<NonTrivial>(9, destroyed);
  a.swap(c);
  assert(cuda::std::get<2>(a).value == 9);
  assert(cuda::std::get<2>(c).value == 7);
  a = 4;
  a = cuda::std::move(b);
  assert(cuda::std::get<2>(a).value == 7);
  assert(cuda::std::get<2>(b).value == -1);
  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(__cccl_lib_variant >= 202106L);
  static_assert(test());
#endif // TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  return 0;
}
