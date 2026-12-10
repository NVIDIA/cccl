//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

// <cuda/std/iterator>

// move_sentinel

// template<class S2>
//   requires assignable_from<S&, const S2&>
//     constexpr move_sentinel& operator=(const move_sentinel<S2>& s);

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>

#include "test_macros.h"

struct NonAssignable
{
  TEST_FUNC NonAssignable& operator=(int i);
};
static_assert(cuda::std::semiregular<NonAssignable>);
static_assert(cuda::std::is_assignable_v<NonAssignable, int>);
static_assert(!cuda::std::assignable_from<NonAssignable, int>);

struct AssignableOnly
{
  int value = 0;

  TEST_FUNC constexpr AssignableOnly& operator=(int i)
  {
    value = i;
    return *this;
  }

  // assignable_from also requires a common reference with const int&.
  TEST_FUNC constexpr operator int() const
  {
    return value;
  }
};
static_assert(cuda::std::semiregular<AssignableOnly>);
static_assert(cuda::std::assignable_from<AssignableOnly&, const int&>);
static_assert(!cuda::std::convertible_to<const int&, AssignableOnly>);

TEST_FUNC constexpr bool test()
{
  // Assigning from an lvalue.
  {
    cuda::std::move_sentinel<int> m(42);
    cuda::std::move_sentinel<long> m2;
    m2 = m;
    assert(m2.base() == 42L);
  }

  // Assigning from an rvalue.
  {
    cuda::std::move_sentinel<long> m2;
    m2 = cuda::std::move_sentinel<int>(43);
    assert(m2.base() == 43L);
  }

  // Assigning without a converting constructor.
  {
    cuda::std::move_sentinel<int> m(44);
    cuda::std::move_sentinel<AssignableOnly> m2;
    m2 = m;
    assert(m2.base().value == 44);
  }

  // SFINAE checks.
  {
    static_assert(cuda::std::is_assignable_v<cuda::std::move_sentinel<int>, cuda::std::move_sentinel<long>>);
    static_assert(!cuda::std::is_assignable_v<cuda::std::move_sentinel<int*>, cuda::std::move_sentinel<const int*>>);
    static_assert(cuda::std::is_assignable_v<cuda::std::move_sentinel<const int*>, cuda::std::move_sentinel<int*>>);
    static_assert(!cuda::std::is_assignable_v<cuda::std::move_sentinel<NonAssignable>, cuda::std::move_sentinel<int>>);
    static_assert(cuda::std::is_assignable_v<cuda::std::move_sentinel<AssignableOnly>, cuda::std::move_sentinel<int>>);
  }
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
