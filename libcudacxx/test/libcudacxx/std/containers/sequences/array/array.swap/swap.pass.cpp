//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/array>

// void swap(array& a);
// namespace std { void swap(array<T, N> &x, array<T, N> &y);

#include <cuda/std/array>
#include <cuda/std/cassert>

#include "test_macros.h"

struct NonSwappable
{
  TEST_FUNC constexpr NonSwappable() {}

private:
  TEST_FUNC NonSwappable(NonSwappable const&);
  TEST_FUNC NonSwappable& operator=(NonSwappable const&);
};

struct AdlSwappable
{
  int value;
  bool swapped = false;

  TEST_FUNC constexpr AdlSwappable(int v)
      : value(v)
  {}

  TEST_FUNC friend constexpr void swap(AdlSwappable& lhs, AdlSwappable& rhs)
  {
    int tmp     = lhs.value;
    lhs.value   = rhs.value;
    rhs.value   = tmp;
    lhs.swapped = true;
    rhs.swapped = true;
  }
};

TEST_FUNC constexpr bool tests()
{
  {
    using T = double;
    using C = cuda::std::array<T, 3>;
    C c1    = {1, 2, 3.5};
    C c2    = {4, 5, 6.5};
    c1.swap(c2);
    assert(c1.size() == 3);
    assert(c1[0] == 4);
    assert(c1[1] == 5);
    assert(c1[2] == 6.5);
    assert(c2.size() == 3);
    assert(c2[0] == 1);
    assert(c2[1] == 2);
    assert(c2[2] == 3.5);
  }
  {
    using T = double;
    using C = cuda::std::array<T, 3>;
    C c1    = {1, 2, 3.5};
    C c2    = {4, 5, 6.5};
    cuda::std::swap(c1, c2);
    assert(c1.size() == 3);
    assert(c1[0] == 4);
    assert(c1[1] == 5);
    assert(c1[2] == 6.5);
    assert(c2.size() == 3);
    assert(c2[0] == 1);
    assert(c2[1] == 2);
    assert(c2[2] == 3.5);
  }

  {
    using T = double;
    using C = cuda::std::array<T, 0>;
    C c1    = {};
    C c2    = {};
    c1.swap(c2);
    assert(c1.size() == 0);
    assert(c2.size() == 0);
  }
  {
    using T = double;
    using C = cuda::std::array<T, 0>;
    C c1    = {};
    C c2    = {};
    cuda::std::swap(c1, c2);
    assert(c1.size() == 0);
    assert(c2.size() == 0);
  }
  {
    using T  = NonSwappable;
    using C0 = cuda::std::array<T, 0>;
    C0 l     = {};
    C0 r     = {};
    l.swap(r);
    static_assert(noexcept(l.swap(r)));
  }
  { // the elements are swapped through a swap found by ADL
    using T = AdlSwappable;
    using C = cuda::std::array<T, 2>;
    C c1    = {T{1}, T{2}};
    C c2    = {T{3}, T{4}};
    c1.swap(c2);
    assert(c1[0].value == 3);
    assert(c1[1].value == 4);
    assert(c2[0].value == 1);
    assert(c2[1].value == 2);
    assert(c1[0].swapped && c1[1].swapped);
    assert(c2[0].swapped && c2[1].swapped);
  }

  return true;
}

int main(int, char**)
{
  tests();
  static_assert(tests());
  return 0;
}
