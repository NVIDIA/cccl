//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/ranges>

// cuda::views::refs(objs...)

#include <cuda/ranges>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/utility>

#include "test_macros.h"

template <class... Ts>
_CCCL_CONCEPT CanRefs =
  _CCCL_REQUIRES_EXPR((variadic Ts), Ts&&... objs)((cuda::views::refs(cuda::std::forward<Ts>(objs)...)));

template <class R>
using RefT = cuda::std::ranges::range_reference_t<R>;

template <class... Ts>
using RefsT = decltype(cuda::views::refs(cuda::std::declval<Ts>()...));

struct Base
{
  int value;
};

struct Derived : Base
{};

// The element type is the arguments' common type, worked out from their pointer types.
static_assert(cuda::std::same_as<RefT<RefsT<int&, int&>>, int&>);
static_assert(cuda::std::same_as<RefT<RefsT<int&, const int&>>, const int&>);
static_assert(cuda::std::same_as<RefT<RefsT<const int&, int&>>, const int&>);
static_assert(cuda::std::same_as<RefT<RefsT<Derived&, Base&>>, Base&>);
static_assert(cuda::std::same_as<RefT<RefsT<Base&, const Derived&>>, const Base&>);
static_assert(cuda::std::same_as<RefT<RefsT<Derived&, Derived&>>, Derived&>);

// Arguments with no common pointer type, rvalues, which would dangle, and no arguments at all are rejected.
static_assert(CanRefs<int&>);
static_assert(!CanRefs<>);
static_assert(!CanRefs<int&, long&>);
static_assert(!CanRefs<int&, Base&>);
static_assert(!CanRefs<int>);
static_assert(!CanRefs<int&&>);
static_assert(!CanRefs<const int>);
static_assert(!CanRefs<int&, int>);
static_assert(!CanRefs<int, int&>);

// The view holds a pointer to each object, so it is a sized, random-access, copyable view, but not a borrowed range.
static_assert(cuda::std::ranges::view<RefsT<int&, int&>>);
static_assert(cuda::std::ranges::random_access_range<RefsT<int&, int&>>);
static_assert(cuda::std::ranges::sized_range<RefsT<int&, int&>>);
static_assert(!cuda::std::ranges::borrowed_range<RefsT<int&, int&>>);
static_assert(cuda::std::movable<RefsT<int&, int&>>);
static_assert(cuda::std::copyable<RefsT<int&, int&>>);
static_assert(noexcept(cuda::views::refs(cuda::std::declval<int&>(), cuda::std::declval<int&>())));

TEST_FUNC constexpr bool test()
{
  {
    // Visits each object, in argument order, and writes through to it.
    int a     = 1;
    int b     = 2;
    int c     = 3;
    auto view = cuda::views::refs(a, b, c);
    assert(view.size() == 3);

    auto it = view.begin();
    assert(&*it++ == &a);
    assert(&*it++ == &b);
    assert(&*it++ == &c);
    assert(it == view.end());
    assert(&view[1] == &b);

    for (auto& x : view)
    {
      x *= 10;
    }
    assert(a == 10);
    assert(b == 20);
    assert(c == 30);
  }
  {
    // The same object may appear more than once.
    int a   = 1;
    int sum = 0;
    for (auto& x : cuda::views::refs(a, a, a))
    {
      sum += x;
    }
    assert(sum == 3);
  }
  {
    // Mixing `const` and non-`const` objects views them as `const`.
    int a       = 1;
    const int b = 2;
    auto view   = cuda::views::refs(a, b);
    assert(&view[0] == &a);
    assert(&view[1] == &b);
  }
  {
    // Derived objects view as their base, without slicing.
    Derived d{};
    Base b{};
    for (auto& x : cuda::views::refs(d, b))
    {
      x.value = 7;
    }
    assert(d.value == 7);
    assert(b.value == 7);
  }
  {
    // A copy of the view refers to the same objects.
    int a       = 1;
    int b       = 2;
    auto view   = cuda::views::refs(a, b);
    auto copied = view;
    copied[0]   = 5;
    assert(a == 5);
    assert(&copied[1] == &b);
  }
  {
    // So does a copy of a view of one object.
    int a       = 1;
    auto view   = cuda::views::refs(a);
    auto copied = view;
    assert(&copied[0] == &a);
  }
  {
    // The view composes with other views.
    int a     = 1;
    int b     = 2;
    int c     = 3;
    auto view = cuda::views::refs(a, b, c) | cuda::std::views::reverse;
    auto it   = view.begin();
    assert(&*it++ == &c);
    assert(&*it++ == &b);
    assert(&*it++ == &a);
    assert(it == view.end());
  }

  return true;
}

int main(int, char**)
{
  test();
#ifdef _CCCL_BUILTIN_ADDRESSOF
  static_assert(test());
#endif // _CCCL_BUILTIN_ADDRESSOF
  return 0;
}
