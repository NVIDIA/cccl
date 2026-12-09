//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/algorithm>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include <cuda/experimental/ranges.cuh>

#include <c2h/catch2_test_helper.h>

namespace cudax = cuda::experimental;

template <class... Ts>
_CCCL_CONCEPT can_refs =
  _CCCL_REQUIRES_EXPR((variadic Ts), Ts&&... objs)((cudax::views::refs(cuda::std::forward<Ts>(objs)...)));

template <class R>
using ref_t = cuda::std::ranges::range_reference_t<R>;

template <class... Ts>
using refs_t = decltype(cudax::views::refs(cuda::std::declval<Ts>()...));

struct shape
{
  int scale;
};

struct circle : shape
{};

struct square : shape
{};

// The element type is the argument type that each argument's pointer converts to.
static_assert(cuda::std::same_as<ref_t<refs_t<int&, int&>>, int&>);
static_assert(cuda::std::same_as<ref_t<refs_t<int&, const int&>>, const int&>);
static_assert(cuda::std::same_as<ref_t<refs_t<const int&, int&>>, const int&>);
static_assert(cuda::std::same_as<ref_t<refs_t<circle&, shape&>>, shape&>);
static_assert(cuda::std::same_as<ref_t<refs_t<shape&, const circle&>>, const shape&>);
static_assert(cuda::std::same_as<ref_t<refs_t<circle&, circle&>>, circle&>);
// The element type carries every qualifier of any argument, even when no argument has them all.
static_assert(cuda::std::same_as<ref_t<refs_t<int&, volatile int&>>, volatile int&>);
static_assert(cuda::std::same_as<ref_t<refs_t<const int&, volatile int&>>, const volatile int&>);
static_assert(cuda::std::same_as<ref_t<refs_t<volatile circle&, shape&>>, volatile shape&>);

// The base may come anywhere among unrelated derived types, which have no common type without it.
static_assert(cuda::std::same_as<ref_t<refs_t<shape&, circle&, square&>>, shape&>);
static_assert(cuda::std::same_as<ref_t<refs_t<circle&, shape&, square&>>, shape&>);
static_assert(cuda::std::same_as<ref_t<refs_t<circle&, square&, shape&>>, shape&>);
static_assert(cuda::std::same_as<ref_t<refs_t<circle&, square&, const shape&>>, const shape&>);
static_assert(cuda::std::same_as<ref_t<refs_t<const circle&, square&, shape&>>, const shape&>);
static_assert(!can_refs<circle&, square&>);
static_assert(!can_refs<circle&, square&, circle&>);

// Arguments with no common pointer type, rvalues, which would dangle, and no arguments at all are rejected.
static_assert(can_refs<int&>);
static_assert(!can_refs<>);
static_assert(!can_refs<int&, long&>);
static_assert(!can_refs<int&, shape&>);
static_assert(!can_refs<int>);
static_assert(!can_refs<int&&>);
static_assert(!can_refs<const int>);
static_assert(!can_refs<int&, int>);
static_assert(!can_refs<int, int&>);

// The view holds a pointer to each object, so it is a sized, random-access, copyable view, but not a borrowed range.
static_assert(cuda::std::ranges::view<refs_t<int&, int&>>);
static_assert(cuda::std::ranges::random_access_range<refs_t<int&, int&>>);
static_assert(cuda::std::ranges::sized_range<refs_t<int&, int&>>);
static_assert(!cuda::std::ranges::borrowed_range<refs_t<int&, int&>>);
static_assert(cuda::std::copyable<refs_t<int&, int&>>);
static_assert(noexcept(cudax::views::refs(cuda::std::declval<int&>(), cuda::std::declval<int&>())));

__host__ __device__ constexpr bool test_refs()
{
  {
    // Visits each object, in argument order, and writes through to it.
    int a     = 1;
    int b     = 2;
    int c     = 3;
    auto view = cudax::views::refs(a, b, c);
    if (view.size() != 3)
    {
      return false;
    }

    auto it = view.begin();
    if (&*it++ != &a || &*it++ != &b || &*it++ != &c || it != view.end() || &view[1] != &b)
    {
      return false;
    }

    for (auto& x : view)
    {
      x *= 10;
    }
    if (a != 10 || b != 20 || c != 30)
    {
      return false;
    }
  }
  {
    // The same object may appear more than once, and each appearance refers to it.
    int x{};
    cuda::std::ranges::for_each(cudax::views::refs(x, x), [](int& y) {
      ++y;
    });
    if (x != 2)
    {
      return false;
    }
  }
  {
    // Mixing `const` and non-`const` objects views them as `const`.
    int a       = 1;
    const int b = 2;
    auto view   = cudax::views::refs(a, b);
    if (&view[0] != &a || &view[1] != &b)
    {
      return false;
    }
  }
  {
    // Derived objects view as their base, without slicing.
    shape s{};
    circle c{};
    square q{};
    for (shape& x : cudax::views::refs(s, c, q))
    {
      x.scale = 7;
    }
    if (s.scale != 7 || c.scale != 7 || q.scale != 7)
    {
      return false;
    }
  }
  {
    // Without a base among the arguments, casting one of them to the base gives the base.
    circle c{};
    square q{};
    circle d{};
    for (shape& x : cudax::views::refs(c, q, static_cast<shape&>(d)))
    {
      x.scale = 5;
    }
    if (c.scale != 5 || q.scale != 5 || d.scale != 5)
    {
      return false;
    }
  }
  {
    // A copy of the view refers to the same objects.
    int a       = 1;
    int b       = 2;
    auto view   = cudax::views::refs(a, b);
    auto copied = view;
    copied[0]   = 5;
    if (a != 5 || &copied[1] != &b)
    {
      return false;
    }
  }
  {
    // The underlying view of pointers copies from a non-const lvalue, too, for one object or several.
    int a       = 1;
    int b       = 2;
    auto one    = cudax::views::refs(a).base();
    auto two    = cudax::views::refs(a, b).base();
    auto copied = one;
    auto all    = cuda::std::views::all(two);
    if (*copied.begin() != &a || all.begin()[1] != &b)
    {
      return false;
    }
  }
  {
    // A range argument is one element: cudax::views::refs(r) views r itself, not the elements of r.
    int values[] = {1, 2, 3};
    auto view    = cudax::views::refs(values);
    if (view.size() != 1 || &view[0] != &values)
    {
      return false;
    }
  }
  {
    // The view composes with other views.
    int a     = 1;
    int b     = 2;
    int c     = 3;
    auto view = cudax::views::refs(a, b, c) | cuda::std::views::reverse;
    auto it   = view.begin();
    if (&*it++ != &c || &*it++ != &b || &*it++ != &a || it != view.end())
    {
      return false;
    }
  }
  return true;
}

__global__ void test_refs_on_device()
{
  REQUIRE(test_refs());
}

C2H_TEST("refs views references to its arguments", "[ranges]")
{
  static_assert(test_refs());
  REQUIRE(test_refs());
}

C2H_TEST("refs works in device code", "[ranges]")
{
  test_refs_on_device<<<1, 1>>>();
  REQUIRE_CUDART(cudaGetLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
}
