//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr auto begin() requires (!simple-view<V>);
// constexpr auto begin() const requires range<const V>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "MoveOnly.h"
#include "test_iterators.h"
#include "test_macros.h"
#include "types.h"

template <class View>
_CCCL_CONCEPT HasBegin = _CCCL_REQUIRES_EXPR((View), View v)((v.begin()));

static_assert(HasBegin<cuda::std::ranges::as_rvalue_view<SimpleView>&>);
static_assert(HasBegin<cuda::std::ranges::as_rvalue_view<SimpleView> const&>);
static_assert(HasBegin<cuda::std::ranges::as_rvalue_view<NonSimpleView>&>);
static_assert(HasBegin<cuda::std::ranges::as_rvalue_view<NonSimpleView> const&>);
static_assert(HasBegin<cuda::std::ranges::as_rvalue_view<NonConstView>&>);
static_assert(!HasBegin<cuda::std::ranges::as_rvalue_view<NonConstView> const&>);

template <class Iter, class Sent>
TEST_FUNC constexpr void test_range()
{
  int a[]     = {1, 2};
  using Range = cuda::std::ranges::subrange<Iter, Sent>;
  cuda::std::ranges::as_rvalue_view<Range> view(Range(Iter(a), Sent(Iter(a + 2))));
  // Call begin() only once, a subrange of a move-only iterator moves its iterator out.
  decltype(auto) iter = view.begin();
  static_assert(cuda::std::same_as<decltype(iter), cuda::std::move_iterator<Iter>>);
  assert(base(iter.base()) == a);
}

template <class Iter, class Sent>
TEST_FUNC constexpr void test_const_range()
{
  int a[]     = {1, 2};
  using Range = cuda::std::ranges::subrange<Iter, Sent>;
  cuda::std::ranges::as_rvalue_view<Range> view(Range(Iter(a), Sent(Iter(a + 2))));
  decltype(auto) iter = cuda::std::as_const(view).begin();
  static_assert(cuda::std::same_as<decltype(iter), cuda::std::move_iterator<Iter>>);
  assert(base(iter.base()) == a);
}

template <class Iter>
TEST_FUNC constexpr void test_input_iterator()
{
  test_range<Iter, sentinel_wrapper<Iter>>();
  test_range<Iter, sized_sentinel<Iter>>();
}

template <class Iter>
TEST_FUNC constexpr void test_forward_iterator()
{
  test_range<Iter, Iter>();
  test_range<Iter, sentinel_wrapper<Iter>>();
  test_range<Iter, sized_sentinel<Iter>>();
}

template <class Iter>
TEST_FUNC constexpr void test_const_forward_iterator()
{
  test_const_range<Iter, Iter>();
  test_const_range<Iter, sentinel_wrapper<Iter>>();
  test_const_range<Iter, sized_sentinel<Iter>>();
}

TEST_FUNC constexpr bool test()
{
  test_input_iterator<cpp17_input_iterator<int*>>();
  test_input_iterator<cpp20_input_iterator<int*>>();
  test_forward_iterator<forward_iterator<int*>>();
  test_forward_iterator<bidirectional_iterator<int*>>();
  test_forward_iterator<random_access_iterator<int*>>();
  test_forward_iterator<contiguous_iterator<int*>>();
  test_forward_iterator<int*>();

  test_const_forward_iterator<forward_iterator<const int*>>();
  test_const_forward_iterator<bidirectional_iterator<const int*>>();
  test_const_forward_iterator<random_access_iterator<const int*>>();
  test_const_forward_iterator<contiguous_iterator<const int*>>();
  test_const_forward_iterator<const int*>();

  int a[] = {1, 2};

  // A non-simple view uses different iterators for the const and the non-const overloads.
  {
    cuda::std::ranges::as_rvalue_view<NonSimpleView> view(NonSimpleView(a, a + 2));
    decltype(auto) iter = view.begin();
    static_assert(cuda::std::same_as<decltype(iter), cuda::std::move_iterator<int*>>);
    assert(iter.base() == a);

    decltype(auto) citer = cuda::std::as_const(view).begin();
    static_assert(cuda::std::same_as<decltype(citer), cuda::std::move_iterator<const int*>>);
    assert(citer.base() == a);
  }

  // The elements are rvalues.
  {
    cuda::std::ranges::as_rvalue_view<SimpleView> view(SimpleView(a, a + 2));
    decltype(auto) iter = view.begin();
    static_assert(cuda::std::same_as<decltype(iter), cuda::std::move_iterator<int*>>);
    static_assert(cuda::std::same_as<decltype(*iter), int&&>);
    assert(*iter == 1);
  }

  // Iterating moves the elements out of the underlying range.
  {
    MoveOnly elements[] = {1, 2, 3};
    using Range         = cuda::std::ranges::subrange<MoveOnly*>;
    cuda::std::ranges::as_rvalue_view<Range> view(Range(elements, elements + 3));
    int expected = 1;
    for (MoveOnly element : view)
    {
      assert(element.get() == expected);
      ++expected;
    }
    assert(expected == 4);
    for (const MoveOnly& element : elements)
    {
      assert(element.get() == 0); // MoveOnly sets a moved-from object to 0
    }
  }

  // A simple view calls the const begin() of the base.
  {
    bool const_called = false;
    cuda::std::ranges::as_rvalue_view<CVCallView> view(CVCallView(a, a + 2, &const_called));
    assert(view.begin().base() == a);
    assert(const_called);
  }

  // An iterator that is already a move_iterator is not wrapped again.
  {
    cuda::std::ranges::as_rvalue_view<MoveIterView> view(MoveIterView(a, a + 2));
    decltype(auto) iter = view.begin();
    static_assert(cuda::std::same_as<decltype(iter), cuda::std::move_iterator<int*>>);
    assert(iter.base() == a);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
