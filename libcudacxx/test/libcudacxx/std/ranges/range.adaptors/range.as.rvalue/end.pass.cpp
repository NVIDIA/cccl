//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr auto end() requires (!simple-view<V>);
// constexpr auto end() const requires range<const V>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"
#include "types.h"

template <class View>
_CCCL_CONCEPT HasEnd = _CCCL_REQUIRES_EXPR((View), View v)((v.end()));

static_assert(HasEnd<cuda::std::ranges::as_rvalue_view<SimpleView>&>);
static_assert(HasEnd<cuda::std::ranges::as_rvalue_view<SimpleView> const&>);
static_assert(HasEnd<cuda::std::ranges::as_rvalue_view<NonSimpleView>&>);
static_assert(HasEnd<cuda::std::ranges::as_rvalue_view<NonSimpleView> const&>);
static_assert(HasEnd<cuda::std::ranges::as_rvalue_view<NonConstView>&>);
static_assert(!HasEnd<cuda::std::ranges::as_rvalue_view<NonConstView> const&>);

template <class Iter, class Sent, bool IsCommon>
TEST_FUNC constexpr void test_range()
{
  using Expected = cuda::std::conditional_t<IsCommon, cuda::std::move_iterator<Sent>, cuda::std::move_sentinel<Sent>>;
  int a[]        = {1, 2};
  using Range    = cuda::std::ranges::subrange<Iter, Sent>;
  cuda::std::ranges::as_rvalue_view<Range> view(Range(Iter(a), Sent(Iter(a + 2))));
  decltype(auto) last = view.end();
  static_assert(cuda::std::same_as<decltype(last), Expected>);
  assert(base(base(last.base())) == a + 2);
}

template <class Iter, class Sent, bool IsCommon>
TEST_FUNC constexpr void test_const_range()
{
  using Expected = cuda::std::conditional_t<IsCommon, cuda::std::move_iterator<Sent>, cuda::std::move_sentinel<Sent>>;
  int a[]        = {1, 2};
  using Range    = cuda::std::ranges::subrange<Iter, Sent>;
  cuda::std::ranges::as_rvalue_view<Range> view(Range(Iter(a), Sent(Iter(a + 2))));
  decltype(auto) last = cuda::std::as_const(view).end();
  static_assert(cuda::std::same_as<decltype(last), Expected>);
  assert(base(base(last.base())) == a + 2);
}

template <class Iter>
TEST_FUNC constexpr void test_input_iterator()
{
  test_range<Iter, sentinel_wrapper<Iter>, false>();
  test_range<Iter, sized_sentinel<Iter>, false>();
}

template <class Iter>
TEST_FUNC constexpr void test_forward_iterator()
{
  test_range<Iter, Iter, true>();
  test_range<Iter, sentinel_wrapper<Iter>, false>();
  test_range<Iter, sized_sentinel<Iter>, false>();
}

template <class Iter>
TEST_FUNC constexpr void test_const_forward_iterator()
{
  test_const_range<Iter, Iter, true>();
  test_const_range<Iter, sentinel_wrapper<Iter>, false>();
  test_const_range<Iter, sized_sentinel<Iter>, false>();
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

  // A common view gives a move_iterator.
  {
    cuda::std::ranges::as_rvalue_view<SimpleView> view(SimpleView(a, a + 2));
    decltype(auto) last = view.end();
    static_assert(cuda::std::same_as<decltype(last), cuda::std::move_iterator<int*>>);
    assert(last.base() == a + 2);
  }

  // The const overload checks whether const V is common on its own.
  {
    cuda::std::ranges::as_rvalue_view<NonConstCommonView> view(NonConstCommonView(a, a + 2));
    decltype(auto) last = view.end();
    static_assert(cuda::std::same_as<decltype(last), cuda::std::move_iterator<int*>>);
    assert(last.base() == a + 2);

    decltype(auto) clast = cuda::std::as_const(view).end();
    static_assert(cuda::std::same_as<decltype(clast), cuda::std::move_sentinel<sentinel_wrapper<int*>>>);
    assert(base(clast.base()) == a + 2);
  }

  // A non-simple view uses different iterators for the const and the non-const overloads.
  {
    cuda::std::ranges::as_rvalue_view<NonSimpleView> view(NonSimpleView(a, a + 2));
    decltype(auto) last = view.end();
    static_assert(cuda::std::same_as<decltype(last), cuda::std::move_iterator<int*>>);
    assert(last.base() == a + 2);

    decltype(auto) clast = cuda::std::as_const(view).end();
    static_assert(cuda::std::same_as<decltype(clast), cuda::std::move_iterator<const int*>>);
    assert(clast.base() == a + 2);
  }

  // The iterator and the sentinel interoperate.
  {
    using Iter  = forward_iterator<int*>;
    using Range = cuda::std::ranges::subrange<Iter, sized_sentinel<Iter>>;
    cuda::std::ranges::as_rvalue_view<Range> view(Range(Iter(a), sized_sentinel<Iter>(Iter(a + 2))));
    assert(view.end() - view.begin() == 2);
    assert(view.begin() != view.end());
  }
  {
    using Iter  = cpp20_input_iterator<int*>;
    using Range = cuda::std::ranges::subrange<Iter, sentinel_wrapper<Iter>>;
    cuda::std::ranges::as_rvalue_view<Range> view(Range(Iter(a), sentinel_wrapper<Iter>(Iter(a + 2))));
    auto iter = view.begin();
    assert(iter != view.end());
    ++iter;
    ++iter;
    assert(iter == view.end());
  }

  // A simple view calls the const end() of the base.
  {
    bool const_called = false;
    cuda::std::ranges::as_rvalue_view<CVCallView> view(CVCallView(a, a + 2, &const_called));
    assert(view.end().base() == a + 2);
    assert(const_called);
  }

  // An iterator or sentinel that is already a move_iterator or move_sentinel is not wrapped again.
  {
    cuda::std::ranges::as_rvalue_view<MoveIterView> view(MoveIterView(a, a + 2));
    decltype(auto) last = view.end();
    static_assert(cuda::std::same_as<decltype(last), cuda::std::move_iterator<int*>>);
    assert(last.base() == a + 2);
  }
  {
    cuda::std::ranges::as_rvalue_view<MoveSentinelView> view(MoveSentinelView(a, a + 2));
    decltype(auto) last = view.end();
    static_assert(cuda::std::same_as<decltype(last), cuda::std::move_sentinel<sentinel_wrapper<int*>>>);
    assert(base(last.base()) == a + 2);
    assert(view.begin() != last);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
