//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

// <ranges>

// class enumerate_view

// class enumerate_view::sentinel

// template<bool OtherConst>
//   requires sized_sentinel_for<sentinel_t<Base>, iterator_t<maybe-const<OtherConst, V>>>
// friend constexpr range_difference_t<maybe-const<OtherConst, V>>
//   operator-(const iterator<OtherConst>& x, const sentinel& y);

// template<bool OtherConst>
//   requires sized_sentinel_for<sentinel_t<Base>, iterator_t<maybe-const<OtherConst, V>>>
// friend constexpr range_difference_t<maybe-const<OtherConst, V>>
//   operator-(const sentinel& x, const iterator<OtherConst>& y);

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"

template <class T>
_CCCL_CONCEPT HasMemberSize = _CCCL_REQUIRES_EXPR((T), T t)((t.size()));

template <bool Const>
struct Iter
{
  int* it_;

  using value_type       = int;
  using difference_type  = cuda::std::ptrdiff_t;
  using iterator_concept = cuda::std::input_iterator_tag;

  TEST_FUNC constexpr decltype(auto) operator*() const
  {
    return *it_;
  }
  TEST_FUNC constexpr Iter& operator++()
  {
    ++it_;
    return *this;
  }
  TEST_FUNC constexpr void operator++(int)
  {
    ++it_;
  }
};

template <bool Const>
struct Sent
{
  int* end_;

  TEST_FUNC constexpr bool operator==(const Iter<Const>& i) const
  {
    return i.it_ == end_;
  }
#if TEST_STD_VER <= 2017
  TEST_FUNC constexpr bool operator!=(const Iter<Const>& i) const
  {
    return i.it_ != end_;
  }
  TEST_FUNC friend constexpr bool operator==(const Iter<Const>& i, const Sent& s)
  {
    return i.it_ == s.end_;
  }
  TEST_FUNC friend constexpr bool operator!=(const Iter<Const>& i, const Sent& s)
  {
    return i.it_ != s.end_;
  }
#endif // TEST_STD_VER <= 2017
};

template <bool Const>
struct SizedSent
{
  int* end_;

  TEST_FUNC constexpr bool operator==(const Iter<Const>& i) const
  {
    return i.it_ == end_;
  }
#if TEST_STD_VER <= 2017
  TEST_FUNC constexpr bool operator!=(const Iter<Const>& i) const
  {
    return i.it_ != end_;
  }
  TEST_FUNC friend constexpr bool operator==(const Iter<Const>& i, const SizedSent& s)
  {
    return i.it_ == s.end_;
  }
  TEST_FUNC friend constexpr bool operator!=(const Iter<Const>& i, const SizedSent& s)
  {
    return i.it_ != s.end_;
  }
#endif // TEST_STD_VER <= 2017

  TEST_FUNC friend constexpr auto operator-(const SizedSent& st, const Iter<Const>& it)
  {
    return st.end_ - it.it_;
  }

  TEST_FUNC friend constexpr auto operator-(const Iter<Const>& it, const SizedSent& st)
  {
    return it.it_ - st.end_;
  }
};

template <bool Const>
struct CrossSizedSent
{
  int* end_;

  template <bool C>
  TEST_FUNC constexpr bool operator==(const Iter<C>& i) const
  {
    return i.it_ == end_;
  }
#if TEST_STD_VER <= 2017
  template <bool C>
  TEST_FUNC constexpr bool operator!=(const Iter<C>& i) const
  {
    return i.it_ != end_;
  }
  template <bool C>
  TEST_FUNC friend constexpr bool operator==(const Iter<C>& i, const CrossSizedSent& s)
  {
    return i.it_ == s.end_;
  }
  template <bool C>
  TEST_FUNC friend constexpr bool operator!=(const Iter<C>& i, const CrossSizedSent& s)
  {
    return i.it_ != s.end_;
  }
#endif // TEST_STD_VER <= 2017

  template <bool C>
  TEST_FUNC friend constexpr auto operator-(const CrossSizedSent& st, const Iter<C>& it)
  {
    return st.end_ - it.it_;
  }

  template <bool C>
  TEST_FUNC friend constexpr auto operator-(const Iter<C>& it, const CrossSizedSent& st)
  {
    return it.it_ - st.end_;
  }
};

template <template <bool> class It, template <bool> class St>
struct BufferView : cuda::std::ranges::view_base
{
  template <cuda::std::size_t N>
  TEST_FUNC constexpr BufferView(int (&b)[N])
      : buffer_(b)
      , size_(N)
  {}

  template <cuda::std::size_t N>
  TEST_FUNC constexpr BufferView(cuda::std::array<int, N>& arr)
      : buffer_(arr.data())
      , size_(N)
  {}

  using iterator       = It<false>;
  using sentinel       = St<false>;
  using const_iterator = It<true>;
  using const_sentinel = St<true>;

  TEST_FUNC constexpr iterator begin()
  {
    return {buffer_};
  }
  TEST_FUNC constexpr const_iterator begin() const
  {
    return {buffer_};
  }
  TEST_FUNC constexpr sentinel end()
  {
    return sentinel{buffer_ + size_};
  }
  TEST_FUNC constexpr const_sentinel end() const
  {
    return const_sentinel{buffer_ + size_};
  }

  int* buffer_;
  cuda::std::size_t size_;
};

template <template <bool> class It, template <bool> class St>
struct SizedBufferView : BufferView<It, St>
{
#if TEST_COMPILER(NVRTC) // nvbug 3961621
  template <cuda::std::size_t N>
  TEST_FUNC constexpr SizedBufferView(int (&b)[N])
      : BufferView<It, St>(b)
  {}

  template <cuda::std::size_t N>
  TEST_FUNC constexpr SizedBufferView(cuda::std::array<int, N>& arr)
      : BufferView<It, St>(arr)
  {}
#else // ^^^ TEST_COMPILER(NVRTC) ^^^ / vvv !TEST_COMPILER(NVRTC) vvv
  using BufferView<It, St>::BufferView;
#endif // !TEST_COMPILER(NVRTC)

  using typename BufferView<It, St>::iterator;
  using typename BufferView<It, St>::sentinel;
  using typename BufferView<It, St>::const_iterator;
  using typename BufferView<It, St>::const_sentinel;

  using BufferView<It, St>::begin;
  using BufferView<It, St>::end;

  TEST_FUNC constexpr cuda::std::size_t size()
  {
    return BufferView<It, St>::size_;
  }
};

template <class T, class U>
_CCCL_CONCEPT HasMinus = _CCCL_REQUIRES_EXPR((T, U), const T t, const U u)((t - u));

template <class BaseView>
using EnumerateView = cuda::std::ranges::enumerate_view<BaseView>;

template <class BaseView>
using EnumerateIter = cuda::std::ranges::iterator_t<EnumerateView<BaseView>>;

template <class BaseView>
using EnumerateConstIter = cuda::std::ranges::iterator_t<const EnumerateView<BaseView>>;

template <class BaseView>
using EnumerateSentinel = cuda::std::ranges::sentinel_t<EnumerateView<BaseView>>;

template <class BaseView>
using EnumerateConstSentinel = cuda::std::ranges::sentinel_t<const EnumerateView<BaseView>>;

TEST_FUNC constexpr void testConstraints()
{
  // Base is not sized
  {
    using Base = BufferView<Iter, Sent>;

    static_assert(!HasMemberSize<Base>);
    static_assert(!cuda::std::ranges::sized_range<Base>);

    static_assert(!HasMinus<EnumerateIter<Base>, EnumerateSentinel<Base>>);
    static_assert(!HasMinus<EnumerateIter<Base>, EnumerateConstSentinel<Base>>);

    static_assert(!HasMinus<EnumerateConstIter<Base>, EnumerateSentinel<Base>>);
    static_assert(!HasMinus<EnumerateConstIter<Base>, EnumerateConstSentinel<Base>>);

    static_assert(!HasMinus<EnumerateSentinel<Base>, EnumerateIter<Base>>);
    static_assert(!HasMinus<EnumerateSentinel<Base>, EnumerateConstIter<Base>>);

    static_assert(!HasMinus<EnumerateConstSentinel<Base>, EnumerateIter<Base>>);
    static_assert(!HasMinus<EnumerateConstSentinel<Base>, EnumerateConstIter<Base>>);
  }

  // Base is sized but not cross const
  {
    using Base = SizedBufferView<Iter, Sent>;

    static_assert(HasMemberSize<Base>);
    static_assert(cuda::std::ranges::sized_range<Base>);

    // static_assert(HasMinus<EnumerateIter<Base>, EnumerateSentinel<Base>>);
    static_assert(!HasMinus<EnumerateIter<Base>, EnumerateConstSentinel<Base>>);

    static_assert(!HasMinus<EnumerateConstIter<Base>, EnumerateSentinel<Base>>);
    // static_assert(HasMinus<EnumerateConstIter<Base>, EnumerateConstSentinel<Base>>);

    // static_assert(HasMinus<EnumerateSentinel<Base>, EnumerateIter<Base>>);
    static_assert(!HasMinus<EnumerateSentinel<Base>, EnumerateConstIter<Base>>);

    static_assert(!HasMinus<EnumerateConstSentinel<Base>, EnumerateIter<Base>>);
    // static_assert(HasMinus<EnumerateConstSentinel<Base>, EnumerateConstIter<Base>>);
  }

  // Base is cross const sized
  {
    using Base = BufferView<Iter, CrossSizedSent>;

    static_assert(!HasMemberSize<Base>);
    static_assert(!cuda::std::ranges::sized_range<Base>);

    static_assert(HasMinus<EnumerateIter<Base>, EnumerateSentinel<Base>>);
    static_assert(HasMinus<EnumerateIter<Base>, EnumerateConstSentinel<Base>>);

    static_assert(HasMinus<EnumerateConstIter<Base>, EnumerateSentinel<Base>>);
    static_assert(HasMinus<EnumerateConstIter<Base>, EnumerateConstSentinel<Base>>);

    static_assert(HasMinus<EnumerateSentinel<Base>, EnumerateIter<Base>>);
    static_assert(HasMinus<EnumerateSentinel<Base>, EnumerateConstIter<Base>>);

    static_assert(HasMinus<EnumerateConstSentinel<Base>, EnumerateIter<Base>>);
    static_assert(HasMinus<EnumerateConstSentinel<Base>, EnumerateConstIter<Base>>);
  }
}

TEST_FUNC constexpr bool test()
{
  int buffer[] = {1, 2, 3, 4, 5};

  // Base is sized but not cross const
  {
    using Base = SizedBufferView<Iter, SizedSent>;

    static_assert(HasMemberSize<Base>);
    static_assert(cuda::std::ranges::sized_range<Base>);

    Base base{buffer};
    auto ev         = base | cuda::std::views::enumerate;
    auto iter       = ev.begin();
    auto const_iter = cuda::std::as_const(ev).begin();
    auto sent       = ev.end();
    auto const_sent = cuda::std::as_const(ev).end();

    // Asssert difference
    assert(iter - sent == -5);
    assert(sent - iter == 5);
    assert(const_iter - const_sent == -5);
    assert(const_sent - const_iter == 5);
  }

  // Base is cross const sized
  {
    using Base = BufferView<Iter, CrossSizedSent>;

    static_assert(!HasMemberSize<Base>);
    static_assert(!cuda::std::ranges::sized_range<Base>);

    Base base{buffer};
    auto ev         = base | cuda::std::views::enumerate;
    auto iter       = ev.begin();
    auto const_iter = cuda::std::as_const(ev).begin();
    auto sent       = ev.end();
    auto const_sent = cuda::std::as_const(ev).end();

    // Assert difference
    assert(iter - sent == -5);
    assert(sent - iter == 5);
    assert(iter - const_sent == -5);
    assert(const_sent - iter == 5);
    assert(const_iter - sent == -5);
    assert(sent - const_iter == 5);
    assert(const_iter - const_sent == -5);
    assert(const_sent - const_iter == 5);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
