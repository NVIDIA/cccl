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
//   requires sentinel_for<sentinel_t<Base>, iterator_t<maybe-const<OtherConst, V>>>
// friend constexpr bool operator==(const iterator<OtherConst>& x, const sentinel& y);

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../../range.zip/types.h"
#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"
#include "test_range.h"

template <class T, class U>
_CCCL_CONCEPT weakly_equality_comparable_with = cuda::std::__weakly_equality_comparable_with<T, U>;

using Iterator      = random_access_iterator<int*>;
using ConstIterator = contiguous_iterator<const int*>;

template <bool Const>
struct ComparableSentinel
{
  using Iter = cuda::std::conditional_t<Const, ConstIterator, Iterator>;
  Iter iter_;

  explicit ComparableSentinel() = default;
  TEST_FUNC constexpr explicit ComparableSentinel(const Iter& it)
      : iter_(it)
  {}

  TEST_FUNC constexpr friend bool operator==(const Iterator& i, const ComparableSentinel& s)
  {
    return base(i) == base(s.iter_);
  }
#if TEST_STD_VER <= 2017
  TEST_FUNC constexpr friend bool operator==(const ComparableSentinel& s, const Iterator& i)
  {
    return base(i) == base(s.iter_);
  }
  TEST_FUNC constexpr friend bool operator!=(const Iterator& i, const ComparableSentinel& s)
  {
    return base(i) != base(s.iter_);
  }
  TEST_FUNC constexpr friend bool operator!=(const ComparableSentinel& s, const Iterator& i)
  {
    return base(i) != base(s.iter_);
  }
#endif // TEST_STD_VER <= 2017

  TEST_FUNC constexpr friend bool operator==(const ConstIterator& i, const ComparableSentinel& s)
  {
    return base(i) == base(s.iter_);
  }
#if TEST_STD_VER <= 2017
  TEST_FUNC constexpr friend bool operator==(const ComparableSentinel& s, const ConstIterator& i)
  {
    return base(i) == base(s.iter_);
  }
  TEST_FUNC constexpr friend bool operator!=(const ConstIterator& i, const ComparableSentinel& s)
  {
    return base(i) != base(s.iter_);
  }
  TEST_FUNC constexpr friend bool operator!=(const ComparableSentinel& s, const ConstIterator& i)
  {
    return base(i) != base(s.iter_);
  }
#endif // TEST_STD_VER <= 2017
};

struct ComparableView : IntBufferView
{
  DELEGATE_INTBUFFERVIEW(ComparableView, IntBufferView)

  TEST_FUNC constexpr auto begin()
  {
    return Iterator(buffer_);
  }
  TEST_FUNC constexpr auto begin() const
  {
    return ConstIterator(buffer_);
  }
  TEST_FUNC constexpr auto end()
  {
    return ComparableSentinel<false>(Iterator(buffer_ + size_));
  }
  TEST_FUNC constexpr auto end() const
  {
    return ComparableSentinel<true>(ConstIterator(buffer_ + size_));
  }
};

struct ConstIncompatibleView : IntBufferView
{
  DELEGATE_INTBUFFERVIEW(ConstIncompatibleView, IntBufferView)

  TEST_FUNC constexpr random_access_iterator<int*> begin()
  {
    return random_access_iterator<int*>(buffer_);
  }
  TEST_FUNC constexpr contiguous_iterator<const int*> begin() const
  {
    return contiguous_iterator<const int*>(buffer_);
  }
  TEST_FUNC constexpr sentinel_wrapper<random_access_iterator<int*>> end()
  {
    return sentinel_wrapper<random_access_iterator<int*>>(random_access_iterator<int*>(buffer_ + size_));
  }
  TEST_FUNC constexpr sentinel_wrapper<contiguous_iterator<const int*>> end() const
  {
    return sentinel_wrapper<contiguous_iterator<const int*>>(contiguous_iterator<const int*>(buffer_ + size_));
  }
};

TEST_FUNC constexpr bool test()
{
  int buffer[] = {0, 1, 2, 3, 85};
  {
    // simple-view: const and non-const have the same iterator/sentinel type
    using View = cuda::std::ranges::enumerate_view<SimpleNonCommon>;
    static_assert(!cuda::std::ranges::common_range<View>);
    static_assert(simple_view<View>);

    static_assert(
      weakly_equality_comparable_with<cuda::std::ranges::iterator_t<View>, cuda::std::ranges::sentinel_t<View>>);

    View ev{SimpleNonCommon(buffer)};

    assert(ev.begin() != ev.end());
    assert(ev.begin() + 1 != ev.end());
    assert(ev.begin() + 2 != ev.end());
    assert(ev.begin() + 3 != ev.end());
    assert(ev.begin() + 5 == ev.end());
  }

  {
    // !simple-view: const and non-const have different iterator/sentinel types
    using View = cuda::std::ranges::enumerate_view<NonSimpleNonCommon>;
    static_assert(!cuda::std::ranges::common_range<View>);
    static_assert(!simple_view<View>);

    using Iter      = cuda::std::ranges::iterator_t<View>;
    using ConstIter = cuda::std::ranges::iterator_t<const View>;
    static_assert(!cuda::std::is_same_v<Iter, ConstIter>);

    using Sentinel      = cuda::std::ranges::sentinel_t<View>;
    using ConstSentinel = cuda::std::ranges::sentinel_t<const View>;
    static_assert(!cuda::std::is_same_v<Sentinel, ConstSentinel>);

    static_assert(weakly_equality_comparable_with<Iter, Sentinel>);
    static_assert(!weakly_equality_comparable_with<ConstIter, Sentinel>);
    static_assert(weakly_equality_comparable_with<Iter, ConstSentinel>);
    static_assert(weakly_equality_comparable_with<ConstIter, ConstSentinel>);

    View ev{NonSimpleNonCommon(buffer)};

    assert(ev.begin() != ev.end());
    assert(ev.begin() + 5 == ev.end());

    assert(ev.begin() != cuda::std::as_const(ev).end());
    assert(ev.begin() + 5 == cuda::std::as_const(ev).end());
    // the above works because
    static_assert(cuda::std::convertible_to<Iter, ConstIter>);

    assert(cuda::std::as_const(ev).begin() != cuda::std::as_const(ev).end());
    assert(cuda::std::as_const(ev).begin() + 5 == cuda::std::as_const(ev).end());
  }

  {
    // underlying const/non-const sentinel can be compared with both const/non-const iterator
    using View = cuda::std::ranges::enumerate_view<ComparableView>;
    static_assert(!cuda::std::ranges::common_range<View>);
    static_assert(!simple_view<View>);

    using Iter      = cuda::std::ranges::iterator_t<View>;
    using ConstIter = cuda::std::ranges::iterator_t<const View>;
    static_assert(!cuda::std::is_same_v<Iter, ConstIter>);

    using Sentinel      = cuda::std::ranges::sentinel_t<View>;
    using ConstSentinel = cuda::std::ranges::sentinel_t<const View>;
    static_assert(!cuda::std::is_same_v<Sentinel, ConstSentinel>);

    static_assert(weakly_equality_comparable_with<Iter, Sentinel>);
    static_assert(weakly_equality_comparable_with<ConstIter, Sentinel>);
    static_assert(weakly_equality_comparable_with<Iter, ConstSentinel>);
    static_assert(weakly_equality_comparable_with<ConstIter, ConstSentinel>);

    View ev{ComparableView(buffer)};

    assert(ev.begin() != ev.end());
    assert(ev.begin() + 5 == ev.end());

    static_assert(!cuda::std::convertible_to<Iter, ConstIter>);

    assert(ev.begin() != cuda::std::as_const(ev).end());
    assert(ev.begin() + 5 == cuda::std::as_const(ev).end());

    assert(cuda::std::as_const(ev).begin() != ev.end());
    assert(cuda::std::as_const(ev).begin() + 5 == ev.end());

    assert(cuda::std::as_const(ev).begin() != cuda::std::as_const(ev).end());
    assert(cuda::std::as_const(ev).begin() + 5 == cuda::std::as_const(ev).end());
  }

  {
    // underlying const/non-const sentinel cannot be compared with non-const/const iterator
    using View = cuda::std::ranges::enumerate_view<ConstIncompatibleView>;
    static_assert(!cuda::std::ranges::common_range<View>);
    static_assert(!simple_view<View>);

    using Iter      = cuda::std::ranges::iterator_t<View>;
    using ConstIter = cuda::std::ranges::iterator_t<const View>;
    static_assert(!cuda::std::is_same_v<Iter, ConstIter>);

    using Sentinel      = cuda::std::ranges::sentinel_t<View>;
    using ConstSentinel = cuda::std::ranges::sentinel_t<const View>;
    static_assert(!cuda::std::is_same_v<Sentinel, ConstSentinel>);
    static_assert(!cuda::std::convertible_to<Iter, ConstIter>);

    static_assert(weakly_equality_comparable_with<Iter, Sentinel>);
    static_assert(!weakly_equality_comparable_with<ConstIter, Sentinel>);
    static_assert(!weakly_equality_comparable_with<Iter, ConstSentinel>);
    static_assert(weakly_equality_comparable_with<ConstIter, ConstSentinel>);

    View ev{ConstIncompatibleView(buffer)};

    assert(ev.begin() != ev.end());
    assert(ev.begin() + 5 == ev.end());

    assert(cuda::std::as_const(ev).begin() != cuda::std::as_const(ev).end());
    assert(cuda::std::as_const(ev).begin() + 5 == cuda::std::as_const(ev).end());
  }

  {
    // sentinel comparison with input move-only iterator must work without copying the iterator
    using InputIterator = cpp20_input_iterator<int*>;
    using Sentinel      = sentinel_wrapper<InputIterator>;
    using View          = MinimalView<InputIterator, Sentinel>;
    static_assert(simple_view<View>);

    View mv{InputIterator(buffer), Sentinel(InputIterator(buffer + 5))};
    cuda::std::ranges::enumerate_view ev(cuda::std::move(mv));

    auto it = ev.begin();
    assert(it != ev.end());
    assert(ev.end() != it);

    // enumerate_view iterator only has operator+ when the underlying range is random-access.
    // for input_iterator we increment it explicitly.
    cuda::std::ranges::advance(it, 5);

    assert(it == ev.end());
    assert(ev.end() == it);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
