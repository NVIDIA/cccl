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

// class enumerate_view::iterator

// constexpr iterator(iterator<!Const> i)
//   requires Const && convertible_to<iterator_t<V>, iterator_t<Base>>;

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/memory>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../../range.zip/types.h"
#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"

using ConstIterIncompatibleView =
  BasicView<forward_iterator<int*>,
            forward_iterator<int*>,
            random_access_iterator<const int*>,
            random_access_iterator<const int*>>;
static_assert(!cuda::std::is_convertible_v<cuda::std::ranges::iterator_t<ConstIterIncompatibleView>,
                                           cuda::std::ranges::iterator_t<const ConstIterIncompatibleView>>);

template <class Iterator, class Sentinel = sentinel_wrapper<Iterator>>
TEST_FUNC constexpr void test()
{
  using View                   = MinimalView<Iterator, Sentinel>;
  using EnumerateView          = cuda::std::ranges::enumerate_view<View>;
  using EnumerateIterator      = cuda::std::ranges::iterator_t<EnumerateView>;
  using EnumerateConstIterator = cuda::std::ranges::iterator_t<const EnumerateView>;

  auto make_enumerate_view = [](auto begin, auto end) {
    View view{Iterator(cuda::std::to_address(base(begin))), Sentinel(Iterator(cuda::std::to_address(base(end))))};

    return EnumerateView(cuda::std::move(view));
  };

  static_assert(cuda::std::convertible_to<EnumerateIterator, EnumerateConstIterator>);

  cuda::std::array array{0, 84, 2, 3, 4};
  auto view = make_enumerate_view(array.begin(), array.end());
  {
    // Assigning a non-const iterator to a const-iterator-typed variable invokes
    // the converting constructor.
    decltype(auto) it = view.begin();
    static_assert(cuda::std::same_as<decltype(it), EnumerateConstIterator>);
    decltype(auto) itResult = it.base();
    static_assert(cuda::std::same_as<decltype(itResult), const Iterator&>);
    assert(base(base(itResult)) == cuda::std::to_address(base(array.begin())));

    // Verify ++it
    auto [index, value] = *(++it);
    assert(index == 1);
    assert(value == 84);
  }
}

TEST_FUNC constexpr bool test()
{
  int buffer[3] = {1, 2, 3};
  {
    // Underlying non-const to const not convertible.
    cuda::std::ranges::enumerate_view v(ConstIterIncompatibleView{buffer});
    auto it       = v.begin();
    auto const_it = cuda::std::as_const(v).begin();

    static_assert(!cuda::std::same_as<decltype(it), decltype(const_it)>);

    static_assert(!cuda::std::is_constructible_v<decltype(it), decltype(const_it)>);
    static_assert(!cuda::std::is_constructible_v<decltype(const_it), decltype(it)>);
  }
  {
    cuda::std::ranges::enumerate_view v(NonSimpleCommon{buffer});
    auto it = v.begin();

    cuda::std::ranges::iterator_t<const decltype(v)> const_it = it;
    assert(it == const_it);

    static_assert(!cuda::std::same_as<decltype(it), decltype(const_it)>);

    // We cannot create a non-const iterator from a const iterator.
    static_assert(!cuda::std::is_constructible_v<decltype(it), decltype(const_it)>);
  }
  {
    // Converting away from the start keeps both the index and the underlying iterator.
    cuda::std::ranges::enumerate_view v(NonSimpleCommon{buffer});
    auto it = v.begin();
    ++it;

    cuda::std::ranges::iterator_t<const decltype(v)> const_it = it;
    static_assert(cuda::std::same_as<decltype(const_it.base()), const int* const&>);
    assert(const_it.index() == 1);
    assert(const_it.base() == buffer + 1);

    auto [index, value] = *const_it;
    assert(index == 1);
    assert(value == 2);
  }

  test<cpp17_input_iterator<int*>>();
  test<cpp20_input_iterator<int*>>();
  test<forward_iterator<int*>>();
  test<bidirectional_iterator<int*>>();
  test<random_access_iterator<int*>>();
  test<contiguous_iterator<int*>>();
  test<int*>();

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
