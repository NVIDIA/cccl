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

//  constexpr sentinel(sentinel<!Const> other)
//       requires Const && convertible_to<sentinel_t<V>, sentinel_t<Base>>;

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/memory>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "../../range.zip/types.h"
#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"

template <class T>
struct convertible_sentinel_wrapper
{
  explicit convertible_sentinel_wrapper() = default;
  TEST_FUNC constexpr convertible_sentinel_wrapper(const T& it)
      : it_(it)
  {}

  template <class U, cuda::std::enable_if_t<cuda::std::convertible_to<const U&, T>, int> = 0>
  TEST_FUNC constexpr convertible_sentinel_wrapper(const convertible_sentinel_wrapper<U>& other)
      : it_(other.it_)
  {}

  TEST_FUNC constexpr friend bool operator==(convertible_sentinel_wrapper const& self, const T& other)
  {
    return self.it_ == other;
  }
#if TEST_STD_VER <= 2017
  TEST_FUNC constexpr friend bool operator==(const T& other, convertible_sentinel_wrapper const& self)
  {
    return self.it_ == other;
  }
  TEST_FUNC constexpr friend bool operator!=(convertible_sentinel_wrapper const& self, const T& other)
  {
    return self.it_ != other;
  }
  TEST_FUNC constexpr friend bool operator!=(const T& other, convertible_sentinel_wrapper const& self)
  {
    return self.it_ != other;
  }
#endif // TEST_STD_VER <= 2017
  T it_;
};

struct NonSimpleNonCommonConvertibleView : IntBufferView
{
  DELEGATE_INTBUFFERVIEW(NonSimpleNonCommonConvertibleView, IntBufferView)

  TEST_FUNC constexpr int* begin()
  {
    return buffer_;
  }
  TEST_FUNC constexpr const int* begin() const
  {
    return buffer_;
  }
  TEST_FUNC constexpr convertible_sentinel_wrapper<int*> end()
  {
    return convertible_sentinel_wrapper<int*>(buffer_ + size_);
  }
  TEST_FUNC constexpr convertible_sentinel_wrapper<const int*> end() const
  {
    return convertible_sentinel_wrapper<const int*>(buffer_ + size_);
  }
};

// convertible_to<sentinel<false>, sentinel<Const>>
static_assert(
  cuda::std::convertible_to<
    cuda::std::ranges::sentinel_t<cuda::std::ranges::enumerate_view<NonSimpleNonCommonConvertibleView>>,
    cuda::std::ranges::sentinel_t<cuda::std::ranges::enumerate_view<NonSimpleNonCommonConvertibleView> const>>);

template <class Iterator, class Sentinel = sentinel_wrapper<Iterator>>
TEST_FUNC constexpr void test()
{
  using View                   = MinimalView<Iterator, Sentinel>;
  using EnumerateView          = cuda::std::ranges::enumerate_view<View>;
  using EnumerateSentinel      = cuda::std::ranges::sentinel_t<EnumerateView>;
  using EnumerateConstSentinel = cuda::std::ranges::sentinel_t<const EnumerateView>;

  auto make_enumerate_view = [](auto begin, auto end) {
    View view{Iterator(cuda::std::to_address(base(begin))), Sentinel(Iterator(cuda::std::to_address(base(end))))};

    return EnumerateView(cuda::std::move(view));
  };

  static_assert(cuda::std::is_convertible_v<EnumerateSentinel, EnumerateConstSentinel>);

  cuda::std::array array{0, 1, 2, 3, 84};
  auto view = make_enumerate_view(array.begin(), array.end());

  {
    // Assigning a non-const sentinel to a const-sentinel-typed variable invokes
    // the converting constructor.
    decltype(auto) st = view.end();
    static_assert(cuda::std::same_as<decltype(st), EnumerateSentinel>);
    decltype(auto) sResult = st.base();
    static_assert(cuda::std::same_as<decltype(sResult), Sentinel>);
    assert(base(base(sResult)) == cuda::std::to_address(base(array.end())));

    // Verify assignment
    EnumerateConstSentinel cs = st;
    decltype(auto) csResult   = cs.base();
    static_assert(cuda::std::same_as<decltype(csResult), Sentinel>);
    assert(base(base(csResult)) == cuda::std::to_address(base(array.end())));
  }
}

TEST_FUNC constexpr bool test()
{
  int buffer[3] = {1, 2, 3};

  // Underlying non-const to const not convertible.
  {
    cuda::std::ranges::enumerate_view v{NonSimpleNonCommonConvertibleView(buffer)};
    auto st       = v.end();
    auto const_st = cuda::std::as_const(v).end();

    static_assert(!cuda::std::same_as<decltype(st), decltype(const_st)>);

    // We cannot create a non-const sentinel from a const sentinel.
    static_assert(!cuda::std::is_constructible_v<decltype(st), decltype(const_st)>);

    // We can create a const sentinel from a non-const sentinel.
    static_assert(cuda::std::is_constructible_v<decltype(const_st), decltype(st)>);
  }
  {
    cuda::std::ranges::enumerate_view v{NonSimpleNonCommonConvertibleView(buffer)};
    auto st                                                   = v.end();
    cuda::std::ranges::sentinel_t<const decltype(v)> const_st = st;

    static_assert(!cuda::std::same_as<decltype(st), decltype(const_st)>);

    // We cannot create a non-const sentinel from a const sentinel.
    static_assert(!cuda::std::is_constructible_v<decltype(st), decltype(const_st)>);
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
