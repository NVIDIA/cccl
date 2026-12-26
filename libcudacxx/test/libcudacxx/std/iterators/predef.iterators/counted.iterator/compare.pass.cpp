//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// template<common_with<I> I2>
//   friend constexpr bool operator==(
//     const counted_iterator& x, const counted_iterator<I2>& y);
// friend constexpr bool operator==(
//   const counted_iterator& x, default_sentinel_t);

#include <cuda/std/cassert>
#include <cuda/std/iterator>

#include "test_comparisons.h"
#include "test_iterators.h"
#include "test_macros.h"

// This iterator is common_with forward_iterator but NOT comparable with it.
template <class It>
class CommonWithForwardIter
{
  It it_;

public:
  using iterator_category = cuda::std::input_iterator_tag;
  using value_type        = typename cuda::std::iterator_traits<It>::value_type;
  using difference_type   = typename cuda::std::iterator_traits<It>::difference_type;
  using pointer           = It;
  using reference         = typename cuda::std::iterator_traits<It>::reference;

  TEST_FUNC constexpr It base() const
  {
    return it_;
  }

  CommonWithForwardIter() = default;
  TEST_FUNC explicit constexpr CommonWithForwardIter(It it)
      : it_(it)
  {}
  TEST_FUNC constexpr CommonWithForwardIter(const forward_iterator<It>& it)
      : it_(it.base())
  {}

  TEST_FUNC constexpr reference operator*() const
  {
    return *it_;
  }

  TEST_FUNC constexpr CommonWithForwardIter& operator++()
  {
    ++it_;
    return *this;
  }
  TEST_FUNC constexpr CommonWithForwardIter operator++(int)
  {
    CommonWithForwardIter tmp(*this);
    ++(*this);
    return tmp;
  }
};

struct InputOrOutputArchetype
{
  using difference_type = int;

  int* ptr;

  TEST_FUNC constexpr int operator*()
  {
    return *ptr;
  }
  TEST_FUNC constexpr void operator++(int)
  {
    ++ptr;
  }
  TEST_FUNC constexpr InputOrOutputArchetype& operator++()
  {
    ++ptr;
    return *this;
  }
};

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {1, 2, 3, 4, 5, 6, 7, 8};

  {
    {
      cuda::std::counted_iterator iter1(forward_iterator<int*>(buffer), 8);
      cuda::std::counted_iterator iter2(CommonWithForwardIter<int*>(buffer), 8);

      assert(testComparisons(iter1, iter2, /*isEqual*/ true, /*isLess*/ false));
      ++iter1;
      assert(testComparisons(iter1, iter2, /*isEqual*/ false, /*isLess*/ false));
    }
  }

  {
    {
      cuda::std::counted_iterator iter(cpp20_input_iterator<int*>(buffer), 8);

      assert(iter != cuda::std::default_sentinel);
      assert(cuda::std::default_sentinel == cuda::std::ranges::next(cuda::std::move(iter), 8));
    }
    {
      cuda::std::counted_iterator iter(forward_iterator<int*>(buffer), 8);

      assert(iter != cuda::std::default_sentinel);
      assert(cuda::std::default_sentinel == cuda::std::ranges::next(iter, 8));
    }
    {
      cuda::std::counted_iterator iter(random_access_iterator<int*>(buffer), 8);

      assert(iter != cuda::std::default_sentinel);
      assert(cuda::std::default_sentinel == cuda::std::ranges::next(iter, 8));
    }
    {
      cuda::std::counted_iterator iter(InputOrOutputArchetype{buffer}, 8);

      assert(iter != cuda::std::default_sentinel);
      assert(cuda::std::default_sentinel == cuda::std::ranges::next(iter, 8));
    }
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
