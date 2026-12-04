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

// cuda::std::enumerate_view::<iterator>::difference_type;
// cuda::std::enumerate_view::<iterator>::value_type;
// cuda::std::enumerate_view::<iterator>::iterator_category;
// cuda::std::enumerate_view::<iterator>::iterator_concept;

#include "../types.h"

#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "test_iterators.h"
#include "test_macros.h"

template <typename T>
_CCCL_CONCEPT HasIteratorCategory = _CCCL_REQUIRES_EXPR((T))(typename(typename T::iterator_category));

template <class Iterator>
using EnumerateViewFor = cuda::std::ranges::enumerate_view<MinimalView<Iterator, sentinel_wrapper<Iterator>>>;

template <class Iterator>
using EnumerateIteratorFor = cuda::std::ranges::iterator_t<EnumerateViewFor<Iterator>>;

struct ForwardIteratorWithInputCategory
{
  using difference_type   = int;
  using value_type        = int;
  using iterator_category = cuda::std::input_iterator_tag;
  using iterator_concept  = cuda::std::forward_iterator_tag;
  TEST_FUNC ForwardIteratorWithInputCategory();
  TEST_FUNC ForwardIteratorWithInputCategory& operator++();
  TEST_FUNC ForwardIteratorWithInputCategory operator++(int);
  TEST_FUNC int& operator*() const;
  TEST_FUNC friend bool operator==(ForwardIteratorWithInputCategory, ForwardIteratorWithInputCategory);
#if TEST_STD_VER <= 2017
  TEST_FUNC friend bool operator!=(ForwardIteratorWithInputCategory, ForwardIteratorWithInputCategory);
#endif // TEST_STD_VER <= 2017
};
static_assert(cuda::std::forward_iterator<ForwardIteratorWithInputCategory>);

TEST_FUNC constexpr void test()
{
  // Check iterator_concept for various categories of ranges
  {
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<cpp17_input_iterator<int*>>::iterator_concept,
                                       cuda::std::input_iterator_tag>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<cpp20_input_iterator<int*>>::iterator_concept,
                                       cuda::std::input_iterator_tag>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<ForwardIteratorWithInputCategory>::iterator_concept,
                                       cuda::std::forward_iterator_tag>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<forward_iterator<int*>>::iterator_concept,
                                       cuda::std::forward_iterator_tag>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<bidirectional_iterator<int*>>::iterator_concept,
                                       cuda::std::bidirectional_iterator_tag>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<random_access_iterator<int*>>::iterator_concept,
                                       cuda::std::random_access_iterator_tag>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<contiguous_iterator<int*>>::iterator_concept,
                                       cuda::std::random_access_iterator_tag>);
    static_assert(
      cuda::std::is_same_v<EnumerateIteratorFor<int*>::iterator_concept, cuda::std::random_access_iterator_tag>);
  }

  // Check iterator_category for various categories of ranges. LWG 4116: input-only bases have none.
  {
    static_assert(!HasIteratorCategory<EnumerateIteratorFor<cpp17_input_iterator<int*>>>);
    static_assert(!HasIteratorCategory<EnumerateIteratorFor<cpp20_input_iterator<int*>>>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<ForwardIteratorWithInputCategory>::iterator_category,
                                       cuda::std::input_iterator_tag>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<forward_iterator<int*>>::iterator_category,
                                       cuda::std::input_iterator_tag>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<bidirectional_iterator<int*>>::iterator_category,
                                       cuda::std::input_iterator_tag>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<random_access_iterator<int*>>::iterator_category,
                                       cuda::std::input_iterator_tag>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<contiguous_iterator<int*>>::iterator_category,
                                       cuda::std::input_iterator_tag>);
    static_assert(cuda::std::is_same_v<EnumerateIteratorFor<int*>::iterator_category, cuda::std::input_iterator_tag>);
  }
}

int main(int, char**)
{
  return 0;
}
