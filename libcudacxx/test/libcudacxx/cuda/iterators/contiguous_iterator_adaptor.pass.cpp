//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// Transform iterators satisfy __is_contiguous_iterator_or_adaptor_v when their stored iterator does. Iterators are
// viewed as a tree: __unwrap_iterator_adaptor returns a tuple of the raw pointers of all contiguous storage in the tree
// that can be rebuilt, and __rebind_iterator_adaptor rebuilds that storage in place over different contiguous regions.
// Iterators that cannot be unwrapped and rebuilt, like counting or reverse iterators, do not contribute a pointer and
// are kept as they are.

#include <cuda/iterator>
#include <cuda/std/cassert>
#include <cuda/std/iterator>
#include <cuda/std/memory>
#include <cuda/std/span>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include "test_iterators.h"
#include "test_macros.h"

struct PlusOne
{
  TEST_FUNC constexpr int operator()(int value) const
  {
    return value + 1;
  }
};

struct TimesTwo
{
  TEST_FUNC constexpr int operator()(int value) const
  {
    return value * 2;
  }
};

struct Narrow
{
  TEST_FUNC constexpr char operator()(int value) const
  {
    return static_cast<char>(value);
  }
};

// Contiguous iterator with no base(). Recognized because pointer_traits::to_address opts it in.
struct addressable_iterator
{
  using iterator_category = cuda::std::contiguous_iterator_tag;
  using value_type        = int;
  using difference_type   = cuda::std::ptrdiff_t;
  using pointer           = int*;
  using reference         = int&;

  int* ptr_;

  TEST_FUNC constexpr explicit addressable_iterator(int* ptr)
      : ptr_(ptr)
  {}

  TEST_FUNC constexpr reference operator*() const
  {
    return *ptr_;
  }

  TEST_FUNC constexpr pointer operator->() const
  {
    return ptr_;
  }
};

template <>
struct cuda::std::pointer_traits<addressable_iterator>
{
  using pointer         = addressable_iterator;
  using element_type    = int;
  using difference_type = cuda::std::ptrdiff_t;

  TEST_FUNC static constexpr int* to_address(pointer iter)
  {
    return iter.ptr_;
  }
};

template <class Iter, bool Expected>
TEST_FUNC constexpr void test_trait()
{
  static_assert(cuda::__is_contiguous_iterator_or_adaptor_v<Iter> == Expected);
  static_assert(cuda::__is_contiguous_iterator_or_adaptor_v<const Iter> == Expected);
  static_assert(cuda::__is_contiguous_iterator_or_adaptor_v<volatile Iter> == Expected);
  static_assert(cuda::__is_contiguous_iterator_or_adaptor_v<const volatile Iter> == Expected);
  static_assert(cuda::__is_contiguous_iterator_or_adaptor_v<Iter&> == Expected);
  static_assert(cuda::__is_contiguous_iterator_or_adaptor_v<const Iter&> == Expected);
  static_assert(cuda::__is_contiguous_iterator_or_adaptor_v<Iter&&> == Expected);
}

struct Plus
{
  TEST_FUNC constexpr int operator()(int lhs, int rhs) const
  {
    return lhs + rhs;
  }
};

template <class Iter, class... Ptrs>
TEST_FUNC constexpr void test_unwrapped()
{
  static_assert(cuda::std::is_same_v<cuda::__unwrapped_iterator_t<Iter>, cuda::std::tuple<Ptrs...>>);
  static_assert(cuda::std::is_same_v<cuda::__unwrapped_iterator_t<const Iter&>, cuda::std::tuple<Ptrs...>>);
  static_assert(cuda::std::is_same_v<cuda::__unwrapped_iter_value_t<Iter>,
                                     cuda::std::tuple<cuda::std::remove_cv_t<cuda::std::remove_pointer_t<Ptrs>>...>>);
  static_assert(cuda::__iter_can_rebind<Iter, cuda::std::tuple<Ptrs...>>);
}

TEST_FUNC constexpr bool test()
{
  int buffer[4] = {1, 2, 3, 4};
  int staged[4] = {10, 20, 30, 40};

  test_trait<int*, true>();
  test_trait<const int*, true>();
  // The contiguous iterator tag does not opt in. pointer_traits::to_address does.
  test_trait<contiguous_iterator<int*>, false>();
  test_trait<cuda::counting_iterator<int>, false>();
  test_trait<random_access_iterator<int*>, false>();

  {
    int* input     = buffer;
    auto unwrapped = cuda::__unwrap_iterator_adaptor(input);
    test_unwrapped<int*, int*>();
    test_unwrapped<const int*, const int*>();
    test_unwrapped<volatile int*, volatile int*>();
    static_assert(cuda::std::is_same_v<decltype(unwrapped), cuda::std::tuple<int*>>);
    assert(cuda::std::get<0>(unwrapped) == buffer);

    // A pointer is rebuilt in place. int* converts to const int*, so the pointee stays const
    const int* const_input = buffer;
    cuda::__rebind_iterator_adaptor(const_input, staged);
    assert(const_input == staged);
    static_assert(!cuda::__iter_can_unwrap<int*>);
    static_assert(!cuda::__iter_can_rebind<int*, cuda::std::tuple<const int*>>);
    static_assert(!cuda::__iter_can_rebind<int*, cuda::std::tuple<int*, int*>>);

    // A counting iterator holds no storage, so it is kept as it is
    cuda::counting_iterator<int> counting{4};
    test_unwrapped<cuda::counting_iterator<int>>();
    static_assert(!cuda::__iter_can_rebind<cuda::counting_iterator<int>, cuda::std::tuple<int*>>);
    static_assert(!cuda::__iter_can_unwrap<cuda::counting_iterator<int>>);
    cuda::__rebind_iterator_adaptor(counting, cuda::std::tuple<>{});
    assert(*counting == 4);
  }

  {
    using Iter = cuda::transform_iterator<PlusOne, int*>;
    test_trait<Iter, true>();
    test_unwrapped<Iter, int*>();
    static_assert(cuda::__iter_can_unwrap<Iter>);
    static_assert(
      cuda::__is_contiguous_iterator_or_adaptor_v<Iter> == cuda::__is_contiguous_iterator_or_adaptor_v<int*>);

    Iter iter{buffer, PlusOne{}};
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter + 2)) == buffer + 2);

    assert(*iter == 2);
    iter.__rebind(cuda::std::tuple<int*>{staged});
    assert(iter.base() == staged);
    assert(*iter == 11);
    assert(iter[3] == 41);
  }

  {
    using Iter = cuda::transform_iterator<PlusOne, const int*>;
    test_trait<Iter, true>();
    test_unwrapped<Iter, const int*>();
    static_assert(cuda::__iter_can_unwrap<Iter>);
    const int* input = buffer;
    Iter iter{input, PlusOne{}};
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter)) == buffer);

    assert(*iter == 2);
    cuda::__rebind_iterator_adaptor(iter, staged);
    assert(iter.base() == staged);
    assert(*iter == 11);
  }

  {
    // operator-> makes to_address well formed, but without pointer_traits::to_address the iterator is not storage we
    // can rebuild, so it is kept as it is
    using Leaf = contiguous_iterator<int*>;
    using Iter = cuda::transform_iterator<PlusOne, Leaf>;
    test_trait<Leaf, false>();
    test_trait<Iter, false>();
    test_unwrapped<Leaf>();
    test_unwrapped<Iter>();
    static_assert(!cuda::__iter_can_rebind<Leaf, cuda::std::tuple<int*>>);
    static_assert(!cuda::__iter_can_unwrap<Iter>);
    Iter iter{Leaf{buffer}, PlusOne{}};
    assert(*iter == 2);
  }

  {
    using Iter = cuda::transform_iterator<PlusOne, cuda::std::span<int>::iterator>;
    test_unwrapped<Iter, int*>();
    static_assert(cuda::__iter_can_unwrap<Iter>);
    Iter iter{cuda::std::span<int>{buffer}.begin(), PlusOne{}};
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter)) == buffer);

    cuda::__rebind_iterator_adaptor(iter, staged);
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter)) == staged);
    assert(*iter == 11);
  }

  {
    // Bounded iterators move their bounds along with the pointer
    auto iter = cuda::std::__make_bounded_iter(buffer + 1, buffer, buffer + 4);
    test_unwrapped<decltype(iter), int*>();
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter)) == buffer + 1);
    cuda::__rebind_iterator_adaptor(iter, staged + 1);
    assert(*iter == 20);
    assert(iter[2] == 40);
    assert(iter[-1] == 10);
  }

  {
    using Inner = cuda::transform_iterator<PlusOne, int*>;
    using Outer = cuda::transform_iterator<TimesTwo, Inner>;
    test_trait<Outer, true>();
    test_unwrapped<Outer, int*>();
    static_assert(
      cuda::__is_contiguous_iterator_or_adaptor_v<Outer> == cuda::__is_contiguous_iterator_or_adaptor_v<Inner>);

    Outer iter{Inner{buffer, PlusOne{}}, TimesTwo{}};
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter)) == buffer);
    assert(*iter == 4);

    iter.__rebind(cuda::std::tuple<int*>{staged});
    assert(iter.base().base() == staged);
    assert(*iter == 22);
  }

  {
    using Inner  = cuda::transform_iterator<PlusOne, contiguous_iterator<int*>>;
    using Middle = cuda::transform_iterator<TimesTwo, Inner>;
    using Outer  = cuda::transform_iterator<PlusOne, Middle>;
    test_trait<Outer, false>();
    test_unwrapped<Outer>();
    static_assert(!cuda::__iter_can_unwrap<Middle>);
    static_assert(!cuda::__iter_can_unwrap<Outer>);

    Outer iter{Middle{Inner{contiguous_iterator<int*>{buffer}, PlusOne{}}, TimesTwo{}}, PlusOne{}};
    assert(*iter == 5);
  }

  {
    // Nested adaptors only unwrap into the contiguous storage they hold
    using OverCounting =
      cuda::transform_iterator<TimesTwo, cuda::transform_iterator<PlusOne, cuda::counting_iterator<int>>>;
    using OverReverse =
      cuda::transform_iterator<TimesTwo, cuda::transform_iterator<PlusOne, cuda::std::reverse_iterator<int*>>>;
    test_unwrapped<OverCounting>();
    test_unwrapped<OverReverse>();
    static_assert(!cuda::__iter_can_unwrap<OverCounting>);
    static_assert(!cuda::__iter_can_unwrap<OverReverse>);

    // The storage is described by the innermost pointer, not by the value type of a nested adaptor
    using OverNarrow = cuda::transform_iterator<PlusOne, cuda::transform_iterator<Narrow, int*>>;
    static_assert(cuda::__iter_can_unwrap<OverNarrow>);
    test_unwrapped<OverNarrow, int*>();
  }

  {
    using Iter = addressable_iterator;
    test_trait<Iter, true>();
    test_unwrapped<Iter, int*>();
    Iter iter{buffer + 2};
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter)) == buffer + 2);

    using Transformed = cuda::transform_iterator<PlusOne, Iter>;
    test_trait<Transformed, true>();
    static_assert(cuda::__iter_can_unwrap<Transformed>);
    Transformed transformed{iter, PlusOne{}};
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(transformed)) == buffer + 2);
    assert(*transformed == 4);

    cuda::__rebind_iterator_adaptor(transformed, staged);
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(transformed)) == staged);
    assert(*transformed == 11);
  }

  {
    using Bad = cuda::transform_iterator<PlusOne, cuda::counting_iterator<int>>;
    test_trait<Bad, false>();
    test_trait<cuda::transform_iterator<TimesTwo, Bad>, false>();
    test_trait<cuda::transform_iterator<PlusOne, random_access_iterator<int*>>, false>();
    // A reverse iterator holds a pointer, but does not traverse the storage forward
    test_trait<cuda::transform_iterator<PlusOne, cuda::std::reverse_iterator<int*>>, false>();
    static_assert(!cuda::__iter_can_unwrap<cuda::transform_iterator<PlusOne, cuda::std::reverse_iterator<int*>>>);

    test_unwrapped<Bad>();
    static_assert(!cuda::__iter_can_unwrap<Bad>);
    Bad iter{cuda::counting_iterator<int>{5}, PlusOne{}};
    cuda::__rebind_iterator_adaptor(iter, cuda::std::tuple<>{});
    assert(*iter == 6);
  }

  {
    using Iter = cuda::transform_iterator<Narrow, int*>;
    test_trait<Iter, true>();
    test_unwrapped<Iter, int*>();
    static_assert(cuda::__iter_can_unwrap<Iter>);
  }

  {
    // Output adaptors are not contiguous adaptors, but can be rebuilt over other storage to write to
    using Iter = cuda::transform_output_iterator<Narrow, char*>;
    test_trait<Iter, false>();
    test_unwrapped<Iter, char*>();
    static_assert(cuda::__iter_can_unwrap<Iter>);

    char output[2]        = {};
    char staged_output[2] = {};
    Iter iter{output, Narrow{}};
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter)) == output);
    cuda::__rebind_iterator_adaptor(iter, staged_output);
    *iter = 65;
    assert(output[0] == 0);
    assert(staged_output[0] == 'A');
  }

  {
    using Iter = cuda::transform_input_output_iterator<PlusOne, PlusOne, int*>;
    test_trait<Iter, false>();
    test_unwrapped<Iter, int*>();
    static_assert(cuda::__iter_can_unwrap<Iter>);

    Iter iter{buffer, PlusOne{}, PlusOne{}};
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter)) == buffer);
    assert(*iter == 2);
    cuda::__rebind_iterator_adaptor(iter, staged);
    assert(*iter == 11);
  }

  {
    using Inner = cuda::transform_input_output_iterator<PlusOne, PlusOne, int*>;
    using Outer = cuda::transform_input_output_iterator<TimesTwo, PlusOne, Inner>;
    test_trait<Outer, false>();
    test_unwrapped<Outer, int*>();
    static_assert(cuda::__iter_can_unwrap<Outer>);

    Outer iter{Inner{buffer, PlusOne{}, PlusOne{}}, TimesTwo{}, PlusOne{}};
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter)) == buffer);
    assert(*iter == 4);
  }

  {
    using Iter = cuda::transform_input_output_iterator<PlusOne, PlusOne, addressable_iterator>;
    test_trait<Iter, false>();
    test_unwrapped<Iter, int*>();
    static_assert(cuda::__iter_can_unwrap<Iter>);
  }

  {
    using Bad = cuda::transform_input_output_iterator<PlusOne, PlusOne, cuda::counting_iterator<int>>;
    test_trait<Bad, false>();
    test_trait<cuda::transform_input_output_iterator<TimesTwo, PlusOne, Bad>, false>();
    test_unwrapped<Bad>();

    Bad iter{cuda::counting_iterator<int>{5}, PlusOne{}, PlusOne{}};
    assert(*iter == 6);
  }

  {
    // Zip iterators unwrap into the raw pointers of all their iterators, in depth-first order
    using Inner = cuda::zip_iterator<const int*, int*>;
    using Iter  = cuda::zip_iterator<cuda::transform_iterator<PlusOne, int*>, cuda::counting_iterator<int>, Inner>;
    test_unwrapped<Iter, int*, const int*, int*>();
    static_assert(cuda::__iter_can_unwrap<Iter>);

    Iter iter{cuda::transform_iterator<PlusOne, int*>{buffer, PlusOne{}},
              cuda::counting_iterator<int>{7},
              Inner{buffer, staged}};
    const auto ptrs = cuda::__unwrap_iterator_adaptor(iter + 1);
    assert(cuda::std::get<0>(ptrs) == buffer + 1);
    assert(cuda::std::get<1>(ptrs) == buffer + 1);
    assert(cuda::std::get<2>(ptrs) == staged + 1);

    cuda::__rebind_iterator_adaptor(iter, cuda::std::tuple<int*, int*, int*>{staged, staged, buffer});
    assert(cuda::std::get<0>(*iter) == 11);
    assert(cuda::std::get<1>(*iter) == 7);
    assert(cuda::std::get<0>(cuda::std::get<2>(*iter)) == 10);
    assert(cuda::std::get<1>(cuda::std::get<2>(*iter)) == 1);

    // Zip iterators without contiguous storage are kept as they are
    using Opaque = cuda::zip_iterator<cuda::counting_iterator<int>, cuda::constant_iterator<int>>;
    test_unwrapped<Opaque>();
    static_assert(!cuda::__iter_can_unwrap<Opaque>);
  }

  {
    using Iter = cuda::zip_transform_iterator<Plus, int*, cuda::counting_iterator<int>>;
    test_unwrapped<Iter, int*>();
    static_assert(cuda::__iter_can_unwrap<Iter>);

    Iter iter{Plus{}, buffer, cuda::counting_iterator<int>{100}};
    assert(*iter == 101);
    cuda::__rebind_iterator_adaptor(iter, staged);
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter)) == staged);
    assert(*iter == 110);
    assert(iter[1] == 121);
  }

  {
    // Only the index iterator of a permutation iterator is unwrapped, the permuted iterator is accessed randomly
    int indices[4]       = {3, 2, 1, 0};
    int other_indices[4] = {0, 1, 2, 3};
    using Iter           = cuda::permutation_iterator<int*, int*>;
    test_unwrapped<Iter, int*>();
    static_assert(cuda::__iter_can_unwrap<Iter>);

    Iter iter{buffer, indices};
    assert(cuda::std::get<0>(cuda::__unwrap_iterator_adaptor(iter)) == indices);
    assert(*iter == 4);
    cuda::__rebind_iterator_adaptor(iter, other_indices);
    assert(iter.base() == buffer);
    assert(*iter == 1);
    assert(iter[3] == 4);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
