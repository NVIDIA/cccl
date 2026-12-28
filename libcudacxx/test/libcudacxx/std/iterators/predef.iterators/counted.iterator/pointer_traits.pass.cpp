//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// counted_iterator
//
// Before C++20, to_address needs a specialization of cuda::std::pointer_traits for a counted_iterator over a
// contiguous iterator, and std::pointer_traits has to agree with it

#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/memory>
#include <cuda/std/type_traits>

#if _CCCL_HAS_HOST_STD_LIB()
#  include <memory>
#endif // _CCCL_HAS_HOST_STD_LIB()

#include "test_iterators.h"
#include "test_macros.h"

#if TEST_STD_VER <= 2017 && _CCCL_HAS_HOST_STD_LIB()
template <class Iter>
_CCCL_CONCEPT HostToAddressEnabled =
  _CCCL_REQUIRES_EXPR((Iter), const Iter& iter)(unused(std::pointer_traits<Iter>::to_address(iter)));

static_assert(HostToAddressEnabled<cuda::std::counted_iterator<int*>>);
static_assert(HostToAddressEnabled<cuda::std::counted_iterator<contiguous_iterator<int*>>>);
// std::pointer_traits cannot be constrained, so it is specialized for noncontiguous iterators too
static_assert(!HostToAddressEnabled<cuda::std::counted_iterator<random_access_iterator<int*>>>);
#endif // TEST_STD_VER <= 2017 && _CCCL_HAS_HOST_STD_LIB()

template <class Iter>
TEST_FUNC constexpr bool test()
{
  using CountedIter = cuda::std::counted_iterator<Iter>;

  int buffer[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  CountedIter first(Iter{buffer}, 8);
  CountedIter last(Iter{buffer + 8}, 0);
  assert(cuda::std::to_address(first) == buffer);
  assert(cuda::std::to_address(last) == buffer + 8);

#if TEST_STD_VER <= 2017 && _CCCL_HAS_HOST_STD_LIB()
  using HostPointerTraits = std::pointer_traits<CountedIter>;
  static_assert(cuda::std::is_same_v<typename HostPointerTraits::pointer, CountedIter>);
  static_assert(cuda::std::is_same_v<typename HostPointerTraits::element_type, int>);
  static_assert(cuda::std::is_same_v<typename HostPointerTraits::difference_type, cuda::std::ptrdiff_t>);
  assert(HostPointerTraits::to_address(first) == buffer);
  assert(HostPointerTraits::to_address(last) == buffer + 8);
#endif // TEST_STD_VER <= 2017 && _CCCL_HAS_HOST_STD_LIB()

  return true;
}

int main(int, char**)
{
  test<int*>();
  test<contiguous_iterator<int*>>();
  static_assert(test<int*>());
  static_assert(test<contiguous_iterator<int*>>());

  return 0;
}
