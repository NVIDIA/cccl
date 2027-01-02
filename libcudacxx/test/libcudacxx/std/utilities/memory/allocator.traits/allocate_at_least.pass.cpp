//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <memory>

// template <class Alloc>
// struct allocator_traits
// {
//     static constexpr allocation_result<pointer, size_type> allocate_at_least(allocator_type& a, size_type n);
//     ...
// };

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>

#include "test_macros.h"

using AllocResult = cuda::std::allocation_result<int>;
static_assert(cuda::std::same_as<decltype(AllocResult::count), cuda::std::size_t>);

template <class T>
struct fancy_ptr
{
  using element_type    = T;
  using difference_type = cuda::std::ptrdiff_t;
  template <class U>
  using rebind = fancy_ptr<U>;

  T* ptr;
};

template <class SizeType>
struct no_allocate_at_least
{
  using value_type = int;
  using pointer    = fancy_ptr<int>;
  using size_type  = SizeType;

  int t;
  SizeType requested;

  TEST_FUNC constexpr pointer allocate(SizeType n)
  {
    requested = n;
    return {&t};
  }
};

template <class SizeType>
struct has_allocate_at_least : no_allocate_at_least<SizeType>
{
  int t2;

  TEST_FUNC constexpr cuda::std::allocation_result<fancy_ptr<int>, SizeType> allocate_at_least(SizeType n)
  {
    this->requested = n;
    return {{&t2}, static_cast<SizeType>(n + 1)};
  }
};

template <class SizeType>
TEST_FUNC constexpr bool test()
{
  {
    no_allocate_at_least<SizeType> alloc{};
    decltype(auto) ret = cuda::std::allocator_traits<decltype(alloc)>::allocate_at_least(alloc, 3);
    static_assert(cuda::std::same_as<cuda::std::allocation_result<fancy_ptr<int>, SizeType>, decltype(ret)>);
    assert(alloc.requested == 3);
    assert(ret.count == 3);
    assert(ret.ptr.ptr == &alloc.t);
  }
  {
    has_allocate_at_least<SizeType> alloc{};
    decltype(auto) ret = cuda::std::allocator_traits<decltype(alloc)>::allocate_at_least(alloc, 3);
    static_assert(cuda::std::same_as<cuda::std::allocation_result<fancy_ptr<int>, SizeType>, decltype(ret)>);
    static_assert(!noexcept(cuda::std::allocator_traits<decltype(alloc)>::allocate_at_least(alloc, 3)));
    assert(alloc.requested == 3);
    assert(ret.count == 4);
    assert(ret.ptr.ptr == &alloc.t2);
  }
  return true;
}

int main(int, char**)
{
  test<cuda::std::size_t>();
  test<unsigned short>();
  static_assert(test<cuda::std::size_t>());
  static_assert(test<unsigned short>());
  return 0;
}
