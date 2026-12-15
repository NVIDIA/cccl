//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/iterator>
// template <class C> constexpr auto size(const C& c) -> decltype(c.size());         // C++17
// template <class T, size_t N> constexpr size_t size(const T (&array)[N]) noexcept; // C++17

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/inplace_vector>
#include <cuda/std/iterator>
#ifdef _LIBCUDACXX_HAS_LIST
#  include <cuda/std/list>
#endif

#include <cuda/std/cstddef>
#include <cuda/std/initializer_list>
#include <cuda/std/string_view>

#include "test_macros.h"

template <typename C>
TEST_FUNC void test_container(C& c)
{
  //  Can't say noexcept here because the container might not be
  assert(cuda::std::size(c) == c.size());
}

template <typename C>
TEST_FUNC void test_const_container(const C& c)
{
  //  Can't say noexcept here because the container might not be
  assert(cuda::std::size(c) == c.size());
}

template <typename T>
TEST_FUNC void test_const_container(const cuda::std::initializer_list<T>& c)
{
  static_assert(noexcept(cuda::std::size(c))); // our cuda::std::size is conditionally noexcept
  assert(cuda::std::size(c) == c.size());
}

template <typename T>
TEST_FUNC void test_container(cuda::std::initializer_list<T>& c)
{
  static_assert(noexcept(cuda::std::size(c))); // our cuda::std::size is conditionally noexcept
  assert(cuda::std::size(c) == c.size());
}

template <typename T, size_t Sz>
TEST_FUNC void test_const_array(const T (&array)[Sz])
{
  static_assert(noexcept(cuda::std::size(array)));
  assert(cuda::std::size(array) == Sz);
}

int main(int, char**)
{
#if !_CCCL_TILE_COMPILATION() // error: calling a host device function in tile mode
  cuda::std::inplace_vector<int, 3> v;
  v.push_back(1);
  test_container(v);
  test_const_container(v);
#endif // !_CCCL_TILE_COMPILATION()
#ifdef _LIBCUDACXX_HAS_LIST
  cuda::std::list<int> l;
  l.push_back(2);
#endif
  cuda::std::array<int, 1> a;
  a[0]                                = 3;
  cuda::std::initializer_list<int> il = {4};
#ifdef _LIBCUDACXX_HAS_LIST
  test_container(l);
#endif
  test_container(a);
  test_container(il);

#ifdef _LIBCUDACXX_HAS_LIST
  test_const_container(l);
#endif
  test_const_container(a);
  test_const_container(il);

  cuda::std::string_view sv{"ABC"};
  test_container(sv);
  test_const_container(sv);

  constexpr int arrA[]{1, 2, 3};
  test_const_array(arrA);

  return 0;
}
