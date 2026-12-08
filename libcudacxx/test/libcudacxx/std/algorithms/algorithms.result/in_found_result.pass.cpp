//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

// template <class I>
// struct in_found_result;

#include <cuda/std/algorithm>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "MoveOnly.h"

#if !TEST_CUDA_COMPILER(NVCC, <, 12, 9) || TEST_STD_VER == 2017 // nvbug4460443
struct A
{
  TEST_FUNC explicit A(int);
};
// no implicit conversion
static_assert(
  !cuda::std::is_constructible_v<cuda::std::ranges::in_found_result<A>, cuda::std::ranges::in_found_result<int>>);
#endif // !TEST_CUDA_COMPILER(NVCC, <, 12, 9) || TEST_STD_VER == 2017

struct B
{
  TEST_FUNC B(const int&);
  TEST_FUNC B(int&&);
};
// implicit conversion
static_assert(
  cuda::std::is_constructible_v<cuda::std::ranges::in_found_result<B>, cuda::std::ranges::in_found_result<int>>);
static_assert(
  cuda::std::is_constructible_v<cuda::std::ranges::in_found_result<B>, cuda::std::ranges::in_found_result<int>&>);
static_assert(
  cuda::std::is_constructible_v<cuda::std::ranges::in_found_result<B>, const cuda::std::ranges::in_found_result<int>>);
static_assert(
  cuda::std::is_constructible_v<cuda::std::ranges::in_found_result<B>, const cuda::std::ranges::in_found_result<int>&>);

#if !TEST_CUDA_COMPILER(NVCC, <, 12, 9) || TEST_STD_VER == 2017 // nvbug4460443
struct C
{
  TEST_FUNC C(int&);
};
static_assert(
  !cuda::std::is_constructible_v<cuda::std::ranges::in_found_result<C>, cuda::std::ranges::in_found_result<int>&>);
#endif // !TEST_CUDA_COMPILER(NVCC, <, 12, 9) || TEST_STD_VER == 2017

// has to be convertible via const&
static_assert(
  cuda::std::is_convertible_v<cuda::std::ranges::in_found_result<int>&, cuda::std::ranges::in_found_result<long>>);
static_assert(
  cuda::std::is_convertible_v<const cuda::std::ranges::in_found_result<int>&, cuda::std::ranges::in_found_result<long>>);
static_assert(
  cuda::std::is_convertible_v<cuda::std::ranges::in_found_result<int>&&, cuda::std::ranges::in_found_result<long>>);
static_assert(cuda::std::is_convertible_v<const cuda::std::ranges::in_found_result<int>&&,
                                          cuda::std::ranges::in_found_result<long>>);

// should be move constructible
static_assert(cuda::std::is_move_constructible_v<cuda::std::ranges::in_found_result<MoveOnly>>);

// should not be copy constructible
static_assert(!cuda::std::is_copy_constructible_v<cuda::std::ranges::in_found_result<MoveOnly>>);

struct NotConvertible
{};
// conversions should not work if there is no conversion
static_assert(!cuda::std::is_convertible_v<cuda::std::ranges::in_found_result<NotConvertible>,
                                           cuda::std::ranges::in_found_result<int>>);

static_assert(cuda::std::is_same_v<decltype(cuda::std::ranges::in_found_result<int>::in), int>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::ranges::in_found_result<int>::found), bool>);

template <class T>
struct ConvertibleFrom
{
  TEST_FUNC constexpr ConvertibleFrom(T c)
      : content{c}
  {}
  T content;
};

TEST_FUNC constexpr bool test()
{
  {
    cuda::std::ranges::in_found_result<double> res{10, true};
    assert(res.in == 10);
    assert(res.found == true);
    cuda::std::ranges::in_found_result<ConvertibleFrom<int>> res2 = res;
    assert(res2.in.content == 10);
    assert(res2.found == true);
  }
  {
    cuda::std::ranges::in_found_result<MoveOnly> res{MoveOnly{}, false};
    assert(res.in.get() == 1);
    assert(!res.found);
    auto res2 = cuda::std::move(res);
    assert(res2.in.get() == 1);
    assert(!res2.found);
    assert(res.in.get() == 0);
    assert(!res.found);
  }
  {
    auto [in, found] = cuda::std::ranges::in_found_result<int>{2, false};
    assert(in == 2);
    assert(!found);
  }
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
