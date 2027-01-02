//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/functional>
#include <cuda/std/cassert>

#include "test_macros.h"

/***********************************************************************************************************************
 * Custom type and operator definitions
 **********************************************************************************************************************/

struct MyInt
{
  int value;
};

struct CommutativeAssociative
{};

struct PseudoAssociative
{};

struct NonCommutative
{};

/***********************************************************************************************************************
 * User specializations of operator properties
 **********************************************************************************************************************/

template <>
inline constexpr bool cuda::is_associative_v<CommutativeAssociative, MyInt> = true;

template <>
inline constexpr bool cuda::is_associative_v<NonCommutative, MyInt> = false;

template <>
inline constexpr bool cuda::is_pseudo_associative_v<PseudoAssociative, MyInt> = true;

template <>
inline constexpr bool cuda::is_commutative_v<CommutativeAssociative, MyInt> = true;

template <>
TEST_FUNC constexpr auto cuda::identity_element<CommutativeAssociative, MyInt>() noexcept
{
  return MyInt{3};
}

template <>
TEST_FUNC constexpr auto cuda::absorbing_element<CommutativeAssociative, MyInt>() noexcept
{
  return MyInt{4};
}

/***********************************************************************************************************************
 * Test dispatch
 **********************************************************************************************************************/

TEST_FUNC constexpr bool test()
{
  static_assert(cuda::is_associative_v<CommutativeAssociative, MyInt>);
  static_assert(!cuda::is_associative_v<NonCommutative, MyInt>);

  static_assert(cuda::is_pseudo_associative_v<PseudoAssociative, MyInt>);
  static_assert(!cuda::is_associative_v<PseudoAssociative, MyInt>);
  static_assert(!cuda::is_pseudo_associative_v<PseudoAssociative, float>);
  static_assert(!cuda::is_pseudo_associative_v<cuda::std::plus<>, MyInt>);

  static_assert(cuda::is_commutative_v<CommutativeAssociative, MyInt>);
  static_assert(!cuda::is_commutative_v<CommutativeAssociative, int>);
  static_assert(!cuda::is_commutative_v<cuda::std::plus<>, MyInt>);

  static_assert(cuda::has_identity_element_v<CommutativeAssociative, MyInt>);
  static_assert(cuda::has_absorbing_element_v<CommutativeAssociative, MyInt>);
  assert((cuda::identity_element<CommutativeAssociative, MyInt>().value == 3)); // NOLINT(misc-static-assert)
  assert((cuda::absorbing_element<CommutativeAssociative, MyInt>().value == 4)); // NOLINT(misc-static-assert)
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
