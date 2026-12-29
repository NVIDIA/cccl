//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// Tile code cannot access global device variables.

// <cuda/std/utility>

// The in_place tags must be usable by reference in device code, for example when they are perfectly forwarded

#include <cuda/std/cassert>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/std/variant>

#include "test_macros.h"

template <class Tag, class T>
TEST_FUNC void test_forwarding_reference(T&&)
{
  static_assert(cuda::std::is_same_v<T, const Tag&>);
}

template <class Tag>
TEST_FUNC void test_const_reference(const Tag&)
{}

TEST_FUNC void test()
{
  test_forwarding_reference<cuda::std::in_place_t>(cuda::std::in_place);
  test_const_reference<cuda::std::in_place_t>(cuda::std::in_place);

  test_forwarding_reference<cuda::std::in_place_type_t<int>>(cuda::std::in_place_type<int>);
  test_const_reference<cuda::std::in_place_type_t<int>>(cuda::std::in_place_type<int>);

  test_forwarding_reference<cuda::std::in_place_index_t<1>>(cuda::std::in_place_index<1>);
  test_const_reference<cuda::std::in_place_index_t<1>>(cuda::std::in_place_index<1>);

  test_forwarding_reference<cuda::in_place_from_t>(cuda::in_place_from);
  test_const_reference<cuda::in_place_from_t>(cuda::in_place_from);

  test_forwarding_reference<cuda::in_place_from_type_t<int>>(cuda::in_place_from_type<int>);
  test_const_reference<cuda::in_place_from_type_t<int>>(cuda::in_place_from_type<int>);

  using variant = cuda::std::variant<int, long>;
  cuda::std::optional<variant> opt(cuda::std::in_place, cuda::std::in_place_type<int>, 1);
  assert(cuda::std::get<0>(*opt) == 1);
  opt.emplace(cuda::std::in_place_index<1>, 2);
  assert(cuda::std::get<1>(*opt) == 2);
}

int main(int, char**)
{
  test();
  return 0;
}
