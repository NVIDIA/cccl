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

// <memory>

// struct allocator_arg_t { explicit allocator_arg_t() = default; };
// const allocator_arg_t allocator_arg = allocator_arg_t();

// allocator_arg must be usable by reference in device code, for example when it is perfectly forwarded

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

template <class T>
TEST_FUNC void test_forwarding_reference(T&&)
{
  static_assert(cuda::std::is_same_v<T, const cuda::std::allocator_arg_t&>);
}

TEST_FUNC void test_const_reference(const cuda::std::allocator_arg_t&) {}

TEST_FUNC void test()
{
  test_forwarding_reference(cuda::std::allocator_arg);
  test_const_reference(cuda::std::allocator_arg);

  using tuple = cuda::std::tuple<int>;
  cuda::std::optional<tuple> opt(cuda::std::in_place, cuda::std::allocator_arg, cuda::std::allocator<int>{}, 1);
  assert(cuda::std::get<0>(*opt) == 1);
  opt.emplace(cuda::std::allocator_arg, cuda::std::allocator<int>{}, 2);
  assert(cuda::std::get<0>(*opt) == 2);
}

int main(int, char**)
{
  test();
  return 0;
}
