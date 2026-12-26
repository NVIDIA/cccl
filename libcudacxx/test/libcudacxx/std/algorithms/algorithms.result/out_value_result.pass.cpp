//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/cassert>
#include <cuda/std/numeric>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "MoveOnly.h"
#include "test_macros.h"

using cuda::std::ranges::out_value_result;

using Result = out_value_result<int*, int>;
static_assert(cuda::std::is_convertible_v<const Result&, out_value_result<const int*, long>>);
static_assert(!cuda::std::is_convertible_v<Result, out_value_result<long*, int>>);
static_assert(!cuda::std::is_convertible_v<Result, out_value_result<int*, int*>>);

using MoveResult = out_value_result<int*, MoveOnly>;
static_assert(!cuda::std::is_convertible_v<const MoveResult&, out_value_result<const int*, MoveOnly>>);
static_assert(cuda::std::is_convertible_v<MoveResult&&, out_value_result<const int*, MoveOnly>>);

TEST_FUNC constexpr bool test()
{
  int i = 0;
  Result r{&i, 42};
  out_value_result<const int*, long> converted = r;
  auto [out, value]                            = converted;
  assert(out == &i && value == 42);

  MoveResult m{&i, MoveOnly{7}};
  out_value_result<const int*, MoveOnly> moved = cuda::std::move(m);
  assert(moved.out == &i && moved.value.get() == 7 && m.value.get() == 0);
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
