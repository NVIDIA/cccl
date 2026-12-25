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
// Taking the address of a function is unsupported in tile code.

#include <cuda/std/cassert>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/std/version>

#include "test_macros.h"

static_assert(__cccl_lib_not_fn >= 202306L);

TEST_HOST_DEVICE_FUNC constexpr bool positive(int&& value) noexcept
{
  return value > 0;
}

struct predicate
{
  bool value;

  TEST_HOST_DEVICE_FUNC constexpr bool get() const
  {
    return value;
  }
};

TEST_HOST_DEVICE_FUNC constexpr bool test()
{
  static_assert(noexcept(cuda::std::not_fn<positive>()));
  auto non_positive = cuda::std::not_fn<positive>();
  static_assert(noexcept(non_positive(0)));
  static_assert(!cuda::std::is_invocable_v<decltype(non_positive), int&>);
  assert(non_positive(0));
  assert(!non_positive(1));

  auto negate = cuda::std::not_fn<&predicate::get>();
  static_assert(!noexcept(negate(predicate{false})));
  assert(negate(predicate{false}));
  assert(!cuda::std::not_fn<&predicate::value>()(predicate{true}));
  return true;
}

int main(int, char**)
{
  static_assert(test());
  test();
  return 0;
}
