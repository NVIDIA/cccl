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
// Tile code does not support function pointers.

#include <cuda/std/cassert>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

using cuda::std::move_only_function;
static_assert(__cccl_lib_move_only_function == 202110L);

struct qualified
{
  TEST_HOST_DEVICE_FUNC int operator()() & noexcept
  {
    return 1;
  }
  TEST_HOST_DEVICE_FUNC int operator()() const& noexcept
  {
    return 2;
  }
  TEST_HOST_DEVICE_FUNC int operator()() && noexcept
  {
    return 3;
  }
  TEST_HOST_DEVICE_FUNC int operator()() const&& noexcept
  {
    return 4;
  }
};

struct lvalue_only
{
  TEST_HOST_DEVICE_FUNC int operator()() & noexcept
  {
    return 1;
  }
};

struct rvalue_only
{
  TEST_HOST_DEVICE_FUNC int operator()() && noexcept
  {
    return 1;
  }
};

struct throwing
{
  TEST_HOST_DEVICE_FUNC int operator()() const
  {
    return 1;
  }
};

struct throwing_conversion
{
  TEST_HOST_DEVICE_FUNC operator int() const
  {
    return 1;
  }
};

struct converts
{
  TEST_HOST_DEVICE_FUNC throwing_conversion operator()() const noexcept
  {
    return {};
  }
};

using function = move_only_function<int()>;
static_assert(cuda::std::is_same_v<function::result_type, int>);
static_assert(cuda::std::is_nothrow_default_constructible_v<function>);
static_assert(cuda::std::is_nothrow_move_constructible_v<function>);
static_assert(cuda::std::is_nothrow_move_assignable_v<function>);
static_assert(!cuda::std::is_copy_constructible_v<function>);
static_assert(!cuda::std::is_copy_assignable_v<function>);
static_assert(!cuda::std::is_invocable_v<const function&>);
static_assert(!cuda::std::is_constructible_v<function, int>);
static_assert(!cuda::std::is_constructible_v<function, lvalue_only>);
static_assert(!cuda::std::is_constructible_v<function, rvalue_only>);
static_assert(cuda::std::is_constructible_v<move_only_function<int() &>, lvalue_only>);
static_assert(cuda::std::is_constructible_v<move_only_function<int() &&>, rvalue_only>);
static_assert(!cuda::std::is_constructible_v<move_only_function<int() const>, lvalue_only>);
static_assert(!cuda::std::is_constructible_v<move_only_function<int() noexcept>, throwing>);
static_assert(!cuda::std::is_constructible_v<move_only_function<int() noexcept>, converts>);
static_assert(cuda::std::is_constructible_v<move_only_function<void() noexcept>, converts>);
static_assert(!cuda::std::is_invocable_v<move_only_function<int() &>&&>);
static_assert(!cuda::std::is_invocable_v<move_only_function<int() &&>&>);
static_assert(!cuda::std::is_invocable_v<move_only_function<int() const&&>&>);
static_assert(!cuda::std::is_constructible_v<function, cuda::std::in_place_type_t<qualified>, int>);
static_assert(!cuda::std::is_convertible_v<cuda::std::in_place_type_t<qualified>, function>);

struct base
{};
struct derived : base
{};

using ref_result = move_only_function<const int&()>;
static_assert(!cuda::std::is_constructible_v<ref_result, qualified>);
static_assert(!cuda::std::is_constructible_v<ref_result, cuda::std::in_place_type_t<qualified>>);
static_assert(!cuda::std::is_assignable_v<ref_result&, qualified>);
static_assert(!cuda::std::is_constructible_v<ref_result, long& (*) ()>);
static_assert(!cuda::std::is_constructible_v<move_only_function<int&&()>, int (*)()>);
static_assert(cuda::std::is_constructible_v<ref_result, int& (*) ()>);
static_assert(cuda::std::is_constructible_v<ref_result, cuda::std::reference_wrapper<int> (*)()>);
static_assert(cuda::std::is_constructible_v<move_only_function<const base&()>, derived& (*) ()>);
static_assert(cuda::std::is_constructible_v<move_only_function<int&&()>, int&& (*) ()>);

template <bool Nothrow>
TEST_HOST_DEVICE_FUNC void test_qualifiers()
{
  move_only_function<int() noexcept(Nothrow)> f = qualified{};
  static_assert(noexcept(f()) == Nothrow);
  assert(f() == 1);
  assert(cuda::std::move(f)() == 1);

  const move_only_function<int() const noexcept(Nothrow)> cf = qualified{};
  static_assert(noexcept(cf()) == Nothrow);
  assert(cf() == 2);
  assert(cuda::std::move(cf)() == 2);

  move_only_function<int() & noexcept(Nothrow)> l              = qualified{};
  const move_only_function<int() const & noexcept(Nothrow)> cl = qualified{};
  assert(l() == 1);
  assert(cl() == 2);

  move_only_function<int() && noexcept(Nothrow)> r              = qualified{};
  const move_only_function<int() const && noexcept(Nothrow)> cr = qualified{};
  assert(cuda::std::move(r)() == 3);
  assert(cuda::std::move(cr)() == 4);
}

int main(int, char**)
{
  test_qualifiers<false>();
  test_qualifiers<true>();
  return 0;
}
