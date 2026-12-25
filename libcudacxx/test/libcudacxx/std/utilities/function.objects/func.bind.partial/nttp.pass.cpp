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
#include <cuda/std/utility>
#include <cuda/std/version>

#include "test_macros.h"

static_assert(__cccl_lib_bind_front >= 202306L);
static_assert(__cccl_lib_bind_back >= 202306L);

TEST_HOST_DEVICE_FUNC constexpr int digits(int a, int b, int c) noexcept
{
  return 100 * a + 10 * b + c;
}

struct number
{
  int value;

  TEST_HOST_DEVICE_FUNC constexpr int add(int&& n) const
  {
    return value + n;
  }
};

struct move_only
{
  int value;

  TEST_HOST_DEVICE_FUNC constexpr explicit move_only(int n)
      : value(n)
  {}
  move_only(const move_only&)                            = delete;
  TEST_HOST_DEVICE_FUNC constexpr move_only(move_only&&) = default;
};

TEST_HOST_DEVICE_FUNC constexpr int consume(move_only arg) noexcept
{
  return arg.value;
}

struct throwing_copy
{
  TEST_HOST_DEVICE_FUNC throwing_copy(const throwing_copy&) noexcept(false);
};

struct accepts_anything
{
  bool converted = false;

  TEST_HOST_DEVICE_FUNC constexpr accepts_anything() = default;

  template <class T>
  TEST_HOST_DEVICE_FUNC constexpr accepts_anything(T&&)
      : converted(true)
  {}
};

#if TEST_HAS_CLASS_NTTP
struct offset
{
  int value;

  TEST_HOST_DEVICE_FUNC constexpr int operator()(int n) const& noexcept
  {
    return value + n;
  }

  int operator()(int) const&& = delete;
};
#endif // TEST_HAS_CLASS_NTTP

TEST_HOST_DEVICE_FUNC constexpr bool test()
{
  assert(cuda::std::bind_front<digits>()(1, 2, 3) == 123);
  assert(cuda::std::bind_back<digits>()(1, 2, 3) == 123);
  assert(cuda::std::bind_front<digits>(1, 2)(3) == 123);
  assert(cuda::std::bind_back<digits>(2, 3)(1) == 123);
  assert(cuda::std::bind_front<digits>(1, 2, 3)() == 123);
  assert(cuda::std::bind_back<digits>(1, 2, 3)() == 123);
  assert(cuda::std::bind_back(digits, 2, 3)(1) == 123);

  // Construct the argument from the original object, even if it can also be constructed from a tuple.
  assert(!cuda::std::bind_back<&accepts_anything::converted>(accepts_anything{})());
  assert(!cuda::std::bind_back(&accepts_anything::converted, accepts_anything{})());

  int n      = 2;
  auto front = cuda::std::bind_front<digits>(n);
  auto back  = cuda::std::bind_back<digits>(n);
  n          = 4;
  assert(front(3, n) == 234);
  assert(back(n, 3) == 432);
  static_assert(noexcept(cuda::std::bind_front<digits>(1)));
  static_assert(noexcept(cuda::std::bind_back<digits>(1)));
  static_assert(noexcept(front(1, 2)));
  static_assert(noexcept(back(1, 2)));
  static_assert(!cuda::std::is_invocable_v<decltype(front), int>);
  static_assert(!cuda::std::is_invocable_v<decltype(back), int>);
  static_assert(!noexcept(cuda::std::bind_front<digits>(cuda::std::declval<throwing_copy&>())));
  static_assert(!noexcept(cuda::std::bind_back<digits>(cuda::std::declval<throwing_copy&>())));

  // The member function takes its argument by rvalue reference.
  auto member_front = cuda::std::bind_front<&number::add>(number{5});
  auto member_back  = cuda::std::bind_back<&number::add>(6);
  static_assert(!noexcept(member_front(6)));
  static_assert(!cuda::std::is_invocable_v<decltype(member_front), int&>);
  static_assert(!cuda::std::is_invocable_v<decltype(member_back)&, number>);
  assert(member_front(6) == 11);
  assert(cuda::std::move(member_back)(number{5}) == 11);

  // A bound object follows the cv-qualification and value category of its wrapper.
  auto data = cuda::std::bind_front<&number::value>(number{7});
  static_assert(cuda::std::is_same_v<decltype(data()), int&>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::as_const(data)()), const int&>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::move(data)()), int&&>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::move(cuda::std::as_const(data))()), const int&&>);
  data() = 8;
  assert(data() == 8);

  auto take_front = cuda::std::bind_front<consume>(move_only{9});
  auto take_back  = cuda::std::bind_back<consume>(move_only{10});
  static_assert(!cuda::std::is_invocable_v<decltype(take_front)&>);
  static_assert(!cuda::std::is_invocable_v<decltype(take_back)&>);
  assert(cuda::std::move(take_front)() == 9);
  assert(cuda::std::move(take_back)() == 10);

#if TEST_HAS_CLASS_NTTP
  assert(cuda::std::bind_front<offset{1}>(2)() == 3);
  assert(cuda::std::bind_back<offset{2}>(3)() == 5);
#endif // TEST_HAS_CLASS_NTTP

  return true;
}

int main(int, char**)
{
  static_assert(test());
  test();
  return 0;
}
