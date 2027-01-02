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
#include <cuda/std/iterator>
#include <cuda/std/memory>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

struct value
{
  int data;
  TEST_FUNC constexpr explicit value(int n = 42)
      : data(n)
  {}
  TEST_FUNC value* operator&() = delete;
};

struct no_default
{
  no_default() = delete;
};

using construct   = decltype(cuda::std::ranges::uninitialized_default_construct);
using construct_n = decltype(cuda::std::ranges::uninitialized_default_construct_n);
static_assert(!cuda::std::is_invocable_v<construct, no_default*, no_default*>);
static_assert(!cuda::std::is_invocable_v<construct_n, no_default*, int>);
static_assert(!cuda::std::is_invocable_v<construct, cpp17_input_iterator<int*>, cpp17_input_iterator<int*>>);
static_assert(!cuda::std::is_invocable_v<construct, int*, int>);
static_assert(!cuda::std::is_invocable_v<construct_n, cuda::std::move_iterator<int*>, int>);
static_assert(cuda::std::is_same_v<cuda::std::invoke_result_t<construct, value (&)[3]>, value*>);
static_assert(cuda::std::is_same_v<cuda::std::invoke_result_t<construct, value[3]>, cuda::std::ranges::dangling>);

TEST_FUNC TEST_CONSTEXPR_CXX20 bool test()
{
  value values[] = {value(1), value(2), value(3)};
  using iter     = forward_iterator<value*>;
  cuda::std::uninitialized_default_construct(iter(values), iter(values + 1));
  assert(values[0].data == 42 && values[1].data == 2);
  assert(cuda::std::uninitialized_default_construct_n(values + 1, 1) == values + 2);
  assert(values[1].data == 42 && values[2].data == 3);
  assert(cuda::std::ranges::uninitialized_default_construct_n(values + 2, -1) == values + 2);
  assert(values[2].data == 3);
  assert(cuda::std::ranges::uninitialized_default_construct_n(iter(values + 2), 1) == iter(values + 3));
  assert(values[2].data == 42);

  values[0].data = 7;
  auto last = cuda::std::ranges::uninitialized_default_construct(iter(values), sentinel_wrapper<iter>(iter(values)));
  assert(last == iter(values) && values[0].data == 7);
  last = cuda::std::ranges::uninitialized_default_construct(iter(values), sentinel_wrapper<iter>(iter(values + 2)));
  assert(last == iter(values + 2) && values[0].data == 42);
  values[2].data = 5;
  assert(cuda::std::ranges::uninitialized_default_construct(values) == values + 3);
  assert(values[2].data == 42);
  return true;
}

#if __cpp_constexpr >= 202406L && __cpp_lib_constexpr_new >= 202406L
// Probe the result only in a constant-expression requirement. Default initialization
// leaves an int indeterminate, whereas value initialization would produce zero.
template <class T, bool Counted>
TEST_FUNC constexpr T after_default_initialization()
{
  T object{};
  auto* first = cuda::std::addressof(object);
  if constexpr (Counted)
  {
    cuda::std::ranges::uninitialized_default_construct_n(first, 1);
  }
  else
  {
    cuda::std::ranges::uninitialized_default_construct(first, first + 1);
  }
  return object;
}

template <class T, bool Counted>
concept has_constant_result =
  requires { typename cuda::std::integral_constant<T, after_default_initialization<T, Counted>()>; };

static_assert(has_constant_result<value, true>);
static_assert(has_constant_result<value, false>);
static_assert(!has_constant_result<int, true>);
static_assert(!has_constant_result<int, false>);
#endif // constexpr placement new

int main(int, char**)
{
  test();
#if __cpp_constexpr >= 202406L && __cpp_lib_constexpr_new >= 202406L
  static_assert(test());
#endif // constexpr placement new
  return 0;
}
