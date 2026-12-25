//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/optional>
// [optional.iterators], [optional.ref.iterators]

#include <cuda/std/cassert>
#include <cuda/std/memory>
#include <cuda/std/optional>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "operator_hijacker.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;

static_assert(__cccl_lib_optional_range_support >= 202406L);
static_assert(ranges::view<cuda::std::optional<int>>);
static_assert(ranges::view<cuda::std::optional<int&>>);

template <class T>
TEST_FUNC constexpr void test_iterators()
{
  using Opt = cuda::std::optional<T>;
  using It  = typename Opt::iterator;

  static_assert(ranges::contiguous_range<Opt>);
  static_assert(ranges::contiguous_range<const Opt>);
  static_assert(ranges::sized_range<Opt>);
  static_assert(ranges::common_range<Opt>);
  static_assert(ranges::borrowed_range<Opt> == cuda::std::is_reference_v<T>);
  static_assert(cuda::std::is_same_v<ranges::range_value_t<Opt>, cuda::std::remove_cvref_t<T>>);
  static_assert(cuda::std::is_same_v<ranges::range_reference_t<Opt>, T&>);
  static_assert(cuda::std::is_same_v<ranges::range_reference_t<const Opt>, const T&>);

  cuda::std::remove_reference_t<T> value{};
  Opt opt{value};
  const Opt& copt = opt;
  static_assert(cuda::std::is_same_v<decltype(opt.begin()), It>);
  static_assert(cuda::std::is_same_v<decltype(opt.end()), It>);
  if constexpr (cuda::std::is_reference_v<T>)
  {
    static_assert(cuda::std::is_same_v<decltype(copt.begin()), It>);
    static_assert(cuda::std::is_same_v<decltype(copt.end()), It>);
    assert(ranges::data(copt) == cuda::std::addressof(value));
  }
  else
  {
    static_assert(cuda::std::is_same_v<decltype(copt.begin()), typename Opt::const_iterator>);
    static_assert(cuda::std::is_same_v<decltype(copt.end()), typename Opt::const_iterator>);
    static_assert(cuda::std::is_convertible_v<It, typename Opt::const_iterator>);
  }
  static_assert(noexcept(opt.begin()) && noexcept(opt.end()));
  static_assert(noexcept(copt.begin()) && noexcept(copt.end()));

  assert(opt.begin() + 1 == opt.end());
  assert(copt.begin() + 1 == copt.end());
  assert(ranges::size(opt) == 1);
  assert(cuda::std::addressof(*opt.begin()) == cuda::std::addressof(*opt));
  assert(ranges::data(copt) == cuda::std::addressof(*copt));

  opt.reset();
  assert(opt.begin() == opt.end());
  assert(copt.begin() == copt.end());
  assert(ranges::size(copt) == 0);
}

TEST_FUNC constexpr bool test()
{
  test_iterators<int>();
  test_iterators<const int>();
  test_iterators<int&>();
  test_iterators<const int&>();
  test_iterators<operator_hijacker>();

  cuda::std::optional<int> opt{42};
  for (int& value : opt)
  {
    ++value;
  }
  assert(*opt == 43);

  // A reference optional borrows the object even when the wrapper is temporary.
  int value = 0;
  auto it   = ranges::begin(cuda::std::optional<int&>{value});
  *it       = 42;
  assert(value == 42);
  return true;
}

int main(int, char**)
{
  test();
#ifdef _CCCL_BUILTIN_ADDRESSOF
  static_assert(test());
#endif // _CCCL_BUILTIN_ADDRESSOF
  return 0;
}
