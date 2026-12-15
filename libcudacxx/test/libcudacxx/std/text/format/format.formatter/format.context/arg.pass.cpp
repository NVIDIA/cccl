//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: bit field read/write is unsupported in tile code

// <cuda/std/format>

// basic_format_arg<basic_format_context> arg(size_t id) const;

#include <cuda/std/__format_>
#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/inplace_vector>
#include <cuda/std/iterator>
#include <cuda/std/string_view>
#include <cuda/std/type_traits>

#include "literal.h"
#include "test_macros.h"

template <class Expected>
struct Visitor
{
  template <class T>
  [[nodiscard]] TEST_HOST_DEVICE_FUNC bool operator()([[maybe_unused]] T v) const
  {
    if constexpr (cuda::std::is_same_v<T, Expected>)
    {
      return v == expected;
    }
    else
    {
      return false;
    }
  }
  Expected expected;
};

template <class Context, class T>
TEST_HOST_DEVICE_FUNC bool test_basic_format_arg(cuda::std::basic_format_arg<Context> arg, T expected)
{
  return cuda::std::visit_format_arg(Visitor<T>{expected}, arg);
}

template <class CharT>
TEST_HOST_DEVICE_FUNC void test_arg()
{
  using Container = cuda::std::inplace_vector<CharT, 3>;
  using OutIt     = cuda::std::__back_insert_iterator<Container>;
  using Context   = cuda::std::basic_format_context<OutIt, CharT>;

  auto b = true;
  auto c = TEST_CHARLIT(CharT, 'a');
  auto n = 42;
  auto s = cuda::std::basic_string_view{TEST_STRLIT(CharT, "string")};

  Container container{};

  auto store   = cuda::std::make_format_args<Context>(b, c, n, s);
  auto args    = cuda::std::basic_format_args{store};
  auto context = cuda::std::__fmt_make_format_context(OutIt{container}, args);

  static_assert(cuda::std::is_same_v<cuda::std::basic_format_arg<Context>, decltype(context.arg(cuda::std::size_t{}))>);
  static_assert(noexcept(context.arg(cuda::std::size_t{})));

  assert(args.__size() == 4);

  for (cuda::std::size_t i = 0; i != args.__size(); ++i)
  {
    assert(context.arg(i));
  }

  assert(!context.arg(args.__size()));

  assert(test_basic_format_arg(context.arg(0), b));
  assert(test_basic_format_arg(context.arg(1), c));
  assert(test_basic_format_arg(context.arg(2), n));
  assert(test_basic_format_arg(context.arg(3), s));
}

TEST_HOST_DEVICE_FUNC void test()
{
  test_arg<char>();
#if _CCCL_HAS_WCHAR_T()
  test_arg<wchar_t>();
#endif // _CCCL_HAS_WCHAR_T()
}

int main(int, char**)
{
  test();
  return 0;
}
