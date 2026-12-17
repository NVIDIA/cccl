//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef TEST_FROM_CHARS_H
#define TEST_FROM_CHARS_H

#include <cuda/std/cassert>
#include <cuda/std/charconv>
#include <cuda/std/type_traits>

#include "test_macros.h"

using errc = decltype(cuda::std::from_chars_result::ec);

// Keep a single copy of the parser in device code for all the input variations.
template <class T>
TEST_HOST_DEVICE_FUNC _CCCL_NOINLINE constexpr void check_from_chars(
  const char* first, const char* last, int base, const char* expected_ptr, errc expected_ec, T expected_value = {})
{
  constexpr auto initial_value = static_cast<T>(-23);
  T value                      = initial_value;
  static_assert(
    cuda::std::is_same_v<decltype(cuda::std::from_chars(first, last, value, base)), cuda::std::from_chars_result>);
  static_assert(noexcept(cuda::std::from_chars(first, last, value, base)));

  const auto result = cuda::std::from_chars(first, last, value, base);
  assert(result.ptr == expected_ptr);
  assert(result.ec == expected_ec);
  assert(value == (expected_ec == errc{} ? expected_value : initial_value));
}

template <class T>
TEST_HOST_DEVICE_FUNC constexpr void test_input(char* first, char* last, int base, errc ec, T value)
{
  // Test the original string and a trailing invalid character.
  check_from_chars(first, last, base, last, ec, value);
  *last = ':';
  check_from_chars(first, last + 1, base, last, ec, value);

  // Invalid leading characters must leave both the input pointer and the value unchanged.
  constexpr char prefixes[] = {':', ' ', '+', '-'};
  for (const char prefix : prefixes)
  {
    if (prefix != '-' || cuda::std::is_unsigned_v<T>)
    {
      first[-1] = prefix;
      check_from_chars<T>(first - 1, last, base, first - 1, errc::invalid_argument);
    }
  }
}

template <class T, class TestItem>
TEST_HOST_DEVICE_FUNC constexpr void test_from_chars(const TestItem& item, int base, bool overflow = false)
{
  const auto value = static_cast<T>(item.val);
  const auto ec    = overflow ? errc::result_out_of_range : errc{};
  const char* str  = cuda::std::is_signed_v<T> ? item.str_signed : item.str_unsigned;

  // Copy once, leaving room for a prefix and a suffix.
  char buffer[150]{};
  char* first = buffer + 1;
  char* last  = first;
  while (*str != '\0')
  {
    *last++ = *str++;
  }
  test_input(first, last, base, ec, value);

  if (base > 10)
  {
    for (char* p = first; p != last; ++p)
    {
      if (*p >= 'a' && *p <= 'z')
      {
        *p -= 'a' - 'A';
      }
    }
    test_input(first, last, base, ec, value);
  }
}

#endif // TEST_FROM_CHARS_H
