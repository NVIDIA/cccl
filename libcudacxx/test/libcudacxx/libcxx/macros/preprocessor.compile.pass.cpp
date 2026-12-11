//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/version>

#include "test_macros.h"

// The expansions initialize arrays, so that the checks do not depend on the whitespace between the tokens. Every array
// starts with -1, because an expansion may be empty.
#define TEST_ELEMENT(_ELEMENT) , _ELEMENT

template <int Size>
TEST_FUNC constexpr bool is_sequence(const int (&array)[Size], int count, int first, int step)
{
  if (Size != count + 1 || array[0] != -1)
  {
    return false;
  }
  for (int i = 0; i < count; ++i)
  {
    if (array[i + 1] != first + i * step)
    {
      return false;
    }
  }
  return true;
}

template <int Size, int ExpectedSize>
TEST_FUNC constexpr bool is_equal(const int (&array)[Size], const int (&expected)[ExpectedSize])
{
  if (Size != ExpectedSize)
  {
    return false;
  }
  for (int i = 0; i < Size; ++i)
  {
    if (array[i] != expected[i])
    {
      return false;
    }
  }
  return true;
}

// _CCCL_PP_REPEAT and _CCCL_PP_REPEAT_REVERSE
#define TEST_REPEAT(_COUNT)                                                                                   \
  constexpr int _CCCL_PP_CAT(repeat_, _COUNT)[] = {-1 _CCCL_PP_REPEAT(_COUNT, TEST_ELEMENT)};                 \
  static_assert(is_sequence(_CCCL_PP_CAT(repeat_, _COUNT), _COUNT, 0, 1));                                    \
  constexpr int _CCCL_PP_CAT(repeat_reverse_, _COUNT)[] = {-1 _CCCL_PP_REPEAT_REVERSE(_COUNT, TEST_ELEMENT)}; \
  static_assert(is_sequence(_CCCL_PP_CAT(repeat_reverse_, _COUNT), _COUNT, _COUNT - 1, -1));

TEST_REPEAT(0)
TEST_REPEAT(1)
TEST_REPEAT(2)
TEST_REPEAT(8)
TEST_REPEAT(9)
TEST_REPEAT(16)
TEST_REPEAT(32)

// A repeated macro may repeat itself.
#define TEST_NESTED_REPEAT(_COUNT)         _CCCL_PP_REPEAT(_COUNT, TEST_ELEMENT)
#define TEST_NESTED_REPEAT_REVERSE(_COUNT) _CCCL_PP_REPEAT_REVERSE(_COUNT, TEST_ELEMENT)
#define TEST_NESTED_SAME_DIRECTION(_COUNT) _CCCL_PP_REPEAT_REVERSE_NESTED(_COUNT, TEST_ELEMENT)

constexpr int repeat_in_reverse[]          = {-1 _CCCL_PP_REPEAT_REVERSE(4, TEST_NESTED_REPEAT)};
constexpr int repeat_in_reverse_expected[] = {-1, 0, 1, 2, 0, 1, 0};
static_assert(is_equal(repeat_in_reverse, repeat_in_reverse_expected));

constexpr int reverse_in_repeat[]          = {-1 _CCCL_PP_REPEAT(4, TEST_NESTED_REPEAT_REVERSE)};
constexpr int reverse_in_repeat_expected[] = {-1, 0, 1, 0, 2, 1, 0};
static_assert(is_equal(reverse_in_repeat, reverse_in_repeat_expected));

constexpr int reverse_in_reverse[]          = {-1 _CCCL_PP_REPEAT_REVERSE(4, TEST_NESTED_SAME_DIRECTION)};
constexpr int reverse_in_reverse_expected[] = {-1, 2, 1, 0, 1, 0, 0};
static_assert(is_equal(reverse_in_reverse, reverse_in_reverse_expected));

int main(int, char**)
{
  return 0;
}
