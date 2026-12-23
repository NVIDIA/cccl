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

#define TEST_LIST_8  1, 2, 3, 4, 5, 6, 7, 8
#define TEST_LIST_16 TEST_LIST_8, 9, 10, 11, 12, 13, 14, 15, 16
#define TEST_LIST_24 TEST_LIST_16, 17, 18, 19, 20, 21, 22, 23, 24
#define TEST_LIST_32 TEST_LIST_24, 25, 26, 27, 28, 29, 30, 31, 32
#define TEST_LIST_40 TEST_LIST_32, 33, 34, 35, 36, 37, 38, 39, 40
#define TEST_LIST_48 TEST_LIST_40, 41, 42, 43, 44, 45, 46, 47, 48
#define TEST_LIST_56 TEST_LIST_48, 49, 50, 51, 52, 53, 54, 55, 56
#define TEST_LIST_64 TEST_LIST_56, 57, 58, 59, 60, 61, 62, 63, 64

// A list that only becomes several arguments when it is expanded once more
#define TEST_SUBLIST   (2, 3, 4)
#define TEST_UNSPLICED _CCCL_PP_EXPAND TEST_SUBLIST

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

TEST_FUNC constexpr bool is_equal(const char* string, const char* expected)
{
  for (; *string == *expected; ++string, ++expected)
  {
    if (*string == '\0')
    {
      return true;
    }
  }
  return false;
}

// Whether the string holds the numbers from 1 to count, separated by underscores
TEST_FUNC constexpr bool is_spliced_sequence(const char* string, int count)
{
  for (int i = 1; i <= count; ++i)
  {
    int value = 0;
    for (; *string >= '0' && *string <= '9'; ++string)
    {
      value = value * 10 + (*string - '0');
    }
    if (value != i || *string != (i == count ? '\0' : '_'))
    {
      return false;
    }
    ++string;
  }
  return true;
}

// _CCCL_PP_COUNT: 8 arguments are the last that select their count directly
#if _CCCL_PP_COUNT(TEST_LIST_8) != 8 || _CCCL_PP_COUNT(TEST_LIST_8, 9) != 9
#  error "_CCCL_PP_COUNT must be usable in a preprocessor condition"
#endif

static_assert(_CCCL_PP_COUNT(a) == 1);
static_assert(_CCCL_PP_COUNT(a, b) == 2);
static_assert(_CCCL_PP_COUNT(a, b, c) == 3);
static_assert(_CCCL_PP_COUNT(a, b, c, d, e, f, g) == 7);
static_assert(_CCCL_PP_COUNT(a, b, c, d, e) == 5);
static_assert(_CCCL_PP_COUNT((a, b), (c, d, e)) == 2);
static_assert(_CCCL_PP_COUNT((a, b), c, (d, e, f)) == 3);
static_assert(_CCCL_PP_COUNT(TEST_LIST_8, (a, b)) == 9);
static_assert(_CCCL_PP_COUNT((a, b), TEST_LIST_8) == 9);
static_assert(_CCCL_PP_COUNT(TEST_LIST_16) == 16);
static_assert(_CCCL_PP_COUNT(TEST_LIST_16, 17, 18, 19, 20) == 20);
static_assert(_CCCL_PP_COUNT(TEST_LIST_16, 17, 18, 19, 20, a) == 21);
static_assert(_CCCL_PP_COUNT(TEST_LIST_16, 17, 18, 19, 20, (a, b)) == 21);
static_assert(_CCCL_PP_COUNT(TEST_LIST_32) == 32);
static_assert(_CCCL_PP_COUNT(TEST_LIST_32, TEST_LIST_8) == 40);
static_assert(_CCCL_PP_COUNT(TEST_LIST_32, TEST_LIST_32, TEST_LIST_32, TEST_LIST_24, a, b, c, d, e) == 125);
static_assert(_CCCL_PP_COUNT(_CCCL_PP_COUNT(a, b), _CCCL_PP_COUNT(TEST_LIST_16)) == 2);

// The name of a macro is an argument like any other.
static_assert(_CCCL_PP_COUNT(_CCCL_PP_COUNT, a) == 2);
static_assert(_CCCL_PP_COUNT(TEST_LIST_8, _CCCL_PP_COUNT) == 9);
static_assert(_CCCL_PP_COUNT(_CCCL_PP_COUNT_WIDE, TEST_LIST_16, _CCCL_PP_COUNT, _CCCL_PP_COUNT_IMPL) == 19);

// The arguments are counted before a list among them expands, for any number of arguments.
static_assert(_CCCL_PP_COUNT(TEST_UNSPLICED) == 1);
static_assert(_CCCL_PP_COUNT(1, TEST_UNSPLICED, 5) == 3);
static_assert(_CCCL_PP_COUNT(TEST_LIST_8, TEST_UNSPLICED) == 9);
static_assert(_CCCL_PP_COUNT(TEST_UNSPLICED, TEST_LIST_8) == 9);

// _CCCL_PP_FOR_EACH: 8 elements are the last that select their expansion directly, 32 elements are the limit
#define TEST_FOR_EACH(_COUNT, ...)                                                                     \
  constexpr int _CCCL_PP_CAT(for_each_, _COUNT)[] = {-1 _CCCL_PP_FOR_EACH(TEST_ELEMENT, __VA_ARGS__)}; \
  static_assert(is_sequence(_CCCL_PP_CAT(for_each_, _COUNT), _COUNT, 1, 1));

TEST_FOR_EACH(1, 1)
TEST_FOR_EACH(2, 1, 2)
TEST_FOR_EACH(3, 1, 2, 3)
TEST_FOR_EACH(7, 1, 2, 3, 4, 5, 6, 7)
TEST_FOR_EACH(8, TEST_LIST_8)
TEST_FOR_EACH(9, TEST_LIST_8, 9)
TEST_FOR_EACH(16, TEST_LIST_16)
TEST_FOR_EACH(17, TEST_LIST_16, 17)
TEST_FOR_EACH(20, TEST_LIST_16, 17, 18, 19, 20)
TEST_FOR_EACH(21, TEST_LIST_16, 17, 18, 19, 20, 21)
TEST_FOR_EACH(22, TEST_LIST_16, 17, 18, 19, 20, 21, 22)
TEST_FOR_EACH(24, TEST_LIST_24)
TEST_FOR_EACH(25, TEST_LIST_24, 25)
TEST_FOR_EACH(32, TEST_LIST_32)

// Elements may hold parentheses and commas, also past the 8th element.
#define TEST_SUM(_ELEMENT)           +TEST_SUM_IMPL _ELEMENT
#define TEST_SUM_IMPL(_LHS, _RHS)    (_LHS * _RHS)
#define TEST_COUNT_ELEMENT(_ELEMENT) +_CCCL_PP_COUNT _ELEMENT

static_assert(0 _CCCL_PP_FOR_EACH(TEST_SUM, (1, 2), (3, 4)) == 14);
static_assert(
  0 _CCCL_PP_FOR_EACH(TEST_SUM, (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (2, 9), (2, 10)) == 74);
static_assert(0 _CCCL_PP_FOR_EACH(TEST_COUNT_ELEMENT, (a), (a, b), (TEST_LIST_16)) == 19);
static_assert(0 _CCCL_PP_FOR_EACH(TEST_COUNT_ELEMENT, (a), (b, c), (d, e, f)) == 6);

// The elements are expanded once before they are split: a macro unpacks a parenthesized list that it received as an
// argument with _CCCL_PP_EXPAND.
#define TEST_ADD(_ELEMENT)      +_ELEMENT
#define TEST_SUM_OF(...)        (0 _CCCL_PP_FOR_EACH(TEST_ADD, __VA_ARGS__))
#define TEST_SUM_OF_LIST(_LIST) (0 _CCCL_PP_FOR_EACH(TEST_ADD, _CCCL_PP_EXPAND _LIST))

static_assert(TEST_SUM_OF(1) == 1);
static_assert(TEST_SUM_OF(TEST_LIST_8) == 36);
static_assert(TEST_SUM_OF(TEST_LIST_32) == 528);
static_assert(TEST_SUM_OF(1, TEST_UNSPLICED, 5) == 15);
static_assert(TEST_SUM_OF(TEST_LIST_8, TEST_UNSPLICED) == 45);
static_assert(TEST_SUM_OF_LIST((1)) == 1);
static_assert(TEST_SUM_OF_LIST((2, 3, 4)) == 9);
static_assert(TEST_SUM_OF_LIST(TEST_SUBLIST) == 9);
static_assert(TEST_SUM_OF_LIST((TEST_LIST_8, 9)) == 45);
static_assert(TEST_SUM_OF_LIST((TEST_LIST_32)) == 528);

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

// _CCCL_PP_SPLICE_WITH: 8 elements are the last that select their expansion directly, 64 elements are the limit
constexpr int spliced                                                                                     = 1;
constexpr int spliced_1                                                                                   = 2;
constexpr int spliced_1_2                                                                                 = 3;
constexpr int spliced_1_2_3_4_5_6_7                                                                       = 8;
constexpr int spliced_1_2_3_4_5_6_7_8                                                                     = 9;
constexpr int spliced_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15                                                 = 16;
constexpr int spliced_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_16                                              = 17;
constexpr int spliced_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_16_17_18_19_20_21_22_23_24_25_26_27_28_29_30_31 = 32;

static_assert(_CCCL_PP_SPLICE_WITH(_, spliced) == 1);
static_assert(_CCCL_PP_SPLICE_WITH(_, spliced, 1) == 2);
static_assert(_CCCL_PP_SPLICE_WITH(_, spliced, 1, 2) == 3);
static_assert(_CCCL_PP_SPLICE_WITH(_, spliced, 1, 2, 3, 4, 5, 6, 7) == 8);
static_assert(_CCCL_PP_SPLICE_WITH(_, spliced, TEST_LIST_8) == 9);
static_assert(_CCCL_PP_SPLICE_WITH(_, spliced, TEST_LIST_8, 9, 10, 11, 12, 13, 14, 15) == 16);
static_assert(_CCCL_PP_SPLICE_WITH(_, spliced, TEST_LIST_16) == 17);
static_assert(_CCCL_PP_SPLICE_WITH(_, spliced, TEST_LIST_24, 25, 26, 27, 28, 29, 30, 31) == 32);

static_assert(is_equal(_CCCL_TO_STRING(_CCCL_PP_SPLICE_WITH(_, a)), "a"));
static_assert(is_equal(_CCCL_TO_STRING(_CCCL_PP_SPLICE_WITH(_, a, b, c)), "a_b_c"));
static_assert(is_equal(_CCCL_TO_STRING(_CCCL_PP_SPLICE_WITH(x, a, b, c)), "axbxc"));
static_assert(is_equal(_CCCL_TO_STRING(_CCCL_PP_SPLICE_WITH(x, TEST_LIST_8, a, b)), "1x2x3x4x5x6x7x8xaxb"));
static_assert(is_equal(_CCCL_TO_STRING(_CCCL_PP_SPLICE_WITH(_, a, _CCCL_PP_COUNT(a, b), c)), "a_2_c"));

#define TEST_SPLICE(_COUNT, ...) \
  static_assert(is_spliced_sequence(_CCCL_TO_STRING(_CCCL_PP_SPLICE_WITH(_, __VA_ARGS__)), _COUNT));

TEST_SPLICE(1, 1)
TEST_SPLICE(2, 1, 2)
TEST_SPLICE(8, TEST_LIST_8)
TEST_SPLICE(9, TEST_LIST_8, 9)
TEST_SPLICE(15, TEST_LIST_8, 9, 10, 11, 12, 13, 14, 15)
TEST_SPLICE(16, TEST_LIST_16)
TEST_SPLICE(17, TEST_LIST_16, 17)
TEST_SPLICE(20, TEST_LIST_16, 17, 18, 19, 20)
TEST_SPLICE(21, TEST_LIST_16, 17, 18, 19, 20, 21)
TEST_SPLICE(22, TEST_LIST_16, 17, 18, 19, 20, 21, 22)
TEST_SPLICE(23, TEST_LIST_16, 17, 18, 19, 20, 21, 22, 23)
TEST_SPLICE(24, TEST_LIST_24)
TEST_SPLICE(25, TEST_LIST_24, 25)
TEST_SPLICE(32, TEST_LIST_32)
TEST_SPLICE(33, TEST_LIST_32, 33)
TEST_SPLICE(40, TEST_LIST_40)
TEST_SPLICE(48, TEST_LIST_48)
TEST_SPLICE(56, TEST_LIST_56)
TEST_SPLICE(57, TEST_LIST_56, 57)
TEST_SPLICE(60, TEST_LIST_56, 57, 58, 59, 60)
TEST_SPLICE(63, TEST_LIST_56, 57, 58, 59, 60, 61, 62, 63)
TEST_SPLICE(64, TEST_LIST_64)

// _CCCL_PP_IS_PAREN
static_assert(_CCCL_PP_IS_PAREN((a, b)) == 1);
static_assert(_CCCL_PP_IS_PAREN((a) b) == 1);
static_assert(_CCCL_PP_IS_PAREN(a) == 0);
static_assert(_CCCL_PP_IS_PAREN(a(b)) == 0);
static_assert(_CCCL_PP_IS_PAREN() == 0);

// _CCCL_PP_IF_PAREN: the selected value may be a macro that takes the arguments which follow
#define TEST_PAREN(...)    (10 + _CCCL_PP_COUNT(__VA_ARGS__))
#define TEST_NO_PAREN(...) (20 + _CCCL_PP_COUNT(__VA_ARGS__))

static_assert(_CCCL_PP_IF_PAREN((a, b), 1, 2) == 1);
static_assert(_CCCL_PP_IF_PAREN((a) b, 1, 2) == 1);
static_assert(_CCCL_PP_IF_PAREN(a, 1, 2) == 2);
static_assert(_CCCL_PP_IF_PAREN(a(b), 1, 2) == 2);
static_assert(_CCCL_PP_IF_PAREN(, 1, 2) == 2);
static_assert(_CCCL_PP_IF_PAREN((a, b), TEST_PAREN, TEST_NO_PAREN)(a, b) == 12);
static_assert(_CCCL_PP_IF_PAREN(a(b), TEST_PAREN, TEST_NO_PAREN)(a, b, c) == 23);

// _CCCL_PP_SWITCH: the first token of the arguments selects the case, which receives all arguments
#define TEST_SWITCH_SWITCH_first                   _CCCL_PP_CASE(TEST_FIRST)
#define TEST_SWITCH_SWITCH_second                  _CCCL_PP_CASE(TEST_SECOND)
#define TEST_SWITCH_CASE_TEST_FIRST(...)           (10 + _CCCL_PP_COUNT(__VA_ARGS__))
#define TEST_SWITCH_CASE_TEST_SECOND(...)          (20 + _CCCL_PP_COUNT(__VA_ARGS__))
#define TEST_SWITCH_CASE__CCCL_SWITCH_DEFAULT(...) (30 + _CCCL_PP_COUNT(__VA_ARGS__))

static_assert(_CCCL_PP_SWITCH(TEST_SWITCH, first) == 11);
static_assert(_CCCL_PP_SWITCH(TEST_SWITCH, first a, b) == 12);
static_assert(_CCCL_PP_SWITCH(TEST_SWITCH, second(a, b), c, d) == 23);
static_assert(_CCCL_PP_SWITCH(TEST_SWITCH, third) == 31);
static_assert(_CCCL_PP_SWITCH(TEST_SWITCH, a first, second) == 32);
static_assert(_CCCL_PP_SWITCH(TEST_SWITCH, ) == 31);

// A case may switch again on what follows its name.
#define TEST_NESTED_SWITCH_nested                   _CCCL_PP_CASE(TEST_NESTED)
#define TEST_NESTED_CASE_TEST_NESTED(_ARG)          _CCCL_PP_SWITCH2(TEST_SWITCH, TEST_EAT_##_ARG)
#define TEST_NESTED_CASE__CCCL_SWITCH_DEFAULT(_ARG) 0
#define TEST_EAT_nested

static_assert(_CCCL_PP_SWITCH(TEST_NESTED, nested first) == 11);
static_assert(_CCCL_PP_SWITCH(TEST_NESTED, nested second) == 21);
static_assert(_CCCL_PP_SWITCH(TEST_NESTED, nested third) == 31);
static_assert(_CCCL_PP_SWITCH(TEST_NESTED, first) == 0);

int main(int, char**)
{
  return 0;
}
