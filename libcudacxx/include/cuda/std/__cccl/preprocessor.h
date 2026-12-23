//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CCCL_PREPROCESSOR_H
#define __CCCL_PREPROCESSOR_H

// Error when MSVC is used with the traditional preprocessor.
// We can't use `#pragma message` here because MSVC will encounter
// errors and exit before it processes pragma message directives.
#if defined(_MSC_VER) && !defined(__clang__)
#  if (!defined(_MSVC_TRADITIONAL) || _MSVC_TRADITIONAL == 1) \
    && !defined(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
#    error \
MSVC/cl.exe with traditional preprocessor is used. This may lead to unexpected compilation errors. Please \
switch to the standard conforming preprocessor by passing `/Zc:preprocessor` to cl.exe. You can define \
CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING to suppress this warning.
#  endif // !defined(_MSVC_TRADITIONAL) || _MSVC_TRADITIONAL == 1
#endif // defined(_MSC_VER) && !defined(__clang__)

#ifdef __COUNTER__
#  define _CCCL_COUNTER() __COUNTER__
#else
#  define _CCCL_COUNTER() __LINE__
#endif

// Convert parameter to string
#define _CCCL_TO_STRING2(_STR) #_STR
#define _CCCL_TO_STRING(_STR)  _CCCL_TO_STRING2(_STR)

#define _CCCL_PP_FIRST(_FIRST, ...)         _FIRST
#define _CCCL_PP_SECOND(_, _SECOND, ...)    _SECOND
#define _CCCL_PP_THIRD(_1, _2, _THIRD, ...) _THIRD

#define _CCCL_PP_EXPAND(...) __VA_ARGS__
#define _CCCL_PP_EAT(...)

#define _CCCL_PP_CAT_(_Xp, ...) _Xp##__VA_ARGS__
#define _CCCL_PP_CAT(_Xp, ...)  _CCCL_PP_CAT_(_Xp, __VA_ARGS__)

#define _CCCL_PP_CAT2_(_Xp, ...) _Xp##__VA_ARGS__
#define _CCCL_PP_CAT2(_Xp, ...)  _CCCL_PP_CAT2_(_Xp, __VA_ARGS__)

#define _CCCL_PP_CAT3_(_Xp, ...) _Xp##__VA_ARGS__
#define _CCCL_PP_CAT3(_Xp, ...)  _CCCL_PP_CAT3_(_Xp, __VA_ARGS__)

#define _CCCL_PP_CAT4_(_Xp, ...) _Xp##__VA_ARGS__
#define _CCCL_PP_CAT4(_Xp, ...)  _CCCL_PP_CAT4_(_Xp, __VA_ARGS__)

#define _CCCL_PP_EVAL_(_Xp, _ARGS) _Xp _ARGS
#define _CCCL_PP_EVAL(_Xp, ...)    _CCCL_PP_EVAL_(_Xp, (__VA_ARGS__))

#define _CCCL_PP_EVAL2_(_Xp, _ARGS) _Xp _ARGS
#define _CCCL_PP_EVAL2(_Xp, ...)    _CCCL_PP_EVAL2_(_Xp, (__VA_ARGS__))

#define _CCCL_PP_CHECK(...)              _CCCL_PP_CHECK_N(__VA_ARGS__, 0, )
#define _CCCL_PP_CHECK_N(_Xp, _Num, ...) _Num
#define _CCCL_PP_PROBE(_Xp)              _Xp, 1,

#define _CCCL_PP_IS_PAREN(_Xp)       _CCCL_PP_CHECK(_CCCL_PP_IS_PAREN_PROBE _Xp)
#define _CCCL_PP_IS_PAREN_PROBE(...) ~, 1,

// _CCCL_PP_IF_PAREN(ARGUMENT, THEN, ELSE)
//
// Expands to THEN if ARGUMENT starts with a parenthesized group and to ELSE otherwise.
#define _CCCL_PP_IF_PAREN(_Xp, _THEN, _ELSE) _CCCL_PP_IF_PAREN_EXPAND(_CCCL_PP_IF_PAREN_PROBE _Xp, _THEN, _ELSE, )
#define _CCCL_PP_IF_PAREN_PROBE(...)         ~, ~
#define _CCCL_PP_IF_PAREN_EXPAND(...)        _CCCL_PP_IF_PAREN_PICK(__VA_ARGS__)
#define _CCCL_PP_IF_PAREN_PICK(_1, _2, _VALUE, ...) _VALUE

#define _CCCL_PP_IIF(_BIT)         _CCCL_PP_CAT_(_CCCL_PP_IIF_, _BIT)
#define _CCCL_PP_IIF_0(_TRUE, ...) __VA_ARGS__
#define _CCCL_PP_IIF_1(_TRUE, ...) _TRUE

#define _CCCL_PP_LPAREN (
#define _CCCL_PP_RPAREN )

#define _CCCL_PP_NOT(_BIT) _CCCL_PP_CAT_(_CCCL_PP_NOT_, _BIT)
#define _CCCL_PP_NOT_0     1
#define _CCCL_PP_NOT_1     0

#define _CCCL_PP_EMPTY()
#define _CCCL_PP_COMMA()        ,
#define _CCCL_PP_LBRACE()       {
#define _CCCL_PP_RBRACE()       }
#define _CCCL_PP_COMMA_IIF(_Xp) _CCCL_PP_IIF(_Xp)(_CCCL_PP_COMMA, _CCCL_PP_EMPTY)()

// _CCCL_PP_SWITCH(PREFIX, ARGUMENTS...)
//
// Expands to PREFIX_CASE_LABEL(ARGUMENTS...). LABEL is the one of PREFIX_SWITCH_NAME, defined as
// _CCCL_PP_CASE(LABEL), where NAME is the first token of the arguments, and _CCCL_SWITCH_DEFAULT without such a macro.
// A case that switches itself must use _CCCL_PP_SWITCH2.
#define _CCCL_PP_CASE(_LABEL)          ~, _LABEL,
#define _CCCL_PP_SWITCH(_PREFIX, ...)  _CCCL_PP_SWITCH_PROBE(_PREFIX, __VA_ARGS__, )(__VA_ARGS__)
#define _CCCL_PP_SWITCH2(_PREFIX, ...) _CCCL_PP_SWITCH_PROBE(_PREFIX, __VA_ARGS__, )(__VA_ARGS__)
#define _CCCL_PP_SWITCH_PROBE(_PREFIX, _FIRST, ...) \
  _CCCL_PP_SWITCH_EXPAND(_PREFIX, _PREFIX##_SWITCH_##_FIRST, _CCCL_SWITCH_DEFAULT, )
// Expanding the probe as an argument splits a case into `~` and its label.
#define _CCCL_PP_SWITCH_EXPAND(_PREFIX, ...)                _CCCL_PP_SWITCH_LABEL(_PREFIX, __VA_ARGS__)
#define _CCCL_PP_SWITCH_LABEL(_PREFIX, _PROBE, _LABEL, ...) _PREFIX##_CASE_##_LABEL

// _CCCL_PP_SELECT_8(MORE, ELEMENTS..., ENTRY_8, ENTRY_7, ..., ENTRY_1, )
//
// Expands to the value of ENTRY_<number of elements> for at most 8 elements and to MORE otherwise. Every entry must
// expand to `), VALUE, (`: with more than 8 elements the selected argument is an element, which stays inside the
// parentheses, while an entry leaves them. Short lists are by far the most common, so they take this short path and
// only longer lists pay for a fallback.
#define _CCCL_PP_SELECT_8(_MORE, _1, _2, _3, _4, _5, _6, _7, _8, _Np, ...) _CCCL_PP_SELECT_8_PICK((_Np), _MORE, )
#define _CCCL_PP_SELECT_8_PICK(_ELEMENT, _VALUE, ...)                      _VALUE

// _CCCL_PP_FOR_EACH(MACRO, ELEMENTS...)
//
// Expands to: MACRO(ELEMENT_1) MACRO(ELEMENT_2) ... MACRO(ELEMENT_N)
// At most 8 elements select their expansion directly. More elements are expanded 8 at a time, up to 32 elements.
//
// The elements are expanded once before they are split: a macro unpacks a parenthesized list that it received as an
// argument with `_CCCL_PP_EXPAND _LIST`.
#define _CCCL_PP_FOR_EACH_1(_Mp, _1)                         _Mp(_1)
#define _CCCL_PP_FOR_EACH_2(_Mp, _1, _2)                     _Mp(_1) _Mp(_2)
#define _CCCL_PP_FOR_EACH_3(_Mp, _1, _2, _3)                 _Mp(_1) _Mp(_2) _Mp(_3)
#define _CCCL_PP_FOR_EACH_4(_Mp, _1, _2, _3, _4)             _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4)
#define _CCCL_PP_FOR_EACH_5(_Mp, _1, _2, _3, _4, _5)         _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5)
#define _CCCL_PP_FOR_EACH_6(_Mp, _1, _2, _3, _4, _5, _6)     _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6)
#define _CCCL_PP_FOR_EACH_7(_Mp, _1, _2, _3, _4, _5, _6, _7) _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7)
#define _CCCL_PP_FOR_EACH_8(_Mp, _1, _2, _3, _4, _5, _6, _7, _8) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8)

#define _CCCL_PP_FOR_EACH_IS_1 ), _CCCL_PP_FOR_EACH_1, (
#define _CCCL_PP_FOR_EACH_IS_2 ), _CCCL_PP_FOR_EACH_2, (
#define _CCCL_PP_FOR_EACH_IS_3 ), _CCCL_PP_FOR_EACH_3, (
#define _CCCL_PP_FOR_EACH_IS_4 ), _CCCL_PP_FOR_EACH_4, (
#define _CCCL_PP_FOR_EACH_IS_5 ), _CCCL_PP_FOR_EACH_5, (
#define _CCCL_PP_FOR_EACH_IS_6 ), _CCCL_PP_FOR_EACH_6, (
#define _CCCL_PP_FOR_EACH_IS_7 ), _CCCL_PP_FOR_EACH_7, (
#define _CCCL_PP_FOR_EACH_IS_8 ), _CCCL_PP_FOR_EACH_8, (

#define _CCCL_PP_FOR_EACH(_Mp, ...) \
  _CCCL_PP_SELECT_8(                \
    _CCCL_PP_FOR_EACH_MORE,         \
    __VA_ARGS__,                    \
    _CCCL_PP_FOR_EACH_IS_8,         \
    _CCCL_PP_FOR_EACH_IS_7,         \
    _CCCL_PP_FOR_EACH_IS_6,         \
    _CCCL_PP_FOR_EACH_IS_5,         \
    _CCCL_PP_FOR_EACH_IS_4,         \
    _CCCL_PP_FOR_EACH_IS_3,         \
    _CCCL_PP_FOR_EACH_IS_2,         \
    _CCCL_PP_FOR_EACH_IS_1, )(_Mp, __VA_ARGS__)
#define _CCCL_PP_FOR_EACH_SELECT(_MORE, ...) \
  _CCCL_PP_SELECT_8(                         \
    _MORE,                                   \
    __VA_ARGS__,                             \
    _CCCL_PP_FOR_EACH_IS_8,                  \
    _CCCL_PP_FOR_EACH_IS_7,                  \
    _CCCL_PP_FOR_EACH_IS_6,                  \
    _CCCL_PP_FOR_EACH_IS_5,                  \
    _CCCL_PP_FOR_EACH_IS_4,                  \
    _CCCL_PP_FOR_EACH_IS_3,                  \
    _CCCL_PP_FOR_EACH_IS_2,                  \
    _CCCL_PP_FOR_EACH_IS_1, )
#define _CCCL_PP_FOR_EACH_MORE(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, ...) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8)        \
    _CCCL_PP_FOR_EACH_SELECT(_CCCL_PP_FOR_EACH_MORE2, __VA_ARGS__)(_Mp, __VA_ARGS__)
#define _CCCL_PP_FOR_EACH_MORE2(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, ...) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8)         \
    _CCCL_PP_FOR_EACH_SELECT(_CCCL_PP_FOR_EACH_MORE3, __VA_ARGS__)(_Mp, __VA_ARGS__)
#define _CCCL_PP_FOR_EACH_MORE3(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, ...) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8)         \
    _CCCL_PP_FOR_EACH_SELECT(_CCCL_PP_FOR_EACH_TOO_MANY_ELEMENTS, __VA_ARGS__)(_Mp, __VA_ARGS__)

#define _CCCL_PP_PROBE_EMPTY_PROBE__CCCL_PP_PROBE_EMPTY _CCCL_PP_PROBE(~)

#define _CCCL_PP_PROBE_EMPTY()
#define _CCCL_PP_IS_NOT_EMPTY(...)                                                                             \
  _CCCL_PP_EVAL(_CCCL_PP_CHECK, _CCCL_PP_CAT(_CCCL_PP_PROBE_EMPTY_PROBE_, _CCCL_PP_PROBE_EMPTY __VA_ARGS__())) \
  /**/

#define _CCCL_PP_TAIL(_, ...) __VA_ARGS__

///////////////////////////////////////////////////////////////////////////////

// _CCCL_PP_COUNT(ARGUMENTS...)
//
// Expands to the number of arguments. There must be at least one argument and fewer than 126 arguments.
// At most 8 arguments select their count directly. More arguments are counted by _CCCL_PP_COUNT_WIDE.
// clang-format off
#define _CCCL_PP_COUNT_IMPL(                                                                      \
  _125, _124, _123, _122, _121, _120, _119, _118, _117, _116, _115, _114, _113, _112, _111, _110, \
  _109, _108, _107, _106, _105, _104, _103, _102, _101, _100, _99, _98, _97, _96, _95, _94,       \
  _93, _92, _91, _90, _89, _88, _87, _86, _85, _84, _83, _82, _81, _80, _79, _78,                 \
  _77, _76, _75, _74, _73, _72, _71, _70, _69, _68, _67, _66, _65, _64, _63, _62,                 \
  _61, _60, _59, _58, _57, _56, _55, _54, _53, _52, _51, _50, _49, _48, _47, _46,                 \
  _45, _44, _43, _42, _41, _40, _39, _38, _37, _36, _35, _34, _33, _32, _31, _30,                 \
  _29, _28, _27, _26, _25, _24, _23, _22, _21, _20, _19, _18, _17, _16, _15, _14,                 \
  _13, _12, _11, _10, _9, _8, _7, _6, _5, _4, _3, _2, _1, _0, ...) _0

// Pasting an empty argument onto the arguments keeps them from being expanded once more than those of a short list.
#define _CCCL_PP_COUNT_WIDE(_EMPTY, ...)                                              \
  _CCCL_PP_COUNT_IMPL(_EMPTY##__VA_ARGS__,                                            \
    125, 124, 123, 122, 121, 120, 119, 118, 117, 116, 115, 114, 113, 112, 111, 110, \
    109, 108, 107, 106, 105, 104, 103, 102, 101, 100, 99, 98, 97, 96, 95, 94,       \
    93, 92, 91, 90, 89, 88, 87, 86, 85, 84, 83, 82, 81, 80, 79, 78,                 \
    77, 76, 75, 74, 73, 72, 71, 70, 69, 68, 67, 66, 65, 64, 63, 62,                 \
    61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46,                 \
    45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30,                 \
    29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14,                 \
    13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
// clang-format on

#define _CCCL_PP_COUNT_IS_1 ), 1 _CCCL_PP_EAT, (
#define _CCCL_PP_COUNT_IS_2 ), 2 _CCCL_PP_EAT, (
#define _CCCL_PP_COUNT_IS_3 ), 3 _CCCL_PP_EAT, (
#define _CCCL_PP_COUNT_IS_4 ), 4 _CCCL_PP_EAT, (
#define _CCCL_PP_COUNT_IS_5 ), 5 _CCCL_PP_EAT, (
#define _CCCL_PP_COUNT_IS_6 ), 6 _CCCL_PP_EAT, (
#define _CCCL_PP_COUNT_IS_7 ), 7 _CCCL_PP_EAT, (
#define _CCCL_PP_COUNT_IS_8 ), 8 _CCCL_PP_EAT, (
#define _CCCL_PP_COUNT(...) \
  _CCCL_PP_SELECT_8(        \
    _CCCL_PP_COUNT_WIDE,    \
    __VA_ARGS__,            \
    _CCCL_PP_COUNT_IS_8,    \
    _CCCL_PP_COUNT_IS_7,    \
    _CCCL_PP_COUNT_IS_6,    \
    _CCCL_PP_COUNT_IS_5,    \
    _CCCL_PP_COUNT_IS_4,    \
    _CCCL_PP_COUNT_IS_3,    \
    _CCCL_PP_COUNT_IS_2,    \
    _CCCL_PP_COUNT_IS_1, )(, __VA_ARGS__)

///////////////////////////////////////////////////////////////////////////////

// _CCCL_PP_REPEAT(COUNT, MACRO)
//
// Expands to: MACRO(0) MACRO(1) ... MACRO(COUNT - 1)
// COUNT is at most 32
#define _CCCL_PP_REPEAT(_N, _M) _CCCL_PP_CAT(_CCCL_PP_REPEAT, _N)(_M)

#define _CCCL_PP_REPEAT0(_M)
#define _CCCL_PP_REPEAT1(_M)  _CCCL_PP_REPEAT0(_M) _M(0)
#define _CCCL_PP_REPEAT2(_M)  _CCCL_PP_REPEAT1(_M) _M(1)
#define _CCCL_PP_REPEAT3(_M)  _CCCL_PP_REPEAT2(_M) _M(2)
#define _CCCL_PP_REPEAT4(_M)  _CCCL_PP_REPEAT3(_M) _M(3)
#define _CCCL_PP_REPEAT5(_M)  _CCCL_PP_REPEAT4(_M) _M(4)
#define _CCCL_PP_REPEAT6(_M)  _CCCL_PP_REPEAT5(_M) _M(5)
#define _CCCL_PP_REPEAT7(_M)  _CCCL_PP_REPEAT6(_M) _M(6)
#define _CCCL_PP_REPEAT8(_M)  _CCCL_PP_REPEAT7(_M) _M(7)
#define _CCCL_PP_REPEAT9(_M)  _CCCL_PP_REPEAT8(_M) _M(8)
#define _CCCL_PP_REPEAT10(_M) _CCCL_PP_REPEAT9(_M) _M(9)
#define _CCCL_PP_REPEAT11(_M) _CCCL_PP_REPEAT10(_M) _M(10)
#define _CCCL_PP_REPEAT12(_M) _CCCL_PP_REPEAT11(_M) _M(11)
#define _CCCL_PP_REPEAT13(_M) _CCCL_PP_REPEAT12(_M) _M(12)
#define _CCCL_PP_REPEAT14(_M) _CCCL_PP_REPEAT13(_M) _M(13)
#define _CCCL_PP_REPEAT15(_M) _CCCL_PP_REPEAT14(_M) _M(14)
#define _CCCL_PP_REPEAT16(_M) _CCCL_PP_REPEAT15(_M) _M(15)
#define _CCCL_PP_REPEAT17(_M) _CCCL_PP_REPEAT16(_M) _M(16)
#define _CCCL_PP_REPEAT18(_M) _CCCL_PP_REPEAT17(_M) _M(17)
#define _CCCL_PP_REPEAT19(_M) _CCCL_PP_REPEAT18(_M) _M(18)
#define _CCCL_PP_REPEAT20(_M) _CCCL_PP_REPEAT19(_M) _M(19)
#define _CCCL_PP_REPEAT21(_M) _CCCL_PP_REPEAT20(_M) _M(20)
#define _CCCL_PP_REPEAT22(_M) _CCCL_PP_REPEAT21(_M) _M(21)
#define _CCCL_PP_REPEAT23(_M) _CCCL_PP_REPEAT22(_M) _M(22)
#define _CCCL_PP_REPEAT24(_M) _CCCL_PP_REPEAT23(_M) _M(23)
#define _CCCL_PP_REPEAT25(_M) _CCCL_PP_REPEAT24(_M) _M(24)
#define _CCCL_PP_REPEAT26(_M) _CCCL_PP_REPEAT25(_M) _M(25)
#define _CCCL_PP_REPEAT27(_M) _CCCL_PP_REPEAT26(_M) _M(26)
#define _CCCL_PP_REPEAT28(_M) _CCCL_PP_REPEAT27(_M) _M(27)
#define _CCCL_PP_REPEAT29(_M) _CCCL_PP_REPEAT28(_M) _M(28)
#define _CCCL_PP_REPEAT30(_M) _CCCL_PP_REPEAT29(_M) _M(29)
#define _CCCL_PP_REPEAT31(_M) _CCCL_PP_REPEAT30(_M) _M(30)
#define _CCCL_PP_REPEAT32(_M) _CCCL_PP_REPEAT31(_M) _M(31)

////////////////////////////////////////////////////////////////////////////////

// _CCCL_PP_REPEAT_REVERSE(COUNT, MACRO)
//
// Expands to: MACRO(COUNT - 1) ... MACRO(1) MACRO(0)
// COUNT is at most 32. To repeat in reverse itself, MACRO must use _CCCL_PP_REPEAT_REVERSE_NESTED with a count of at
// most its argument.
#define _CCCL_PP_REPEAT_REVERSE(_N, _M)        _CCCL_PP_CAT(_CCCL_PP_REPEAT_REVERSE, _N)(_M)
#define _CCCL_PP_REPEAT_REVERSE_NESTED(_N, _M) _CCCL_PP_CAT(_CCCL_PP_REPEAT_REVERSE, _N)(_M)

#define _CCCL_PP_REPEAT_REVERSE0(_M)
#define _CCCL_PP_REPEAT_REVERSE1(_M)  _M(0) _CCCL_PP_REPEAT_REVERSE0(_M)
#define _CCCL_PP_REPEAT_REVERSE2(_M)  _M(1) _CCCL_PP_REPEAT_REVERSE1(_M)
#define _CCCL_PP_REPEAT_REVERSE3(_M)  _M(2) _CCCL_PP_REPEAT_REVERSE2(_M)
#define _CCCL_PP_REPEAT_REVERSE4(_M)  _M(3) _CCCL_PP_REPEAT_REVERSE3(_M)
#define _CCCL_PP_REPEAT_REVERSE5(_M)  _M(4) _CCCL_PP_REPEAT_REVERSE4(_M)
#define _CCCL_PP_REPEAT_REVERSE6(_M)  _M(5) _CCCL_PP_REPEAT_REVERSE5(_M)
#define _CCCL_PP_REPEAT_REVERSE7(_M)  _M(6) _CCCL_PP_REPEAT_REVERSE6(_M)
#define _CCCL_PP_REPEAT_REVERSE8(_M)  _M(7) _CCCL_PP_REPEAT_REVERSE7(_M)
#define _CCCL_PP_REPEAT_REVERSE9(_M)  _M(8) _CCCL_PP_REPEAT_REVERSE8(_M)
#define _CCCL_PP_REPEAT_REVERSE10(_M) _M(9) _CCCL_PP_REPEAT_REVERSE9(_M)
#define _CCCL_PP_REPEAT_REVERSE11(_M) _M(10) _CCCL_PP_REPEAT_REVERSE10(_M)
#define _CCCL_PP_REPEAT_REVERSE12(_M) _M(11) _CCCL_PP_REPEAT_REVERSE11(_M)
#define _CCCL_PP_REPEAT_REVERSE13(_M) _M(12) _CCCL_PP_REPEAT_REVERSE12(_M)
#define _CCCL_PP_REPEAT_REVERSE14(_M) _M(13) _CCCL_PP_REPEAT_REVERSE13(_M)
#define _CCCL_PP_REPEAT_REVERSE15(_M) _M(14) _CCCL_PP_REPEAT_REVERSE14(_M)
#define _CCCL_PP_REPEAT_REVERSE16(_M) _M(15) _CCCL_PP_REPEAT_REVERSE15(_M)
#define _CCCL_PP_REPEAT_REVERSE17(_M) _M(16) _CCCL_PP_REPEAT_REVERSE16(_M)
#define _CCCL_PP_REPEAT_REVERSE18(_M) _M(17) _CCCL_PP_REPEAT_REVERSE17(_M)
#define _CCCL_PP_REPEAT_REVERSE19(_M) _M(18) _CCCL_PP_REPEAT_REVERSE18(_M)
#define _CCCL_PP_REPEAT_REVERSE20(_M) _M(19) _CCCL_PP_REPEAT_REVERSE19(_M)
#define _CCCL_PP_REPEAT_REVERSE21(_M) _M(20) _CCCL_PP_REPEAT_REVERSE20(_M)
#define _CCCL_PP_REPEAT_REVERSE22(_M) _M(21) _CCCL_PP_REPEAT_REVERSE21(_M)
#define _CCCL_PP_REPEAT_REVERSE23(_M) _M(22) _CCCL_PP_REPEAT_REVERSE22(_M)
#define _CCCL_PP_REPEAT_REVERSE24(_M) _M(23) _CCCL_PP_REPEAT_REVERSE23(_M)
#define _CCCL_PP_REPEAT_REVERSE25(_M) _M(24) _CCCL_PP_REPEAT_REVERSE24(_M)
#define _CCCL_PP_REPEAT_REVERSE26(_M) _M(25) _CCCL_PP_REPEAT_REVERSE25(_M)
#define _CCCL_PP_REPEAT_REVERSE27(_M) _M(26) _CCCL_PP_REPEAT_REVERSE26(_M)
#define _CCCL_PP_REPEAT_REVERSE28(_M) _M(27) _CCCL_PP_REPEAT_REVERSE27(_M)
#define _CCCL_PP_REPEAT_REVERSE29(_M) _M(28) _CCCL_PP_REPEAT_REVERSE28(_M)
#define _CCCL_PP_REPEAT_REVERSE30(_M) _M(29) _CCCL_PP_REPEAT_REVERSE29(_M)
#define _CCCL_PP_REPEAT_REVERSE31(_M) _M(30) _CCCL_PP_REPEAT_REVERSE30(_M)
#define _CCCL_PP_REPEAT_REVERSE32(_M) _M(31) _CCCL_PP_REPEAT_REVERSE31(_M)

// _CCCL_PP_SPLICE_WITH(SEPARATOR, ELEMENTS...)
//
// Splices the elements into a single token, separated by SEPARATOR
// E.g., _CCCL_PP_SPLICE_WITH(_, A, B, C) will evaluate to A_B_C
// At most 8 elements select their expansion directly, at most 64 elements can be spliced.
#define _CCCL_PP_SPLICE_WITH_1(_SEP, _1)                     _1
#define _CCCL_PP_SPLICE_WITH_2(_SEP, _1, _2)                 _1##_SEP##_2
#define _CCCL_PP_SPLICE_WITH_3(_SEP, _1, _2, _3)             _1##_SEP##_2##_SEP##_3
#define _CCCL_PP_SPLICE_WITH_4(_SEP, _1, _2, _3, _4)         _1##_SEP##_2##_SEP##_3##_SEP##_4
#define _CCCL_PP_SPLICE_WITH_5(_SEP, _1, _2, _3, _4, _5)     _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5
#define _CCCL_PP_SPLICE_WITH_6(_SEP, _1, _2, _3, _4, _5, _6) _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5##_SEP##_6
#define _CCCL_PP_SPLICE_WITH_7(_SEP, _1, _2, _3, _4, _5, _6, _7) \
  _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5##_SEP##_6##_SEP##_7
#define _CCCL_PP_SPLICE_WITH_8(_SEP, _1, _2, _3, _4, _5, _6, _7, _8) \
  _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5##_SEP##_6##_SEP##_7##_SEP##_8

#define _CCCL_PP_SPLICE_WITH_IS_1 ), _CCCL_PP_SPLICE_WITH_1, (
#define _CCCL_PP_SPLICE_WITH_IS_2 ), _CCCL_PP_SPLICE_WITH_2, (
#define _CCCL_PP_SPLICE_WITH_IS_3 ), _CCCL_PP_SPLICE_WITH_3, (
#define _CCCL_PP_SPLICE_WITH_IS_4 ), _CCCL_PP_SPLICE_WITH_4, (
#define _CCCL_PP_SPLICE_WITH_IS_5 ), _CCCL_PP_SPLICE_WITH_5, (
#define _CCCL_PP_SPLICE_WITH_IS_6 ), _CCCL_PP_SPLICE_WITH_6, (
#define _CCCL_PP_SPLICE_WITH_IS_7 ), _CCCL_PP_SPLICE_WITH_7, (
#define _CCCL_PP_SPLICE_WITH_IS_8 ), _CCCL_PP_SPLICE_WITH_8, (

#define _CCCL_PP_SPLICE_WITH_SELECT(_MORE, ...) \
  _CCCL_PP_SELECT_8(                            \
    _MORE,                                      \
    __VA_ARGS__,                                \
    _CCCL_PP_SPLICE_WITH_IS_8,                  \
    _CCCL_PP_SPLICE_WITH_IS_7,                  \
    _CCCL_PP_SPLICE_WITH_IS_6,                  \
    _CCCL_PP_SPLICE_WITH_IS_5,                  \
    _CCCL_PP_SPLICE_WITH_IS_4,                  \
    _CCCL_PP_SPLICE_WITH_IS_3,                  \
    _CCCL_PP_SPLICE_WITH_IS_2,                  \
    _CCCL_PP_SPLICE_WITH_IS_1, )
#define _CCCL_PP_SPLICE_WITH(_SEP, ...) \
  _CCCL_PP_SELECT_8(                    \
    _CCCL_PP_SPLICE_WITH_MORE,          \
    __VA_ARGS__,                        \
    _CCCL_PP_SPLICE_WITH_IS_8,          \
    _CCCL_PP_SPLICE_WITH_IS_7,          \
    _CCCL_PP_SPLICE_WITH_IS_6,          \
    _CCCL_PP_SPLICE_WITH_IS_5,          \
    _CCCL_PP_SPLICE_WITH_IS_4,          \
    _CCCL_PP_SPLICE_WITH_IS_3,          \
    _CCCL_PP_SPLICE_WITH_IS_2,          \
    _CCCL_PP_SPLICE_WITH_IS_1, )(_SEP, __VA_ARGS__)
// More than 8 elements: the first 8 are spliced into the first element of a list that is 7 elements shorter. `~`
// stands for that element where the list is only counted. Lists of 9 to 15 elements are the common ones among the
// long lists, so the first level spells out the table.
#define _CCCL_PP_SPLICE_WITH_MORE(_SEP, _1, _2, _3, _4, _5, _6, _7, _8, ...) \
  _CCCL_PP_SELECT_8(                                                         \
    _CCCL_PP_SPLICE_WITH_MORE2,                                              \
    ~,                                                                       \
    __VA_ARGS__,                                                             \
    _CCCL_PP_SPLICE_WITH_IS_8,                                               \
    _CCCL_PP_SPLICE_WITH_IS_7,                                               \
    _CCCL_PP_SPLICE_WITH_IS_6,                                               \
    _CCCL_PP_SPLICE_WITH_IS_5,                                               \
    _CCCL_PP_SPLICE_WITH_IS_4,                                               \
    _CCCL_PP_SPLICE_WITH_IS_3,                                               \
    _CCCL_PP_SPLICE_WITH_IS_2,                                               \
    _CCCL_PP_SPLICE_WITH_IS_1, )(                                            \
    _SEP, _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5##_SEP##_6##_SEP##_7##_SEP##_8, __VA_ARGS__)
#define _CCCL_PP_SPLICE_WITH_MORE2(_SEP, _1, _2, _3, _4, _5, _6, _7, _8, ...) \
  _CCCL_PP_SPLICE_WITH_SELECT(_CCCL_PP_SPLICE_WITH_MORE3, ~, __VA_ARGS__)     \
  (_SEP, _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5##_SEP##_6##_SEP##_7##_SEP##_8, __VA_ARGS__)
#define _CCCL_PP_SPLICE_WITH_MORE3(_SEP, _1, _2, _3, _4, _5, _6, _7, _8, ...) \
  _CCCL_PP_SPLICE_WITH_SELECT(_CCCL_PP_SPLICE_WITH_MORE4, ~, __VA_ARGS__)     \
  (_SEP, _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5##_SEP##_6##_SEP##_7##_SEP##_8, __VA_ARGS__)
#define _CCCL_PP_SPLICE_WITH_MORE4(_SEP, _1, _2, _3, _4, _5, _6, _7, _8, ...) \
  _CCCL_PP_SPLICE_WITH_SELECT(_CCCL_PP_SPLICE_WITH_MORE5, ~, __VA_ARGS__)     \
  (_SEP, _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5##_SEP##_6##_SEP##_7##_SEP##_8, __VA_ARGS__)
#define _CCCL_PP_SPLICE_WITH_MORE5(_SEP, _1, _2, _3, _4, _5, _6, _7, _8, ...) \
  _CCCL_PP_SPLICE_WITH_SELECT(_CCCL_PP_SPLICE_WITH_MORE6, ~, __VA_ARGS__)     \
  (_SEP, _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5##_SEP##_6##_SEP##_7##_SEP##_8, __VA_ARGS__)
#define _CCCL_PP_SPLICE_WITH_MORE6(_SEP, _1, _2, _3, _4, _5, _6, _7, _8, ...) \
  _CCCL_PP_SPLICE_WITH_SELECT(_CCCL_PP_SPLICE_WITH_MORE7, ~, __VA_ARGS__)     \
  (_SEP, _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5##_SEP##_6##_SEP##_7##_SEP##_8, __VA_ARGS__)
#define _CCCL_PP_SPLICE_WITH_MORE7(_SEP, _1, _2, _3, _4, _5, _6, _7, _8, ...) \
  _CCCL_PP_SPLICE_WITH_SELECT(_CCCL_PP_SPLICE_WITH_MORE8, ~, __VA_ARGS__)     \
  (_SEP, _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5##_SEP##_6##_SEP##_7##_SEP##_8, __VA_ARGS__)
#define _CCCL_PP_SPLICE_WITH_MORE8(_SEP, _1, _2, _3, _4, _5, _6, _7, _8, ...)         \
  _CCCL_PP_SPLICE_WITH_SELECT(_CCCL_PP_SPLICE_WITH_TOO_MANY_ELEMENTS, ~, __VA_ARGS__) \
  (_SEP, _1##_SEP##_2##_SEP##_3##_SEP##_4##_SEP##_5##_SEP##_6##_SEP##_7##_SEP##_8, __VA_ARGS__)

#endif // __CCCL_PREPROCESSOR_H
