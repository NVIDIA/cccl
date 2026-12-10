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

#define _CCCL_PP_CHECK(...)              _CCCL_PP_EXPAND(_CCCL_PP_CHECK_N(__VA_ARGS__, 0, ))
#define _CCCL_PP_CHECK_N(_Xp, _Num, ...) _Num
#define _CCCL_PP_PROBE(_Xp)              _Xp, 1,
#define _CCCL_PP_PROBE_N(_Xp, _Num)      _Xp, _Num,

#define _CCCL_PP_IS_PAREN(_Xp)       _CCCL_PP_CHECK(_CCCL_PP_IS_PAREN_PROBE _Xp)
#define _CCCL_PP_IS_PAREN_PROBE(...) _CCCL_PP_PROBE(~)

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

#define _CCCL_PP_CASE(_ARG) _CCCL_PP_PROBE_N(~, _ARG)
#define _CCCL_PP_SWITCH(_PREFIX, ...) \
  _CCCL_PP_CAT(_PREFIX##_CASE_, _CCCP_PP_CASE_LABEL_(_PREFIX, __VA_ARGS__))(__VA_ARGS__)
#define _CCCL_PP_SWITCH2(_PREFIX, ...) \
  _CCCL_PP_CAT(_PREFIX##_CASE_, _CCCP_PP_CASE_LABEL_(_PREFIX, __VA_ARGS__))(__VA_ARGS__)
#define _CCCP_PP_CASE_LABEL_(_PREFIX, ...) \
  _CCCL_PP_EVAL(_CCCL_PP_CHECK, _CCCL_PP_CAT(_PREFIX##_SWITCH_, _CCCL_PP_FIRST(__VA_ARGS__)), _CCCL_SWITCH_DEFAULT, )

#define _CCCL_PP_FOR_EACH(_Mp, ...)                  _CCCL_PP_FOR_EACH_N(_CCCL_PP_COUNT(__VA_ARGS__), _Mp, __VA_ARGS__)
#define _CCCL_PP_FOR_EACH_N(_Np, _Mp, ...)           _CCCL_PP_CAT2(_CCCL_PP_FOR_EACH_, _Np)(_Mp, __VA_ARGS__)
#define _CCCL_PP_FOR_EACH_1(_Mp, _1)                 _Mp(_1)
#define _CCCL_PP_FOR_EACH_2(_Mp, _1, _2)             _Mp(_1) _Mp(_2)
#define _CCCL_PP_FOR_EACH_3(_Mp, _1, _2, _3)         _Mp(_1) _Mp(_2) _Mp(_3)
#define _CCCL_PP_FOR_EACH_4(_Mp, _1, _2, _3, _4)     _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4)
#define _CCCL_PP_FOR_EACH_5(_Mp, _1, _2, _3, _4, _5) _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5)
#define _CCCL_PP_FOR_EACH_6(_Mp, _1, _2, _3, _4, _5, _6)     _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6)
#define _CCCL_PP_FOR_EACH_7(_Mp, _1, _2, _3, _4, _5, _6, _7) _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7)
#define _CCCL_PP_FOR_EACH_8(_Mp, _1, _2, _3, _4, _5, _6, _7, _8) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8)
#define _CCCL_PP_FOR_EACH_9(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9)
#define _CCCL_PP_FOR_EACH_10(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9) _Mp(_10)
#define _CCCL_PP_FOR_EACH_11(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9) _Mp(_10) _Mp(_11)
#define _CCCL_PP_FOR_EACH_12(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9) _Mp(_10) _Mp(_11) _Mp(_12)
#define _CCCL_PP_FOR_EACH_13(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9) _Mp(_10) _Mp(_11) _Mp(_12) _Mp(_13)
#define _CCCL_PP_FOR_EACH_14(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9) _Mp(_10) _Mp(_11) _Mp(_12) _Mp(_13) _Mp(_14)
#define _CCCL_PP_FOR_EACH_15(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15)                    \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9) _Mp(_10) _Mp(_11) _Mp(_12) _Mp(_13) _Mp(_14) \
    _Mp(_15)
#define _CCCL_PP_FOR_EACH_16(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16)               \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9) _Mp(_10) _Mp(_11) _Mp(_12) _Mp(_13) _Mp(_14) \
    _Mp(_15) _Mp(_16)
#define _CCCL_PP_FOR_EACH_17(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17)          \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9) _Mp(_10) _Mp(_11) _Mp(_12) _Mp(_13) _Mp(_14) \
    _Mp(_15) _Mp(_16) _Mp(_17)
#define _CCCL_PP_FOR_EACH_18(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18)     \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9) _Mp(_10) _Mp(_11) _Mp(_12) _Mp(_13) _Mp(_14) \
    _Mp(_15) _Mp(_16) _Mp(_17) _Mp(_18)
#define _CCCL_PP_FOR_EACH_19(_Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19) \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9) _Mp(_10) _Mp(_11) _Mp(_12) _Mp(_13) _Mp(_14)  \
    _Mp(_15) _Mp(_16) _Mp(_17) _Mp(_18) _Mp(_19)
#define _CCCL_PP_FOR_EACH_20(                                                                                          \
  _Mp, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19, _20)                      \
  _Mp(_1) _Mp(_2) _Mp(_3) _Mp(_4) _Mp(_5) _Mp(_6) _Mp(_7) _Mp(_8) _Mp(_9) _Mp(_10) _Mp(_11) _Mp(_12) _Mp(_13) _Mp(_14) \
    _Mp(_15) _Mp(_16) _Mp(_17) _Mp(_18) _Mp(_19) _Mp(_20)

#define _CCCL_PP_PROBE_EMPTY_PROBE__CCCL_PP_PROBE_EMPTY _CCCL_PP_PROBE(~)

#define _CCCL_PP_PROBE_EMPTY()
#define _CCCL_PP_IS_NOT_EMPTY(...)                                                                             \
  _CCCL_PP_EVAL(_CCCL_PP_CHECK, _CCCL_PP_CAT(_CCCL_PP_PROBE_EMPTY_PROBE_, _CCCL_PP_PROBE_EMPTY __VA_ARGS__())) \
  /**/

#define _CCCL_PP_TAIL(_, ...) __VA_ARGS__

///////////////////////////////////////////////////////////////////////////////

// Count the number of arguments. There must be at least one argument and fewer
// than 126 arguments.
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

#define _CCCL_PP_COUNT(...)                                                         \
  _CCCL_PP_EXPAND(_CCCL_PP_COUNT_IMPL( __VA_ARGS__,                                 \
    125, 124, 123, 122, 121, 120, 119, 118, 117, 116, 115, 114, 113, 112, 111, 110, \
    109, 108, 107, 106, 105, 104, 103, 102, 101, 100, 99, 98, 97, 96, 95, 94,       \
    93, 92, 91, 90, 89, 88, 87, 86, 85, 84, 83, 82, 81, 80, 79, 78,                 \
    77, 76, 75, 74, 73, 72, 71, 70, 69, 68, 67, 66, 65, 64, 63, 62,                 \
    61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46,                 \
    45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30,                 \
    29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14,                 \
    13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
// clang-format on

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

#define _CCCL_PP_SPLICE_WITH_IMPL1(_SEP, _P1) _P1
#define _CCCL_PP_SPLICE_WITH_IMPL2(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL1(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL3(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL2(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL4(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL3(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL5(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL4(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL6(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL5(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL7(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL6(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL8(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL7(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL9(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL8(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL10(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL9(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL11(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL10(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL12(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL11(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL13(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL12(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL14(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL13(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL15(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL14(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL16(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL15(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL17(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL16(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL18(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL17(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL19(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL18(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL20(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL19(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL21(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL20(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL22(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL21(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL23(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL22(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL24(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL23(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL25(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL24(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL26(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL25(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL27(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL26(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL28(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL27(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL29(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL28(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL30(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL29(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL31(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL30(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL32(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL31(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL33(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL32(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL34(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL33(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL35(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL34(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL36(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL35(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL37(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL36(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL38(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL37(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL39(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL38(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL40(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL39(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL41(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL40(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL42(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL41(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL43(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL42(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL44(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL43(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL45(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL44(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL46(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL45(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL47(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL46(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL48(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL47(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL49(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL48(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL50(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL49(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL51(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL50(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL52(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL51(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL53(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL52(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL54(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL53(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL55(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL54(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL56(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL55(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL57(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL56(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL58(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL57(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL59(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL58(_SEP, __VA_ARGS__))
#define _CCCL_PP_SPLICE_WITH_IMPL60(_SEP, _P1, ...) \
  _CCCL_PP_CAT(_P1##_SEP, _CCCL_PP_SPLICE_WITH_IMPL59(_SEP, __VA_ARGS__))

#define _CCCL_PP_SPLICE_WITH_IMPL_DISPATCH(_NUM) _CCCL_PP_SPLICE_WITH_IMPL##_NUM

// Splices a pack of arguments into a single token, separated by _SEP
// E.g., _CCCL_PP_SPLICE_WITH(_, A, B, C) will evaluate to A_B_C
#define _CCCL_PP_SPLICE_WITH(_SEP, ...) \
  _CCCL_PP_EXPAND(_CCCL_PP_EVAL(_CCCL_PP_SPLICE_WITH_IMPL_DISPATCH, _CCCL_PP_COUNT(__VA_ARGS__))(_SEP, __VA_ARGS__))

#endif // __CCCL_PREPROCESSOR_H
