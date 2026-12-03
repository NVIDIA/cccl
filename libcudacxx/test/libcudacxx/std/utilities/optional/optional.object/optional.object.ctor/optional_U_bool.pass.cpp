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

// LWG 3836: For T = cv bool, the converting constructors
//
//   template <class U> optional(const optional<U>& rhs);
//   template <class U> optional(optional<U>&& rhs);
//
// are not disabled by bool being constructible from optional<U>, and
//
//   template <class U = T> optional(U&& v);
//
// does not accept a specialization of optional.

#include <cuda/std/cassert>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

using cuda::std::optional;

// optional<int> converts implicitly to optional<bool> because int converts implicitly to bool.
static_assert(cuda::std::is_convertible_v<optional<int>&, optional<bool>>);
static_assert(cuda::std::is_convertible_v<const optional<int>&, optional<bool>>);
static_assert(cuda::std::is_convertible_v<optional<int>&&, optional<bool>>);
static_assert(cuda::std::is_convertible_v<const optional<int>&&, optional<bool>>);
static_assert(cuda::std::is_convertible_v<const optional<int>&, optional<const bool>>);

// optional(U&&) does not accept an optional when T is bool. The converting constructor is not viable here because
// bool is not constructible from NotBool, so nothing is.
struct NotBool
{};
static_assert(!cuda::std::is_constructible_v<optional<bool>, optional<NotBool>&>);
static_assert(!cuda::std::is_constructible_v<optional<bool>, optional<NotBool>>);

// A T other than bool that is constructible from any optional still takes the value constructor.
struct FromAnything
{
  bool fromInt = false;

  template <class U>
  TEST_FUNC constexpr FromAnything(U&&)
      : fromInt(cuda::std::is_same_v<cuda::std::remove_cvref_t<U>, int>)
  {}
};

// Copy-initializes a To from from.
template <class To, class From>
TEST_FUNC constexpr To implicitlyConvert(From&& from)
{
  return cuda::std::forward<From>(from);
}

template <class O>
TEST_FUNC constexpr bool holdsValue(const O& o, bool value)
{
  return o.has_value() && *o == value;
}

#if TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)
constexpr optional<int> kEmpty{};
constexpr optional<int> kZero{0};
constexpr optional<int> kFortyTwo{42};

// Emptiness carries over.
static_assert(!optional<bool>(kEmpty).has_value());
static_assert(!implicitlyConvert<optional<bool>>(kEmpty).has_value());
static_assert(!optional<bool>(optional<int>{}).has_value());
static_assert(!implicitlyConvert<optional<bool>>(optional<int>{}).has_value());
static_assert(!implicitlyConvert<optional<const bool>>(kEmpty).has_value());

// The value converts to bool.
static_assert(holdsValue(optional<bool>(kZero), false));
static_assert(holdsValue(implicitlyConvert<optional<bool>>(kZero), false));
static_assert(holdsValue(optional<bool>(optional<int>{0}), false));
static_assert(holdsValue(implicitlyConvert<optional<bool>>(optional<int>{0}), false));
static_assert(holdsValue(implicitlyConvert<optional<const bool>>(kZero), false));
static_assert(holdsValue(optional<bool>(kFortyTwo), true));
static_assert(holdsValue(implicitlyConvert<optional<bool>>(optional<int>{42}), true));

// FromAnything is constructed from the whole optional, even an empty one.
static_assert(optional<FromAnything>(kEmpty).has_value());
static_assert(!optional<FromAnything>(kEmpty)->fromInt);
#endif // TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)

// Converts to bool only from a non-const lvalue.
struct MutableToBool
{
  bool value;

  TEST_FUNC constexpr explicit operator bool() &
  {
    return value;
  }
};

template <class T>
TEST_FUNC constexpr void test_bool()
{
  // lvalue, empty, direct- and copy-initialization
  {
    const optional<int> o1{};
    optional<T> o2(o1);
    assert(!o2.has_value());
    optional<T> o3 = o1;
    assert(!o3.has_value());
  }

  // rvalue, empty, direct- and copy-initialization
  {
    optional<int> o1{};
    optional<T> o2(cuda::std::move(o1));
    assert(!o2.has_value());
    optional<int> o3{};
    optional<T> o4 = cuda::std::move(o3);
    assert(!o4.has_value());
  }

  // lvalue holding 0, direct- and copy-initialization
  {
    const optional<int> o1{0};
    optional<T> o2(o1);
    assert(o2.has_value());
    assert(!*o2);
    optional<T> o3 = o1;
    assert(o3.has_value());
    assert(!*o3);
  }

  // rvalue holding 0, direct- and copy-initialization
  {
    optional<int> o1{0};
    optional<T> o2(cuda::std::move(o1));
    assert(o2.has_value());
    assert(!*o2);
    optional<int> o3{0};
    optional<T> o4 = cuda::std::move(o3);
    assert(o4.has_value());
    assert(!*o4);
  }

  // non-zero value still converts to true
  {
    const optional<int> o1{42};
    optional<T> o2 = o1;
    assert(o2.has_value());
    assert(*o2);
  }
}

TEST_FUNC constexpr bool test()
{
  test_bool<bool>();
  test_bool<const bool>();

  // optional<U&> converts through the referent, which stays mutable when the optional is const
  {
    MutableToBool referent{false};
    const optional<MutableToBool&> o1{referent};
    optional<bool> o2(o1);
    assert(o2.has_value());
    assert(!*o2);
    const optional<MutableToBool&> o3{};
    optional<bool> o4(o3);
    assert(!o4.has_value());
  }

  // T = FromAnything is constructed from the whole optional, even an empty one
  {
    const optional<int> o1{};
    optional<FromAnything> o2(o1);
    assert(o2.has_value());
    assert(!o2->fromInt);
    optional<int> o3{};
    optional<FromAnything> o4(cuda::std::move(o3));
    assert(o4.has_value());
    assert(!o4->fromInt);
  }

  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif // TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)
  return 0;
}
