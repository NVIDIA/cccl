//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// LWG 3836: expected<bool, E1> conversion constructor expected(const expected<U, G>&) should take precedence
// over expected(U&&) with operator bool.
//
//  template<class U, class G>
//    constexpr explicit(see below) expected(const expected<U, G>&);
//  template<class U, class G>
//    constexpr explicit(see below) expected(expected<U, G>&&);
//
// Constraints: [...] if T is not cv bool, converts-from-any-cvref<T, expected<U, G>> is false; [...]
//
//  template<class U = T>
//    constexpr explicit(!is_convertible_v<U, T>) expected(U&& v);
//
// Constraints: [...] if T is cv bool, remove_cvref_t<U> is not a specialization of expected.

#include <cuda/std/cassert>
#include <cuda/std/expected>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

// expected<int, int> converts implicitly to expected<bool, int> because int converts implicitly to bool.
static_assert(cuda::std::is_convertible_v<cuda::std::expected<int, int>&, cuda::std::expected<bool, int>>);
static_assert(cuda::std::is_convertible_v<const cuda::std::expected<int, int>&, cuda::std::expected<bool, int>>);
static_assert(cuda::std::is_convertible_v<cuda::std::expected<int, int>&&, cuda::std::expected<bool, int>>);
static_assert(cuda::std::is_convertible_v<const cuda::std::expected<int, int>&&, cuda::std::expected<bool, int>>);

// expected(U&&) does not accept an expected when T is bool. The converting constructor is not viable here because
// E is not constructible from int, so nothing is.
struct NotFromInt
{};
static_assert(!cuda::std::is_constructible_v<cuda::std::expected<bool, NotFromInt>, cuda::std::expected<int, int>&>);
static_assert(!cuda::std::is_constructible_v<cuda::std::expected<bool, NotFromInt>, cuda::std::expected<int, int>>);

// A T other than bool that is constructible from any expected still takes the value constructor.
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

template <class E>
TEST_FUNC constexpr bool holdsError(const E& e, int error)
{
  return !e.has_value() && e.error() == error;
}

template <class E>
TEST_FUNC constexpr bool holdsValue(const E& e, bool value)
{
  return e.has_value() && *e == value;
}

#if TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)
using ExpectedInt  = cuda::std::expected<int, int>;
using ExpectedBool = cuda::std::expected<bool, int>;

constexpr ExpectedInt kError(cuda::std::unexpect, 5);
constexpr ExpectedInt kZero(0);
constexpr ExpectedInt kFortyTwo(42);

// The error carries over.
static_assert(holdsError(ExpectedBool(kError), 5));
static_assert(holdsError(implicitlyConvert<ExpectedBool>(kError), 5));
static_assert(holdsError(ExpectedBool(ExpectedInt(cuda::std::unexpect, 5)), 5));
static_assert(holdsError(implicitlyConvert<ExpectedBool>(ExpectedInt(cuda::std::unexpect, 5)), 5));

// The value converts to bool.
static_assert(holdsValue(ExpectedBool(kZero), false));
static_assert(holdsValue(implicitlyConvert<ExpectedBool>(kZero), false));
static_assert(holdsValue(ExpectedBool(ExpectedInt(0)), false));
static_assert(holdsValue(implicitlyConvert<ExpectedBool>(ExpectedInt(0)), false));
static_assert(holdsValue(ExpectedBool(kFortyTwo), true));
static_assert(holdsValue(implicitlyConvert<ExpectedBool>(ExpectedInt(42)), true));

// FromAnything is constructed from the whole expected, even one holding an error.
static_assert(cuda::std::expected<FromAnything, int>(kError).has_value());
static_assert(!cuda::std::expected<FromAnything, int>(kError)->fromInt);
#endif // TEST_STD_VER > 2017 && defined(_CCCL_BUILTIN_ADDRESSOF)

TEST_FUNC TEST_CONSTEXPR_CXX20 bool test()
{
  // lvalue holding an error, direct- and copy-initialization
  {
    const cuda::std::expected<int, int> e1(cuda::std::unexpect, 5);
    cuda::std::expected<bool, int> e2(e1);
    assert(!e2.has_value());
    assert(e2.error() == 5);
    cuda::std::expected<bool, int> e3 = e1;
    assert(!e3.has_value());
    assert(e3.error() == 5);
  }

  // rvalue holding an error, direct- and copy-initialization
  {
    cuda::std::expected<int, int> e1(cuda::std::unexpect, 5);
    cuda::std::expected<bool, int> e2(cuda::std::move(e1));
    assert(!e2.has_value());
    assert(e2.error() == 5);
    cuda::std::expected<int, int> e3(cuda::std::unexpect, 6);
    cuda::std::expected<bool, int> e4 = cuda::std::move(e3);
    assert(!e4.has_value());
    assert(e4.error() == 6);
  }

  // lvalue holding 0, direct- and copy-initialization
  {
    const cuda::std::expected<int, int> e1(0);
    cuda::std::expected<bool, int> e2(e1);
    assert(e2.has_value());
    assert(!e2.value());
    cuda::std::expected<bool, int> e3 = e1;
    assert(e3.has_value());
    assert(!e3.value());
  }

  // rvalue holding 0, direct- and copy-initialization
  {
    cuda::std::expected<int, int> e1(0);
    cuda::std::expected<bool, int> e2(cuda::std::move(e1));
    assert(e2.has_value());
    assert(!e2.value());
    cuda::std::expected<int, int> e3(0);
    cuda::std::expected<bool, int> e4 = cuda::std::move(e3);
    assert(e4.has_value());
    assert(!e4.value());
  }

  // non-zero value still converts to true
  {
    const cuda::std::expected<int, int> e1(42);
    cuda::std::expected<bool, int> e2 = e1;
    assert(e2.has_value());
    assert(e2.value());
  }

  // expected<bool, G> holding false, with a different error type
  {
    struct BaseError
    {};
    struct DerivedError : BaseError
    {};

    cuda::std::expected<bool, DerivedError> e1(false);
    cuda::std::expected<bool, BaseError> e2(e1);
    assert(e2.has_value());
    assert(!e2.value());
    cuda::std::expected<bool, BaseError> e3(cuda::std::move(e1));
    assert(e3.has_value());
    assert(!e3.value());
  }

  // T = FromAnything is constructed from the whole expected, even one holding an error
  {
    const cuda::std::expected<int, int> e1(cuda::std::unexpect, 5);
    cuda::std::expected<FromAnything, int> e2(e1);
    assert(e2.has_value());
    assert(!e2.value().fromInt);
    cuda::std::expected<int, int> e3(cuda::std::unexpect, 5);
    cuda::std::expected<FromAnything, int> e4(cuda::std::move(e3));
    assert(e4.has_value());
    assert(!e4.value().fromInt);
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
