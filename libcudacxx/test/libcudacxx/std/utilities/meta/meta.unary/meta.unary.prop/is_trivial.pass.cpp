//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// is_trivial is deprecated in C++26.
// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_IGNORE_DEPRECATED_API

// type_traits

// is_trivial

#include <cuda/std/type_traits>

#include "test_macros.h"

template <class T>
TEST_FUNC void test_is_trivial()
{
  static_assert(cuda::std::is_trivial<T>::value);
  static_assert(cuda::std::is_trivial<const T>::value);
  static_assert(cuda::std::is_trivial<volatile T>::value);
  static_assert(cuda::std::is_trivial<const volatile T>::value);
  static_assert(cuda::std::is_trivial_v<T>);
  static_assert(cuda::std::is_trivial_v<const T>);
  static_assert(cuda::std::is_trivial_v<volatile T>);
  static_assert(cuda::std::is_trivial_v<const volatile T>);
}

template <class T>
TEST_FUNC void test_is_not_trivial()
{
  static_assert(!cuda::std::is_trivial<T>::value);
  static_assert(!cuda::std::is_trivial<const T>::value);
  static_assert(!cuda::std::is_trivial<volatile T>::value);
  static_assert(!cuda::std::is_trivial<const volatile T>::value);
  static_assert(!cuda::std::is_trivial_v<T>);
  static_assert(!cuda::std::is_trivial_v<const T>);
  static_assert(!cuda::std::is_trivial_v<volatile T>);
  static_assert(!cuda::std::is_trivial_v<const volatile T>);
}

struct A
{};

class B
{
public:
  TEST_FUNC B();
};

int main(int, char**)
{
  test_is_trivial<int>();
  test_is_trivial<A>();

  test_is_not_trivial<int&>();
  test_is_not_trivial<volatile int&>();
  test_is_not_trivial<B>();

  return 0;
}
