//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// type_traits

// is_convertible
#include <cuda/std/type_traits>

#include "test_macros.h"

template <class T, class U>
TEST_FUNC void test_is_convertible()
{
  static_assert((cuda::std::is_convertible<T, U>::value));
  static_assert((cuda::std::is_convertible<const T, U>::value));
  static_assert((cuda::std::is_convertible<T, const U>::value));
  static_assert((cuda::std::is_convertible<const T, const U>::value));
  static_assert((cuda::std::is_convertible_v<T, U>) );
  static_assert((cuda::std::is_convertible_v<const T, U>) );
  static_assert((cuda::std::is_convertible_v<T, const U>) );
  static_assert((cuda::std::is_convertible_v<const T, const U>) );
}

template <class T, class U>
TEST_FUNC void test_is_not_convertible()
{
  static_assert((!cuda::std::is_convertible<T, U>::value));
  static_assert((!cuda::std::is_convertible<const T, U>::value));
  static_assert((!cuda::std::is_convertible<T, const U>::value));
  static_assert((!cuda::std::is_convertible<const T, const U>::value));
  static_assert((!cuda::std::is_convertible_v<T, U>) );
  static_assert((!cuda::std::is_convertible_v<const T, U>) );
  static_assert((!cuda::std::is_convertible_v<T, const U>) );
  static_assert((!cuda::std::is_convertible_v<const T, const U>) );
}

using Function      = void();
using ConstFunction = void() const;
using Array         = char[1];

struct StringType
{
  TEST_FUNC StringType(const char*) {}
};

class NonCopyable
{
  TEST_FUNC NonCopyable(NonCopyable&);
};

template <typename T>
class CannotInstantiate
{
  enum
  {
    X = T::ThisExpressionWillBlowUp
  };
};

int main(int, char**)
{
  // void
  test_is_convertible<void, void>();
  test_is_not_convertible<void, Function>();
  test_is_not_convertible<void, Function&>();
  test_is_not_convertible<void, Function*>();
  test_is_not_convertible<void, Array>();
  test_is_not_convertible<void, Array&>();
  test_is_not_convertible<void, char>();
  test_is_not_convertible<void, char&>();
  test_is_not_convertible<void, char*>();
  test_is_not_convertible<char, void>();

  // Function
  test_is_not_convertible<Function, void>();
  test_is_not_convertible<Function, Function>();
  test_is_convertible<Function, Function&>();
  test_is_convertible<Function, Function*>();
  test_is_convertible<Function, Function* const>();

  static_assert((cuda::std::is_convertible<Function, Function&&>::value));

  test_is_not_convertible<Function, Array>();
  test_is_not_convertible<Function, Array&>();
  test_is_not_convertible<Function, char>();
  test_is_not_convertible<Function, char&>();
  test_is_not_convertible<Function, char*>();

  // Function&
  test_is_not_convertible<Function&, void>();
  test_is_not_convertible<Function&, Function>();
  test_is_convertible<Function&, Function&>();

  test_is_convertible<Function&, Function*>();
  test_is_not_convertible<Function&, Array>();
  test_is_not_convertible<Function&, Array&>();
  test_is_not_convertible<Function&, char>();
  test_is_not_convertible<Function&, char&>();
  test_is_not_convertible<Function&, char*>();

  // Function*
  test_is_not_convertible<Function*, void>();
  test_is_not_convertible<Function*, Function>();
  test_is_not_convertible<Function*, Function&>();
  test_is_convertible<Function*, Function*>();

  test_is_not_convertible<Function*, Array>();
  test_is_not_convertible<Function*, Array&>();
  test_is_not_convertible<Function*, char>();
  test_is_not_convertible<Function*, char&>();
  test_is_not_convertible<Function*, char*>();

  // Non-referenceable function type
  static_assert((!cuda::std::is_convertible<ConstFunction, Function>::value));
  static_assert((!cuda::std::is_convertible<ConstFunction, Function*>::value));
  static_assert((!cuda::std::is_convertible<ConstFunction, Function&>::value));
  static_assert((!cuda::std::is_convertible<ConstFunction, Function&&>::value));
  static_assert((!cuda::std::is_convertible<Function*, ConstFunction>::value));
  static_assert((!cuda::std::is_convertible<Function&, ConstFunction>::value));
  static_assert((!cuda::std::is_convertible<ConstFunction, ConstFunction>::value));
  static_assert((!cuda::std::is_convertible<ConstFunction, void>::value));

  // Array
  test_is_not_convertible<Array, void>();
  test_is_not_convertible<Array, Function>();
  test_is_not_convertible<Array, Function&>();
  test_is_not_convertible<Array, Function*>();
  test_is_not_convertible<Array, Array>();

  static_assert((!cuda::std::is_convertible<Array, Array&>::value));
  static_assert((cuda::std::is_convertible<Array, const Array&>::value));
#if !TEST_COMPILER(MSVC)
  // TODO: Unclear why this fails.
  static_assert((!cuda::std::is_convertible<Array, const volatile Array&>::value));
#endif // !TEST_COMPILER(MSVC)

  static_assert((!cuda::std::is_convertible<const Array, Array&>::value));
  static_assert((cuda::std::is_convertible<const Array, const Array&>::value));
  static_assert((!cuda::std::is_convertible<Array, volatile Array&>::value));

  static_assert((cuda::std::is_convertible<Array, Array&&>::value));
  static_assert((cuda::std::is_convertible<Array, const Array&&>::value));
#if !TEST_CUDA_COMPILER(NVRTC)
  // No idea why this fails under NVRTC.
  // TODO: File a compiler bug
  static_assert((cuda::std::is_convertible<Array, volatile Array&&>::value));
#endif // !TEST_CUDA_COMPILER(NVRTC)
  static_assert((cuda::std::is_convertible<Array, const volatile Array&&>::value));
  static_assert((cuda::std::is_convertible<const Array, const Array&&>::value));
  static_assert((!cuda::std::is_convertible<Array&, Array&&>::value));
  static_assert((!cuda::std::is_convertible<Array&&, Array&>::value));

  test_is_not_convertible<Array, char>();
  test_is_not_convertible<Array, char&>();

  static_assert((cuda::std::is_convertible<Array, char*>::value));
  static_assert((cuda::std::is_convertible<Array, const char*>::value));
  static_assert((cuda::std::is_convertible<Array, char* const>::value));
  static_assert((cuda::std::is_convertible<Array, char* const volatile>::value));

  static_assert((!cuda::std::is_convertible<const Array, char*>::value));
  static_assert((cuda::std::is_convertible<const Array, const char*>::value));

  static_assert((!cuda::std::is_convertible<char[42][42], char*>::value));
  static_assert((!cuda::std::is_convertible<char[][1], char*>::value));

  // Array&
  test_is_not_convertible<Array&, void>();
  test_is_not_convertible<Array&, Function>();
  test_is_not_convertible<Array&, Function&>();
  test_is_not_convertible<Array&, Function*>();
  test_is_not_convertible<Array&, Array>();

  static_assert((cuda::std::is_convertible<Array&, Array&>::value));
  static_assert((cuda::std::is_convertible<Array&, const Array&>::value));
  static_assert((!cuda::std::is_convertible<const Array&, Array&>::value));
  static_assert((cuda::std::is_convertible<const Array&, const Array&>::value));

  test_is_not_convertible<Array&, char>();
  test_is_not_convertible<Array&, char&>();

  static_assert((cuda::std::is_convertible<Array&, char*>::value));
  static_assert((cuda::std::is_convertible<Array&, const char*>::value));
  static_assert((!cuda::std::is_convertible<const Array&, char*>::value));
  static_assert((cuda::std::is_convertible<const Array&, const char*>::value));

  static_assert((cuda::std::is_convertible<Array, StringType>::value));
#if !TEST_COMPILER(MSVC) && !TEST_CUDA_COMPILER(NVRTC)
  // TODO: Investigate why this is failing.
  static_assert((cuda::std::is_convertible<char (&)[], StringType>::value));
#endif // !TEST_COMPILER(MSVC) && !TEST_CUDA_COMPILER(NVRTC)

  // char
  test_is_not_convertible<char, void>();
  test_is_not_convertible<char, Function>();
  test_is_not_convertible<char, Function&>();
  test_is_not_convertible<char, Function*>();
  test_is_not_convertible<char, Array>();
  test_is_not_convertible<char, Array&>();

  test_is_convertible<char, char>();

  static_assert((!cuda::std::is_convertible<char, char&>::value));
  static_assert((cuda::std::is_convertible<char, const char&>::value));
  static_assert((!cuda::std::is_convertible<const char, char&>::value));
  static_assert((cuda::std::is_convertible<const char, const char&>::value));

  // [dcl.init.ref]: a (const) volatile lvalue reference cannot bind to an rvalue.
  static_assert((!cuda::std::is_convertible<char, volatile char&>::value));
  static_assert((!cuda::std::is_convertible<char, const volatile char&>::value));
  static_assert((!cuda::std::is_convertible<char&&, volatile char&>::value));
  static_assert((!cuda::std::is_convertible<char&&, const volatile char&>::value));
  static_assert((!cuda::std::is_convertible<const char&&, const volatile char&>::value));
  static_assert((!cuda::std::is_convertible<volatile char&&, volatile char&>::value));
  static_assert((!cuda::std::is_convertible<volatile char&&, const volatile char&>::value));
  static_assert((!cuda::std::is_convertible_v<char&&, volatile char&>) );
  static_assert((!cuda::std::is_convertible_v<char&&, const volatile char&>) );
  static_assert((!cuda::std::is_convertible_v<const char&&, const volatile char&>) );
  static_assert((!cuda::std::is_convertible_v<volatile char&&, volatile char&>) );
  static_assert((!cuda::std::is_convertible_v<volatile char&&, const volatile char&>) );

  // Adding volatile to an lvalue reference is a valid conversion.
  static_assert((cuda::std::is_convertible<char&, volatile char&>::value));
  static_assert((cuda::std::is_convertible<volatile char&, volatile char&>::value));
  static_assert((cuda::std::is_convertible<char&, const volatile char&>::value));
  static_assert((cuda::std::is_convertible<volatile char&, const volatile char&>::value));
  static_assert((cuda::std::is_convertible_v<char&, volatile char&>) );
  static_assert((cuda::std::is_convertible_v<volatile char&, volatile char&>) );
  static_assert((cuda::std::is_convertible_v<char&, const volatile char&>) );
  static_assert((cuda::std::is_convertible_v<volatile char&, const volatile char&>) );

  // Rvalue references can bind to (const) volatile rvalue references.
  static_assert((cuda::std::is_convertible<char&&, char&&>::value));
  static_assert((cuda::std::is_convertible<char&&, const char&&>::value));
  static_assert((cuda::std::is_convertible<char&&, volatile char&&>::value));
  static_assert((cuda::std::is_convertible<char&&, const volatile char&&>::value));
  static_assert((cuda::std::is_convertible_v<char&&, volatile char&&>) );
  static_assert((cuda::std::is_convertible_v<char&&, const volatile char&&>) );
  static_assert((cuda::std::is_convertible_v<volatile char&&, volatile char&&>) );
  static_assert((cuda::std::is_convertible_v<volatile char&&, const volatile char&&>) );

  test_is_not_convertible<char, char*>();

  // char&
  test_is_not_convertible<char&, void>();
  test_is_not_convertible<char&, Function>();
  test_is_not_convertible<char&, Function&>();
  test_is_not_convertible<char&, Function*>();
  test_is_not_convertible<char&, Array>();
  test_is_not_convertible<char&, Array&>();

  test_is_convertible<char&, char>();

  static_assert((cuda::std::is_convertible<char&, char&>::value));
  static_assert((cuda::std::is_convertible<char&, const char&>::value));
  static_assert((!cuda::std::is_convertible<const char&, char&>::value));
  static_assert((cuda::std::is_convertible<const char&, const char&>::value));

  test_is_not_convertible<char&, char*>();

  // char*
  test_is_not_convertible<char*, void>();
  test_is_not_convertible<char*, Function>();
  test_is_not_convertible<char*, Function&>();
  test_is_not_convertible<char*, Function*>();
  test_is_not_convertible<char*, Array>();
  test_is_not_convertible<char*, Array&>();

  test_is_not_convertible<char*, char>();
  test_is_not_convertible<char*, char&>();

  static_assert((cuda::std::is_convertible<char*, char*>::value));
  static_assert((cuda::std::is_convertible<char*, const char*>::value));
  static_assert((!cuda::std::is_convertible<const char*, char*>::value));
  static_assert((cuda::std::is_convertible<const char*, const char*>::value));

  // NonCopyable
  static_assert((cuda::std::is_convertible<NonCopyable&, NonCopyable&>::value));
  static_assert((cuda::std::is_convertible<NonCopyable&, const NonCopyable&>::value));
  static_assert((cuda::std::is_convertible<NonCopyable&, const volatile NonCopyable&>::value));
  static_assert((cuda::std::is_convertible<NonCopyable&, volatile NonCopyable&>::value));
  static_assert((cuda::std::is_convertible<const NonCopyable&, const NonCopyable&>::value));
  static_assert((cuda::std::is_convertible<const NonCopyable&, const volatile NonCopyable&>::value));
  static_assert((cuda::std::is_convertible<volatile NonCopyable&, const volatile NonCopyable&>::value));
  static_assert((cuda::std::is_convertible<const volatile NonCopyable&, const volatile NonCopyable&>::value));
  static_assert((!cuda::std::is_convertible<const NonCopyable&, NonCopyable&>::value));
  // This test requires access control SFINAE which we only have on non-MSVC
  // compilers or when we are using the compiler builtin for
  // is_convertible.
  test_is_not_convertible<NonCopyable&, NonCopyable>();

  // Ensure that CannotInstantiate is not instantiated by is_convertible when it is not needed.
  // For example CannotInstantiate is instantiated as a part of ADL lookup for arguments of type CannotInstantiate*.
  static_assert((cuda::std::is_convertible<CannotInstantiate<int>*, CannotInstantiate<int>*>::value));

  return 0;
}
