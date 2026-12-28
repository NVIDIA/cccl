//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// template <class _Iter>
// class __wrap_iter;
//
// cuda::std::pointer_traits and std::pointer_traits specializations

#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/memory>
#include <cuda/std/span>
#include <cuda/std/type_traits>

#if _CCCL_HAS_HOST_STD_LIB()
#  include <memory>
#endif // _CCCL_HAS_HOST_STD_LIB()

#include "test_macros.h"

template <class PointerTraits, class T>
TEST_FUNC constexpr bool test_traits()
{
  using WrapIter = cuda::std::__wrap_iter<T*>;
  static_assert(cuda::std::is_same_v<typename PointerTraits::pointer, WrapIter>);
  static_assert(cuda::std::is_same_v<typename PointerTraits::element_type, T>);
  static_assert(cuda::std::is_same_v<typename PointerTraits::difference_type, cuda::std::ptrdiff_t>);

  // Only the containers can construct a __wrap_iter from a pointer
  static_assert(cuda::std::is_same_v<typename cuda::std::span<T>::iterator, WrapIter>);
  T array[] = {0, 1, 2, 3, 4};
  cuda::std::span<T> sp{array};
  assert(PointerTraits::to_address(sp.begin()) == array);
  assert(PointerTraits::to_address(sp.end()) == array + 5);

  return true;
}

template <class T>
TEST_FUNC constexpr bool tests()
{
  test_traits<cuda::std::pointer_traits<cuda::std::__wrap_iter<T*>>, T>();
#if _CCCL_HAS_HOST_STD_LIB()
  test_traits<std::pointer_traits<cuda::std::__wrap_iter<T*>>, T>();
#endif // _CCCL_HAS_HOST_STD_LIB()

  return true;
}

int main(int, char**)
{
  tests<int>();
  tests<const int>();
  static_assert(tests<int>());
  static_assert(tests<const int>());

  return 0;
}
