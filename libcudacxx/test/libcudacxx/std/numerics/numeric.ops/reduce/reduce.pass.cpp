//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <numeric>

// Became constexpr in C++20
// template<class InputIterator>
//     typename iterator_traits<InputIterator>::value_type
//     reduce(InputIterator first, InputIterator last);

#include <cuda/std/cassert>
#include <cuda/std/numeric>

#include <nv/target>

#include "test_iterators.h"
#include "test_macros.h"

_CCCL_EXEC_CHECK_DISABLE
template <class Iter, class T>
TEST_FUNC constexpr void test(Iter first, Iter last, T x)
{
  static_assert(cuda::std::is_same<typename cuda::std::iterator_traits<decltype(first)>::value_type,
                                   decltype(cuda::std::reduce(first, last))>::value);
  assert(cuda::std::reduce(first, last) == x);
}

_CCCL_EXEC_CHECK_DISABLE
template <class Iter>
TEST_FUNC constexpr void test()
{
  int ia[]    = {1, 2, 3, 4, 5, 6};
  unsigned sa = sizeof(ia) / sizeof(ia[0]);
  test(Iter(ia), Iter(ia), 0);
  test(Iter(ia), Iter(ia + 1), 1);
  test(Iter(ia), Iter(ia + 2), 3);
  test(Iter(ia), Iter(ia + sa), 21);
}

_CCCL_EXEC_CHECK_DISABLE
template <typename T>
TEST_FUNC constexpr void test_return_type()
{
  T* p = nullptr;
  unused(p);
  static_assert(cuda::std::is_same<T, decltype(cuda::std::reduce(p, p))>::value);
}

_CCCL_EXEC_CHECK_DISABLE
TEST_FUNC constexpr bool test()
{
  test_return_type<char>();
  test_return_type<int>();
  test_return_type<unsigned long>();
  test_return_type<float>();
  test_return_type<double>();

  test<cpp17_input_iterator<const int*>>();
  test<forward_iterator<const int*>>();
  test<bidirectional_iterator<const int*>>();
  test<random_access_iterator<const int*>>();
  test<const int*>();

#if !TEST_CUDA_COMPILER(NVRTC)
  NV_IF_TARGET(NV_IS_HOST, (test<host_only_iterator<const int*>>();))
#endif // !TEST_CUDA_COMPILER(NVRTC)
#if TEST_CUDA_COMPILATION() && !defined(CCCL_FORCE_TILE_TESTS)
  NV_IF_TARGET(NV_IS_DEVICE, (test<device_only_iterator<const int*>>();))
#endif // TEST_CUDA_COMPILATION() && !CCCL_FORCE_TILE_TESTS

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
