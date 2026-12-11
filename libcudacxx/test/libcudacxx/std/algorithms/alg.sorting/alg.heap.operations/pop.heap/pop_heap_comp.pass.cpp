//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <algorithm>

// template<RandomAccessIterator Iter>
//   requires ShuffleIterator<Iter> && LessThanComparable<Iter::value_type>
//   constexpr void  // constexpr in C++20
//   pop_heap(Iter first, Iter last, Compare comp);

#include <cuda/std/algorithm>
#include <cuda/std/cassert>
#include <cuda/std/functional>

#include <nv/target>

#include "MoveOnly.h"
#include "test_iterators.h"
#include "test_macros.h"

_CCCL_EXEC_CHECK_DISABLE
template <class T, class Iter>
TEST_FUNC constexpr void test()
{
  T orig[15] = {1, 1, 2, 3, 3, 8, 4, 6, 5, 5, 5, 9, 9, 7, 9};
  T work[15] = {1, 1, 2, 3, 3, 8, 4, 6, 5, 5, 5, 9, 9, 7, 9};
  assert(cuda::std::is_heap(orig, orig + 15, cuda::std::greater<T>()));
  for (int i = 15; i >= 1; --i)
  {
    cuda::std::pop_heap(Iter(work), Iter(work + i), cuda::std::greater<T>());
    assert(cuda::std::is_heap(work, work + i - 1, cuda::std::greater<T>()));
    assert(cuda::std::min_element(work, work + i - 1) == work);
    assert(cuda::std::is_permutation(work, work + 15, orig));
  }
  assert(cuda::std::is_sorted(work, work + 15, cuda::std::greater<T>()));

  {
    T input[] = {1, 2, 5, 4, 3};
    assert(cuda::std::is_heap(input, input + 5, cuda::std::greater<T>()));
    cuda::std::pop_heap(Iter(input), Iter(input + 5), cuda::std::greater<T>());
    assert(input[4] == 1);
    cuda::std::pop_heap(Iter(input), Iter(input + 4), cuda::std::greater<T>());
    assert(input[3] == 2);
    cuda::std::pop_heap(Iter(input), Iter(input + 3), cuda::std::greater<T>());
    assert(input[2] == 3);
    cuda::std::pop_heap(Iter(input), Iter(input + 2), cuda::std::greater<T>());
    assert(input[1] == 4);
    cuda::std::pop_heap(Iter(input), Iter(input + 1), cuda::std::greater<T>());
    assert(input[0] == 5);
  }
}

_CCCL_EXEC_CHECK_DISABLE
TEST_FUNC constexpr bool test()
{
  test<int, random_access_iterator<int*>>();
  test<int, int*>();
  test<MoveOnly, random_access_iterator<MoveOnly*>>();
  test<MoveOnly, MoveOnly*>();

#if !TEST_CUDA_COMPILER(NVRTC)
  NV_IF_TARGET(NV_IS_HOST, (test<int, host_only_iterator<int*>>();))
#endif // !TEST_CUDA_COMPILER(NVRTC)
#if TEST_CUDA_COMPILATION() && !defined(CCCL_FORCE_TILE_TESTS)
  NV_IF_TARGET(NV_IS_DEVICE, (test<int, device_only_iterator<int*>>();))
#endif // TEST_CUDA_COMPILATION() && !CCCL_FORCE_TILE_TESTS

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
