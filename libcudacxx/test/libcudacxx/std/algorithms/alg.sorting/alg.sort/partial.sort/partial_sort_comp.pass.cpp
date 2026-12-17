//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// CONSTEXPR_STEPS: 15000000

// <algorithm>

// template<RandomAccessIterator Iter, StrictWeakOrder<auto, Iter::value_type> Compare>
//   requires ShuffleIterator<Iter>
//         && CopyConstructible<Compare>
//   constexpr void  // constexpr in C++20
//   partial_sort(Iter first, Iter middle, Iter last, Compare comp);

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
  int orig[15] = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9};
  T work[15]   = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9};
  for (int n = 0; n < 15; ++n)
  {
    for (int m = 0; m <= n; ++m)
    {
      cuda::std::partial_sort(Iter(work), Iter(work + m), Iter(work + n), cuda::std::greater<T>());
      assert(cuda::std::is_sorted(work, work + m, cuda::std::greater<T>()));
      assert(cuda::std::is_permutation(work, work + n, orig));
      // No element in the unsorted portion is greater than any element in the sorted portion.
      for (int i = m; i < n; ++i)
      {
        assert(m == 0 || !(work[i] > work[m - 1]));
      }
      cuda::std::copy(orig, orig + 15, work);
    }
  }

  {
    T input[] = {3, 4, 2, 5, 1};
    cuda::std::partial_sort(Iter(input), Iter(input + 3), Iter(input + 5), cuda::std::greater<T>());
    assert(input[0] == 5);
    assert(input[1] == 4);
    assert(input[2] == 3);
    assert(input[3] + input[4] == 1 + 2);
  }
}

_CCCL_EXEC_CHECK_DISABLE
TEST_FUNC constexpr bool test()
{
  int i = 42;
  cuda::std::partial_sort(&i, &i, &i, cuda::std::greater<int>()); // no-op
  assert(i == 42);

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
#ifdef _CCCL_BUILTIN_IS_CONSTANT_EVALUATED
  static_assert(test());
#endif // _CCCL_BUILTIN_IS_CONSTANT_EVALUATED

  return 0;
}
