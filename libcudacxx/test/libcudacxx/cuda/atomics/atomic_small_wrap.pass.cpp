//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function from a __host__ __device__ __tile__ function is not allowed

// 8 and 16-bit atomics keep their value in a 32-bit word. After a wrapping fetch_add or fetch_sub, the bits above
// the type are not the extension of the value; compare_exchange, fetch_max and fetch_min must still act on the value.

#include <cuda/atomic>
#include <cuda/std/atomic>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

#include "test_macros.h"

template <class A, class T>
TEST_HOST_DEVICE_FUNC void test_compare_exchange(A& a)
{
  using L = cuda::std::numeric_limits<T>;

  // max + 1 wraps to min
  a.store(L::max());
  a.fetch_add(T(1));
  T expected = a.load();
  assert(expected == L::min());
  assert(a.compare_exchange_strong(expected, T(5)));
  assert(a.load() == T(5));

  // a sum that wraps into the negative range of a signed type
  a.store(T(L::max() / 2 + 1));
  a.fetch_add(T(L::max() / 2 + 1));
  expected = a.load();
  assert(a.compare_exchange_strong(expected, T(1)));
  assert(a.load() == T(1));

  // weak compare-exchange in a retry loop
  a.store(L::max());
  a.fetch_add(T(1));
  expected = a.load();
  while (!a.compare_exchange_weak(expected, T(expected + 1)))
  {
  }
  assert(a.load() == T(L::min() + 1));

  // a failed compare-exchange still reports the value
  a.store(L::max());
  a.fetch_add(T(1));
  expected = T(7);
  assert(!a.compare_exchange_strong(expected, T(1)));
  assert(expected == L::min());
}

template <class A, class T>
TEST_HOST_DEVICE_FUNC void test_min_max(A& a)
{
  using L = cuda::std::numeric_limits<T>;

  a.store(L::max());
  a.fetch_add(T(1));
  assert(a.fetch_max(T(5)) == L::min());
  assert(a.load() == T(5));

  a.store(L::max());
  a.fetch_add(T(1));
  assert(a.fetch_min(T(5)) == L::min());
  assert(a.load() == L::min());

  // min - 1 wraps to max
  a.store(L::min());
  a.fetch_sub(T(1));
  assert(a.fetch_max(T(5)) == L::max());
  assert(a.load() == L::max());

  a.store(L::min());
  a.fetch_sub(T(1));
  assert(a.fetch_min(T(5)) == L::max());
  assert(a.load() == T(5));
}

template <class T>
TEST_HOST_DEVICE_FUNC void test()
{
  {
    cuda::std::atomic<T> a{T(0)};
    test_compare_exchange<decltype(a), T>(a);
  }
  {
    cuda::atomic<T, cuda::thread_scope_device> a{T(0)};
    test_compare_exchange<decltype(a), T>(a);
    test_min_max<decltype(a), T>(a);
  }
  {
    cuda::atomic<T, cuda::thread_scope_system> a{T(0)};
    test_compare_exchange<decltype(a), T>(a);
    test_min_max<decltype(a), T>(a);
  }
}

int main(int, char**)
{
  test<int8_t>();
  test<uint8_t>();
  test<int16_t>();
  test<uint16_t>();
  test<char>();

  return 0;
}
