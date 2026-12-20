//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// template<class Policy, class InputIterator, class BinaryPredicate>
// InputIterator adjacent_find(Policy policy,
//                             InputIterator first,
//                             InputIterator last,
//                             BinaryPredicate pred)

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/sequence.h>

#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/algorithm>
#include <cuda/std/execution>
#include <cuda/stream>

#include <testing.cuh>

#include "test_iterators.h"

inline constexpr int size = 1000;

template <class Policy>
void test_adjacent_find(const Policy& policy, const thrust::device_vector<int>& input)
{
  { // empty should not access anything
    auto res = cuda::std::adjacent_find(policy, static_cast<int*>(nullptr), static_cast<int*>(nullptr));
    CHECK(res == static_cast<int*>(nullptr));
  }

  {
    auto res = cuda::std::adjacent_find(policy, input.begin(), input.end());
    CHECK(*res == *(input.begin() + 41));
  }

  { // no adjacent equal elements returns last
    auto res = cuda::std::adjacent_find(policy, input.begin(), input.begin() + 41);
    CHECK(res == input.begin() + 41);
  }

  { // non contiguous input
    auto* inptr = thrust::raw_pointer_cast(input.data());
    auto res    = cuda::std::adjacent_find(policy, random_access_iterator{inptr}, random_access_iterator{inptr + size});
    CHECK(res == random_access_iterator{inptr + 41});
  }
}

C2H_TEST("cuda::std::adjacent_find(Iter, Iter)", "[parallel algorithm]")
{
  thrust::device_vector<int> input(size);
  thrust::sequence(input.begin(), input.end(), 1);
  input[42] = 42;

  SECTION("with default stream")
  {
    const auto policy = cuda::execution::gpu;
    test_adjacent_find(policy, input);
  }

  SECTION("with provided stream")
  {
    const cuda::stream stream{cuda::device_ref{0}};
    const auto policy = cuda::execution::gpu.with(cuda::get_stream, stream);
    test_adjacent_find(policy, input);
  }

  SECTION("with provided memory_resource")
  {
    cuda::device_memory_pool_ref device_resource = cuda::device_default_memory_pool(cuda::device_ref{0});
    const auto policy = cuda::execution::gpu.with(cuda::mr::get_memory_resource, device_resource);
    test_adjacent_find(policy, input);
  }

  SECTION("with provided stream and memory_resource")
  {
    const cuda::stream stream{cuda::device_ref{0}};
    cuda::device_memory_pool_ref device_resource = cuda::device_default_memory_pool(stream.device());
    const auto policy =
      cuda::execution::gpu.with(cuda::get_stream, stream).with(cuda::mr::get_memory_resource, device_resource);
    test_adjacent_find(policy, input);
  }
}
