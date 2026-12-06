//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// template<class Policy, class InputIterator, class OutputIterator, class T, class BinaryOp, class UnaryOp>
// OutputIterator transform_exclusive_scan(Policy policy,
//                                         InputIterator first,
//                                         InputIterator last,
//                                         OutputIterator result,
//                                         T init,
//                                         BinaryOp binary_op,
//                                         UnaryOp unary_op)

#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

#include <cuda/iterator>
#include <cuda/memory_pool>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <testing.cuh>
#include <utility.cuh>

#include "test_macros.h"

inline constexpr int size = 1000;

template <class T>
struct plus_two
{
  TEST_DEVICE_FUNC constexpr T operator()(const T val) const noexcept
  {
    return val + 2;
  }
};

struct sum_of_int
{
  TEST_DEVICE_FUNC constexpr int operator()(const int val) const noexcept
  { // Eulers sum with initial value and first element skipped, account for plus_two and start at one
    const plus_two<int> op{};
    return 42 + (op(val) * (op(val) - 1) / 2) - op(1);
  }
};

template <class Policy>
void test_exclusive_scan(
  const Policy& policy, const thrust::device_vector<int>& input, thrust::device_vector<int>& output)
{
  const cuda::transform_iterator expected{cuda::counting_iterator{1}, sum_of_int{}};
  { // empty should not access anything
    auto res = cuda::std::transform_exclusive_scan(
      policy,
      static_cast<int*>(nullptr),
      static_cast<int*>(nullptr),
      static_cast<int*>(nullptr),
      42,
      cuda::std::plus<int>{},
      plus_two<int>{});
    CHECK(res == nullptr);
  }

  { // same init type
    auto res = cuda::std::transform_exclusive_scan(
      policy, input.begin(), input.end(), output.begin(), 42, cuda::std::plus<int>{}, plus_two<int>{});
    CHECK(res == output.end());
    CHECK(cuda::std::equal(policy, output.begin(), output.end(), expected));
  }

  cuda::std::fill(policy, output.begin(), output.end(), -1);
  { // same init type, convertible binary op
    auto res = cuda::std::transform_exclusive_scan(
      policy, input.begin(), input.end(), output.begin(), 42, cuda::std::plus<long>{}, plus_two<int>{});
    CHECK(res == output.end());
    CHECK(cuda::std::equal(policy, output.begin(), output.end(), expected));
  }

  cuda::std::fill(policy, output.begin(), output.end(), -1);
  { // same init type, convertible binary op
    auto res = cuda::std::transform_exclusive_scan(
      policy, input.begin(), input.end(), output.begin(), 42, cuda::std::plus<int>{}, plus_two<long>{});
    CHECK(res == output.end());
    CHECK(cuda::std::equal(policy, output.begin(), output.end(), expected));
  }

  cuda::std::fill(policy, output.begin(), output.end(), -1);
  { // different init type
    auto res = cuda::std::transform_exclusive_scan(
      policy, input.begin(), input.end(), output.begin(), short{42}, cuda::std::plus<int>{}, plus_two<int>{});
    CHECK(res == output.end());
    CHECK(cuda::std::equal(policy, output.begin(), output.end(), expected));
  }

  cuda::std::fill(policy, output.begin(), output.end(), -1);
  { // different init type, convertible binary op
    auto res = cuda::std::transform_exclusive_scan(
      policy, input.begin(), input.end(), output.begin(), short{42}, cuda::std::plus<long>{}, plus_two<int>{});
    CHECK(res == output.end());
    CHECK(cuda::std::equal(policy, output.begin(), output.end(), expected));
  }

  cuda::std::fill(policy, output.begin(), output.end(), -1);
  { // different init type, convertible binary op
    auto res = cuda::std::transform_exclusive_scan(
      policy, input.begin(), input.end(), output.begin(), short{42}, cuda::std::plus<int>{}, plus_two<long>{});
    CHECK(res == output.end());
    CHECK(cuda::std::equal(policy, output.begin(), output.end(), expected));
  }

  cuda::std::fill(policy, output.begin(), output.end(), -1);
  { // different input type
    auto res = cuda::std::transform_exclusive_scan(
      policy,
      cuda::counting_iterator{short{1}},
      cuda::counting_iterator{short{size + 1}},
      output.begin(),
      42,
      cuda::std::plus<int>{},
      plus_two<int>{});
    CHECK(res == output.end());
    CHECK(cuda::std::equal(policy, output.begin(), output.end(), expected));
  }

  cuda::std::fill(policy, output.begin(), output.end(), -1);
  { // different init type
    auto res = cuda::std::transform_exclusive_scan(
      policy,
      cuda::counting_iterator{short{1}},
      cuda::counting_iterator{short{size + 1}},
      output.begin(),
      short{42},
      cuda::std::plus<int>{},
      plus_two<int>{});
    CHECK(res == output.end());
    CHECK(cuda::std::equal(policy, output.begin(), output.end(), expected));
  }

  cuda::std::fill(policy, output.begin(), output.end(), -1);
  { // different init type
    auto res = cuda::std::transform_exclusive_scan(
      policy,
      cuda::counting_iterator{short{1}},
      cuda::counting_iterator{short{size + 1}},
      output.begin(),
      short{42},
      cuda::std::plus<long>{},
      plus_two<int>{});
    CHECK(res == output.end());
    CHECK(cuda::std::equal(policy, output.begin(), output.end(), expected));
  }

  cuda::std::fill(policy, output.begin(), output.end(), -1);
  { // different init type
    auto res = cuda::std::transform_exclusive_scan(
      policy,
      cuda::counting_iterator{short{1}},
      cuda::counting_iterator{short{size + 1}},
      output.begin(),
      short{42},
      cuda::std::plus<int>{},
      plus_two<long>{});
    CHECK(res == output.end());
    CHECK(cuda::std::equal(policy, output.begin(), output.end(), expected));
  }
  cuda::std::fill(policy, output.begin(), output.end(), -1);
  { // wide iterator difference type
    using value_type = cuda::std::int64_t;

    const cuda::counting_iterator first{value_type{1}};
    const auto last = first + size;

    static_assert(sizeof(decltype(last - first)) > sizeof(cuda::std::uint32_t));

    auto res = cuda::std::transform_exclusive_scan(
      policy, first, last, output.begin(), 42, cuda::std::plus<int>{}, plus_two<int>{});

    CHECK(res == output.end());
    CHECK(cuda::std::equal(policy, output.begin(), output.end(), expected));
  }
}

C2H_TEST("cuda::std::transform_exclusive_scan(Iter1, Iter1, Iter2, Init)", "[parallel algorithm]")
{
  thrust::device_vector<int> input(size);
  thrust::device_vector<int> output(size);
  thrust::sequence(input.begin(), input.end(), 1);

  SECTION("with default stream")
  {
    const auto policy = cuda::execution::gpu;
    test_exclusive_scan(policy, input, output);
  }

  SECTION("with provided stream")
  {
    const cuda::stream stream{cuda::device_ref{0}};
    const auto policy = cuda::execution::gpu.with(cuda::get_stream, stream);
    test_exclusive_scan(policy, input, output);
  }

  SECTION("with provided memory_resource")
  {
    cuda::device_memory_pool_ref device_resource = cuda::device_default_memory_pool(cuda::device_ref{0});
    const auto policy = cuda::execution::gpu.with(cuda::mr::get_memory_resource, device_resource);
    test_exclusive_scan(policy, input, output);
  }

  SECTION("with provided stream and memory_resource")
  {
    const cuda::stream stream{cuda::device_ref{0}};
    cuda::device_memory_pool_ref device_resource = cuda::device_default_memory_pool(stream.device());
    const auto policy =
      cuda::execution::gpu.with(cuda::get_stream, stream).with(cuda::mr::get_memory_resource, device_resource);
    test_exclusive_scan(policy, input, output);
  }
}

template <class Expected, class Count>
void test_offset_dispatch(Count count)
{
  int calls = 0;

  cuda::std::execution::__pstl_dispatch_exclusive_scan_offset(count, [&](auto selected_count) {
    ++calls;
    CHECK((cuda::std::is_same_v<decltype(selected_count), Expected>) );
    CHECK(static_cast<Count>(selected_count) == count);
  });

  CHECK(calls == 1);
}

C2H_TEST("Exclusive scan offset dispatch", "[parallel algorithm]")
{
  using u32 = cuda::std::uint32_t;
  using i32 = cuda::std::int32_t;
  using i64 = cuda::std::int64_t;
  using u64 = cuda::std::uint64_t;

  constexpr i64 max_u32 = (cuda::std::numeric_limits<u32>::max)();

  // Preserve existing narrow count types.
  test_offset_dispatch<i32>(i32{1000});
  test_offset_dispatch<u32>(u32{1000});

  // Narrow representable wide counts.
  test_offset_dispatch<u32>(i64{0});
  test_offset_dispatch<u32>(i64{1});
  test_offset_dispatch<u32>(i64{1000});
  test_offset_dispatch<u32>(i64{268435456});
  test_offset_dispatch<u32>(i64{2147483647});
  test_offset_dispatch<u32>(i64{2147483648});
  test_offset_dispatch<u32>(max_u32 - 1);
  test_offset_dispatch<u32>(max_u32);

  // Preserve wide counts outside the 32-bit unsigned range.
  test_offset_dispatch<i64>(i64{-1});
  test_offset_dispatch<i64>((cuda::std::numeric_limits<i64>::min)());
  test_offset_dispatch<i64>(max_u32 + 1);
  test_offset_dispatch<i64>(max_u32 + 2);
  test_offset_dispatch<i64>((cuda::std::numeric_limits<i64>::max)());

  // Cover unsigned wide counts as well.
  test_offset_dispatch<u32>(static_cast<u64>(max_u32));
  test_offset_dispatch<u64>(static_cast<u64>(max_u32) + 1);
  test_offset_dispatch<u64>((cuda::std::numeric_limits<u64>::max)());
}
