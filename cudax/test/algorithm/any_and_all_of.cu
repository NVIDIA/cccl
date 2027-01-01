//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/ranges>
#include <cuda/std/span>

#include <cuda/experimental/algorithm.cuh>

#include <c2h/catch2_test_helper.h>

namespace cudax = cuda::experimental;

// A single-pass iterator that counts how many elements it reads.
struct counting_input_iterator
{
  using iterator_concept = cuda::std::input_iterator_tag;
  using value_type       = int;
  using difference_type  = cuda::std::ptrdiff_t;

  int* ptr;
  int* reads;

  __host__ __device__ constexpr int operator*() const
  {
    ++*reads;
    return *ptr;
  }
  __host__ __device__ constexpr counting_input_iterator& operator++()
  {
    ++ptr;
    return *this;
  }
  __host__ __device__ constexpr void operator++(int)
  {
    ++ptr;
  }
};

struct counting_input_sentinel
{
  int* end;

  __host__ __device__ friend constexpr bool operator==(const counting_input_iterator& it, counting_input_sentinel s)
  {
    return it.ptr == s.end;
  }
#if _CCCL_STD_VER <= 2017
  __host__ __device__ friend constexpr bool operator==(counting_input_sentinel s, const counting_input_iterator& it)
  {
    return it.ptr == s.end;
  }
  __host__ __device__ friend constexpr bool operator!=(const counting_input_iterator& it, counting_input_sentinel s)
  {
    return it.ptr != s.end;
  }
  __host__ __device__ friend constexpr bool operator!=(counting_input_sentinel s, const counting_input_iterator& it)
  {
    return it.ptr != s.end;
  }
#endif // _CCCL_STD_VER <= 2017
};

static_assert(cuda::std::input_iterator<counting_input_iterator>);
static_assert(!cuda::std::forward_iterator<counting_input_iterator>);
static_assert(cuda::std::sentinel_for<counting_input_sentinel, counting_input_iterator>);

struct is_positive
{
  __host__ __device__ constexpr bool operator()(int x) const
  {
    return x > 0;
  }
};

// Counts its calls.
struct counting_identity
{
  int* calls;

  __host__ __device__ constexpr int operator()(int x) const
  {
    ++*calls;
    return x;
  }
};

struct item
{
  int value;
};

template <class Range, class Pred>
_CCCL_CONCEPT can_call_range = _CCCL_REQUIRES_EXPR((Range, Pred), Range&& range, Pred pred)(
  (cudax::ranges::any_and_all_of(cuda::std::forward<Range>(range), pred)));

// Ranges of elements the predicate can't take, non-ranges, and non-predicates are rejected.
static_assert(can_call_range<cuda::std::span<int>, is_positive>);
static_assert(!can_call_range<cuda::std::span<item>, is_positive>);
static_assert(!can_call_range<int, is_positive>);
static_assert(!can_call_range<cuda::std::span<int>, int>);

__host__ __device__ constexpr bool test_any_and_all_of()
{
  int positive[] = {1, 2, 3};
  int mixed[]    = {1, -2, 3};

  // An empty range gives false, unlike all_of.
  if (cudax::ranges::any_and_all_of(cuda::std::span<int>{}, is_positive{}))
  {
    return false;
  }
  if (!cudax::ranges::any_and_all_of(positive, is_positive{}) || cudax::ranges::any_and_all_of(mixed, is_positive{}))
  {
    return false;
  }

  // The iterator and sentinel overload agrees.
  if (!cudax::ranges::any_and_all_of(positive, positive + 3, is_positive{})
      || cudax::ranges::any_and_all_of(positive, positive, is_positive{}))
  {
    return false;
  }

  // Each element is projected exactly once.
  for (int n = 0; n <= 3; ++n)
  {
    int calls = 0;
    if (cudax::ranges::any_and_all_of(positive, positive + n, is_positive{}, counting_identity{&calls}) != (n > 0)
        || calls != n)
    {
      return false;
    }
  }

  // The predicate sees the projected element.
  item items[] = {{1}, {2}};
  if (!cudax::ranges::any_and_all_of(items, is_positive{}, &item::value))
  {
    return false;
  }

  // An input range is read once, and the search stops at the first failure.
  int reads = 0;
  if (!cudax::ranges::any_and_all_of(
        counting_input_iterator{positive, &reads}, counting_input_sentinel{positive + 3}, is_positive{})
      || reads != 3)
  {
    return false;
  }
  reads = 0;
  if (cudax::ranges::any_and_all_of(
        counting_input_iterator{mixed, &reads}, counting_input_sentinel{mixed + 3}, is_positive{})
      || reads != 2)
  {
    return false;
  }
  reads = 0;
  if (cudax::ranges::any_and_all_of(
        counting_input_iterator{mixed, &reads}, counting_input_sentinel{mixed}, is_positive{})
      || reads != 0)
  {
    return false;
  }
  return true;
}

__global__ void test_any_and_all_of_on_device()
{
  REQUIRE(test_any_and_all_of());
}

C2H_TEST("any_and_all_of is true for a non-empty range whose elements all match", "[algorithm]")
{
  static_assert(test_any_and_all_of());
  REQUIRE(test_any_and_all_of());
}

C2H_TEST("any_and_all_of works in device code", "[algorithm]")
{
  test_any_and_all_of_on_device<<<1, 1>>>();
  REQUIRE_CUDART(cudaGetLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
}
