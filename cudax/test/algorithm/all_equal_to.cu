//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/cmath>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/limits>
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

// Compares the low decimal digit only, and counts its calls.
struct same_last_digit
{
  int* calls;

  __host__ __device__ constexpr bool operator()(int x, int y) const
  {
    ++*calls;
    return x % 10 == y % 10;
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

template <class Range, class T>
_CCCL_CONCEPT can_call_range = _CCCL_REQUIRES_EXPR((Range, T), Range&& range, const T& value)(
  (cudax::ranges::all_equal_to(cuda::std::forward<Range>(range), value)));

// Values that can't be compared with the elements, and non-ranges, are rejected.
static_assert(can_call_range<cuda::std::span<int>, int>);
static_assert(can_call_range<cuda::std::span<int>, long>);
static_assert(!can_call_range<cuda::std::span<int>, item>);
static_assert(!can_call_range<cuda::std::span<item>, int>);
static_assert(!can_call_range<int, int>);

// `equality_only_a == equality_only_b` compiles, but the two types share no common reference, so they don't model
// equality_comparable_with, the requirement of the default predicate, ranges::equal_to.
struct equality_only_b
{
  int value;

  __host__ __device__ constexpr bool operator==(const equality_only_b& other) const
  {
    return value == other.value;
  }
  __host__ __device__ constexpr bool operator!=(const equality_only_b& other) const
  {
    return value != other.value;
  }
};

struct equality_only_a
{
  int value;

  __host__ __device__ constexpr bool operator==(const equality_only_a& other) const
  {
    return value == other.value;
  }
  __host__ __device__ constexpr bool operator!=(const equality_only_a& other) const
  {
    return value != other.value;
  }
  __host__ __device__ friend constexpr bool operator==(const equality_only_a& a, const equality_only_b& b)
  {
    return a.value == b.value;
  }
  __host__ __device__ friend constexpr bool operator==(const equality_only_b& b, const equality_only_a& a)
  {
    return a.value == b.value;
  }
  __host__ __device__ friend constexpr bool operator!=(const equality_only_a& a, const equality_only_b& b)
  {
    return a.value != b.value;
  }
  __host__ __device__ friend constexpr bool operator!=(const equality_only_b& b, const equality_only_a& a)
  {
    return a.value != b.value;
  }
};

static_assert(cuda::std::equality_comparable<equality_only_a>);
static_assert(cuda::std::equality_comparable<equality_only_b>);
static_assert(!cuda::std::equality_comparable_with<equality_only_a, equality_only_b>);

// Calls == directly, without ranges::equal_to's equality_comparable_with requirement.
struct plain_equal
{
  template <class T, class U>
  __host__ __device__ constexpr bool operator()(const T& t, const U& u) const
  {
    return t == u;
  }
};

template <class T>
_CCCL_CONCEPT can_compare_by_default = _CCCL_REQUIRES_EXPR((T), cuda::std::span<equality_only_a> range, const T& value)(
  (cudax::ranges::all_equal_to(range, value)));

template <class T>
_CCCL_CONCEPT can_compare_with_plain_equal =
  _CCCL_REQUIRES_EXPR((T), cuda::std::span<equality_only_a> range, const T& value)(
    (cudax::ranges::all_equal_to(range, value, plain_equal{})));

// Like ranges::contains, all_equal_to by default rejects types comparable only through ==; a predicate that calls ==
// accepts them.
static_assert(can_compare_by_default<equality_only_a>);
static_assert(!can_compare_by_default<equality_only_b>);
static_assert(can_compare_with_plain_equal<equality_only_b>);

// An algorithm may assign the predicate it is given, which reference members would forbid.
static_assert(
  cuda::std::copyable<cuda::experimental::ranges::__all_equal_to::__equals_value<cuda::std::ranges::equal_to, int>>);

__host__ __device__ constexpr bool test_all_equal_to()
{
  int sevens[] = {7, 7, 7};
  int mixed[]  = {7, 8, 7};

  // An empty range gives true, as all_of does.
  if (!cudax::ranges::all_equal_to(cuda::std::span<int>{}, 7))
  {
    return false;
  }
  if (!cudax::ranges::all_equal_to(sevens, 7) || cudax::ranges::all_equal_to(sevens, 8)
      || cudax::ranges::all_equal_to(mixed, 7))
  {
    return false;
  }

  // The iterator and sentinel overload agrees.
  if (!cudax::ranges::all_equal_to(sevens, sevens + 3, 7) || cudax::ranges::all_equal_to(mixed, mixed + 3, 7))
  {
    return false;
  }

  // A custom comparison is called as pred(element, value), once per element until one fails.
  int calls    = 0;
  int digits[] = {17, 27, 7};
  if (!cudax::ranges::all_equal_to(digits, 37, same_last_digit{&calls}) || calls != 3)
  {
    return false;
  }

  // The element is the first argument and the value the second.
  int small[] = {1, 2};
  if (!cudax::ranges::all_equal_to(small, 5, cuda::std::ranges::less{})
      || cudax::ranges::all_equal_to(small, 0, cuda::std::ranges::less{}))
  {
    return false;
  }

  // Each element is projected exactly once.
  for (int n = 0; n <= 3; ++n)
  {
    int calls = 0;
    if (cudax::ranges::all_equal_to(sevens, sevens + n, 7, cuda::std::ranges::equal_to{}, counting_identity{&calls})
          != true
        || calls != n)
    {
      return false;
    }
  }

  // The comparison sees the projected element.
  item items[] = {{7}, {7}};
  if (!cudax::ranges::all_equal_to(items, 7, cuda::std::ranges::equal_to{}, &item::value))
  {
    return false;
  }

  // An input range is read once, and the search stops at the first mismatch.
  int reads = 0;
  if (!cudax::ranges::all_equal_to(counting_input_iterator{sevens, &reads}, counting_input_sentinel{sevens + 3}, 7)
      || reads != 3)
  {
    return false;
  }
  reads = 0;
  if (cudax::ranges::all_equal_to(counting_input_iterator{mixed, &reads}, counting_input_sentinel{mixed + 3}, 7)
      || reads != 2)
  {
    return false;
  }
  return true;
}

__host__ __device__ bool test_all_equal_to_nan()
{
  // A NaN equals nothing, not even itself, so a NaN value or any NaN element makes the result false.
  const float nan     = cuda::std::numeric_limits<float>::quiet_NaN();
  float one_nan[]     = {nan};
  float two_nan[]     = {nan, nan};
  float one_and_nan[] = {1.0f, nan};
  float nan_and_one[] = {nan, 1.0f};
  float ones[]        = {1.0f, 1.0f};
  return cudax::ranges::all_equal_to(cuda::std::span<float>{}, nan) // no element to compare with the NaN
      && !cudax::ranges::all_equal_to(one_nan, nan) && !cudax::ranges::all_equal_to(two_nan, nan)
      && !cudax::ranges::all_equal_to(ones, nan) && !cudax::ranges::all_equal_to(one_and_nan, 1.0f)
      && !cudax::ranges::all_equal_to(nan_and_one, 1.0f) && cudax::ranges::all_equal_to(ones, 1.0f);
}

__global__ void test_all_equal_to_on_device()
{
  REQUIRE(test_all_equal_to());
  REQUIRE(test_all_equal_to_nan());
}

C2H_TEST("all_equal_to is true when every element compares equal to the value", "[algorithm]")
{
  static_assert(test_all_equal_to());
  REQUIRE(test_all_equal_to());
}

C2H_TEST("all_equal_to is false when the value or any element is NaN", "[algorithm]")
{
  REQUIRE(test_all_equal_to_nan());
}

C2H_TEST("all_equal_to works in device code", "[algorithm]")
{
  test_all_equal_to_on_device<<<1, 1>>>();
  REQUIRE_CUDART(cudaGetLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
}
