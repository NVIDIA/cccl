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
#include <cuda/std/limits>
#include <cuda/std/ranges>
#include <cuda/std/span>

#include <cuda/experimental/algorithm.cuh>

#include <string>
#include <utility>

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

// Whether two values differ by at most one: a tolerance, which isn't transitive.
struct within_one
{
  __host__ __device__ constexpr bool operator()(int x, int y) const
  {
    return x - y <= 1 && y - x <= 1;
  }
};

// Records the arguments of each call.
struct recorder
{
  int (*calls)[2];
  int* count;

  __host__ __device__ constexpr bool operator()(int x, int y) const
  {
    calls[*count][0] = x;
    calls[*count][1] = y;
    ++*count;
    return true;
  }
};

struct item
{
  int value;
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

struct always_four
{
  __host__ __device__ constexpr int operator()(int) const
  {
    return 4;
  }
};

template <class Range>
_CCCL_CONCEPT can_call_range =
  _CCCL_REQUIRES_EXPR((Range), Range&& range)((cudax::ranges::all_equal(cuda::std::forward<Range>(range))));

// Input-only ranges, elements that can't be compared, and non-ranges are rejected.
static_assert(can_call_range<cuda::std::span<int>>);
static_assert(!can_call_range<cuda::std::ranges::subrange<counting_input_iterator, counting_input_sentinel>>);
static_assert(!can_call_range<cuda::std::span<item>>);
static_assert(!can_call_range<int>);

// An algorithm may assign the predicate it is given, which reference members would forbid.
static_assert(
  cuda::std::copyable<cuda::experimental::ranges::__all_equal::__equals_front<cuda::std::ranges::equal_to, const int>>);

__host__ __device__ constexpr bool test_all_equal()
{
  int sevens[] = {7, 7, 7};
  int mixed[]  = {7, 7, 8};
  int one[]    = {7};

  // An empty range gives true.
  if (!cudax::ranges::all_equal(cuda::std::span<int>{}) || !cudax::ranges::all_equal(one)
      || !cudax::ranges::all_equal(sevens) || cudax::ranges::all_equal(mixed))
  {
    return false;
  }

  // The iterator and sentinel overload agrees.
  if (!cudax::ranges::all_equal(sevens, sevens + 3) || cudax::ranges::all_equal(mixed, mixed + 3))
  {
    return false;
  }

  // Each later element is compared with the front, the element first and the front second, after the front is
  // compared with itself.
  int calls[3][2] = {};
  int count       = 0;
  int values[]    = {5, 6, 7};
  if (!cudax::ranges::all_equal(values, recorder{calls, &count}) || count != 3 || calls[0][0] != 5 || calls[0][1] != 5
      || calls[1][0] != 6 || calls[1][1] != 5 || calls[2][0] != 7 || calls[2][1] != 5)
  {
    return false;
  }

  // Later elements are never compared with each other: 2 and 0 differ by 2, but each is within one of the front, 1.
  // The same elements in another order give a different answer.
  int front_in_middle[] = {1, 2, 0};
  int front_at_end[]    = {0, 1, 2};
  if (!cudax::ranges::all_equal(front_in_middle, within_one{}) || cudax::ranges::all_equal(front_at_end, within_one{}))
  {
    return false;
  }

  // Each element is compared with element 0, never with its neighbor. With greater_equal, pred(x, p0) is x >= p0, so
  // cudax::ranges::all_equal(r, greater_equal{}) means "no element is less than the first", not "ascending"; use
  // cuda::std::ranges::is_sorted for that. {1, 3, 2} isn't sorted, but 3 and 2 are never compared.
  int unsorted[]    = {1, 3, 2};
  int below_front[] = {2, 3, 1};
  int ascending[]   = {1, 2, 3};
  if (!cudax::ranges::all_equal(unsorted, cuda::std::ranges::greater_equal{})
      || cudax::ranges::all_equal(below_front, cuda::std::ranges::greater_equal{})
      || !cudax::ranges::all_equal(ascending, cuda::std::ranges::greater_equal{}))
  {
    return false;
  }

  // The comparison sees the projected element.
  item items[] = {{7}, {7}};
  if (!cudax::ranges::all_equal(items, cuda::std::ranges::equal_to{}, &item::value))
  {
    return false;
  }

  // Each element is projected exactly once, the first included.
  for (int n = 0; n <= 3; ++n)
  {
    int calls = 0;
    if (!cudax::ranges::all_equal(sevens, sevens + n, cuda::std::ranges::equal_to{}, counting_identity{&calls})
        || calls != n)
    {
      return false;
    }
  }

  // A range of prvalues works; constant evaluation would reject a dangling reference to the first element.
  if (!cudax::ranges::all_equal(cuda::std::views::iota(5, 6)) || cudax::ranges::all_equal(cuda::std::views::iota(5, 7))
      || !cudax::ranges::all_equal(cuda::std::views::iota(0, 3) | cuda::std::views::transform(always_four{})))
  {
    return false;
  }
  return true;
}

// An element that overwrites its value when destroyed, so reading it after its lifetime ends gives -1.
struct poisoned
{
  volatile int value;

  __host__ __device__ poisoned(int v)
      : value(v)
  {}
  __host__ __device__ poisoned(const poisoned& other)
      : value(other.value)
  {}
  __host__ __device__ ~poisoned()
  {
    value = -1;
  }

  __host__ __device__ friend bool operator==(const poisoned& x, const poisoned& y)
  {
    return x.value == y.value;
  }
#if _CCCL_STD_VER <= 2017
  __host__ __device__ friend bool operator!=(const poisoned& x, const poisoned& y)
  {
    return !(x == y);
  }
#endif // _CCCL_STD_VER <= 2017
};

struct make_poisoned
{
  __host__ __device__ poisoned operator()(int) const
  {
    return poisoned{4};
  }
};

__host__ __device__ bool test_all_equal_prvalues()
{
  // all_equal keeps its own copy of a first element that the range yields by value.
  return cudax::ranges::all_equal(cuda::std::views::iota(0, 3) | cuda::std::views::transform(make_poisoned{}));
}

__host__ __device__ bool test_all_equal_nan()
{
  // A NaN equals nothing, not even itself, so any NaN makes the result false, wherever it is.
  const float nan     = cuda::std::numeric_limits<float>::quiet_NaN();
  float one_nan[]     = {nan};
  float two_nan[]     = {nan, nan};
  float one_and_nan[] = {1.0f, nan};
  float nan_and_one[] = {nan, 1.0f};
  float ones[]        = {1.0f, 1.0f};
  return cudax::ranges::all_equal(cuda::std::span<float>{}) // no element, so no NaN
      && !cudax::ranges::all_equal(one_nan) && !cudax::ranges::all_equal(two_nan)
      && !cudax::ranges::all_equal(one_and_nan) && !cudax::ranges::all_equal(nan_and_one)
      && cudax::ranges::all_equal(ones);
}

// A projection that returns by value, so the first projection is a temporary that all_equal must keep alive.
struct to_string
{
  std::string operator()(int x) const
  {
    return std::string(100, static_cast<char>('0' + x));
  }
};

struct named
{
  std::string name;
};

// A projection that returns an rvalue reference into the element.
struct move_name
{
  std::string&& operator()(named& n) const
  {
    return std::move(n.name);
  }
};

bool test_all_equal_string_projection()
{
  int same[]  = {1, 1, 1};
  int mixed[] = {1, 1, 2};
  if (!cudax::ranges::all_equal(same, cuda::std::ranges::equal_to{}, to_string{})
      || cudax::ranges::all_equal(mixed, cuda::std::ranges::equal_to{}, to_string{}))
  {
    return false;
  }

  // all_equal doesn't move from the first projection, so the caller's elements are unchanged.
  const std::string long_name(100, 'a');
  named items[] = {{long_name}, {long_name}};
  return cudax::ranges::all_equal(items, cuda::std::ranges::equal_to{}, move_name{}) && items[0].name == long_name
      && items[1].name == long_name;
}

// A value that can be moved but not copied.
struct move_only
{
  int value;

  __host__ __device__ constexpr explicit move_only(int v)
      : value(v)
  {}
  move_only(move_only&&)                 = default;
  move_only& operator=(move_only&&)      = default;
  move_only(const move_only&)            = delete;
  move_only& operator=(const move_only&) = delete;

  __host__ __device__ friend constexpr bool operator==(const move_only& x, const move_only& y)
  {
    return x.value == y.value;
  }
#if _CCCL_STD_VER <= 2017
  __host__ __device__ friend constexpr bool operator!=(const move_only& x, const move_only& y)
  {
    return !(x == y);
  }
#endif // _CCCL_STD_VER <= 2017
};

struct make_move_only
{
  int value;

  __host__ __device__ constexpr move_only operator()(int) const
  {
    return move_only{value};
  }
};

__host__ __device__ constexpr bool test_all_equal_move_only()
{
  // The first element is used where it is, so a range that yields move-only values works.
  return cudax::ranges::all_equal(cuda::std::views::iota(0, 3) | cuda::std::views::transform(make_move_only{4}))
      && cudax::ranges::all_equal(cuda::std::views::iota(0, 1) | cuda::std::views::transform(make_move_only{4}));
}

// A projection that returns a reference to its own member, and whose move constructor clears the source.
struct own_key
{
  int key;

  __host__ __device__ constexpr explicit own_key(int k)
      : key(k)
  {}
  own_key(const own_key&) = default;
  __host__ __device__ constexpr own_key(own_key&& other)
      : key(other.key)
  {
    other.key = -1;
  }

  __host__ __device__ constexpr const int& operator()(int) const
  {
    return key;
  }
};

__host__ __device__ constexpr bool test_all_equal_projection_owner()
{
  // The first projection refers into the projection object, so all_equal must not move that object afterward.
  int values[] = {1, 2, 3};
  return cudax::ranges::all_equal(values, cuda::std::ranges::equal_to{}, own_key{7});
}

__global__ void test_all_equal_on_device()
{
  REQUIRE(test_all_equal());
  REQUIRE(test_all_equal_nan());
  REQUIRE(test_all_equal_prvalues());
  REQUIRE(test_all_equal_move_only());
  REQUIRE(test_all_equal_projection_owner());
}

C2H_TEST("all_equal is true when every element compares equal to the first", "[algorithm]")
{
  static_assert(test_all_equal());
  REQUIRE(test_all_equal());
}

C2H_TEST("all_equal is false when any element is NaN", "[algorithm]")
{
  REQUIRE(test_all_equal_nan());
}

C2H_TEST("all_equal keeps a first element that the range yields by value alive", "[algorithm]")
{
  REQUIRE(test_all_equal_prvalues());
}

C2H_TEST("all_equal accepts a range of move-only values", "[algorithm]")
{
  static_assert(test_all_equal_move_only());
  REQUIRE(test_all_equal_move_only());
}

C2H_TEST("all_equal leaves the projection in place while it compares", "[algorithm]")
{
  static_assert(test_all_equal_projection_owner());
  REQUIRE(test_all_equal_projection_owner());
}

C2H_TEST("all_equal works with projections that return strings", "[algorithm]")
{
  REQUIRE(test_all_equal_string_projection());
}

C2H_TEST("all_equal works in device code", "[algorithm]")
{
  test_all_equal_on_device<<<1, 1>>>();
  REQUIRE_CUDART(cudaGetLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
}
