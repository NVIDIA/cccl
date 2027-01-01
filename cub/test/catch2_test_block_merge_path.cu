// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/block/block_merge_path.cuh>

#include <thrust/detail/raw_pointer_cast.h>

#include <cuda/std/algorithm>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include <algorithm>
#include <cstdint>

#include "cub_test_macros.h"
#include <c2h/vector.h>

// Virtual sorted sequences exercise large counts without allocating huge tiles.
struct merge_sequence_iterator
{
  using value_type        = std::uint64_t;
  using difference_type   = std::int64_t;
  using pointer           = void;
  using reference         = value_type;
  using iterator_category = cuda::std::random_access_iterator_tag;
  std::uint64_t origin;
  std::uint64_t stride;

  __host__ __device__ value_type operator[](std::uint64_t index) const
  {
    return origin + stride * index;
  }
  __host__ __device__ merge_sequence_iterator operator+(std::uint64_t offset) const
  {
    return {origin + stride * offset, stride};
  }
};

struct merge_sequence_less
{
  __host__ __device__ bool operator()(std::uint64_t lhs, std::uint64_t rhs) const
  {
    return lhs < rhs;
  }
};

template <typename OffsetT>
struct merge_path_case
{
  OffsetT count1, count2, diagonal;
  merge_sequence_iterator first, second;
};

template <typename OffsetT>
_CCCL_KERNEL_ATTRIBUTES void check_merge_path(merge_path_case<OffsetT> test, OffsetT* result)
{
  *result = cub::detail::block_merge_path(
    test.first, test.second, test.count1, test.count2, test.diagonal, merge_sequence_less{});
}

template <typename OffsetT>
void check_partition(merge_path_case<OffsetT> test, OffsetT expected)
{
  CAPTURE(test.count1, test.count2, test.diagonal);
  c2h::device_vector<OffsetT> result(1);

  check_merge_path<<<1, 1>>>(test, thrust::raw_pointer_cast(result.data()));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(expected == result[0]);
}

using merge_path_offsets =
  c2h::type_list<std::uint8_t, std::uint16_t, std::int16_t, int, std::uint32_t, std::int64_t, std::uint64_t>;
using merge_path_large_offsets =
  c2h::type_list<std::uint16_t, std::int16_t, int, std::uint32_t, std::int64_t, std::uint64_t>;
using merge_path_wide_offsets = c2h::type_list<std::int64_t, std::uint64_t>;

CUB_TEST("Proportional merge path partitions interleaved runs", "[block][merge][offset]", CUB_SMALL, merge_path_offsets)
{
  using offset_t      = c2h::get<0, TestType>;
  const auto diagonal = static_cast<offset_t>(GENERATE(Catch::Generators::range(0, 19)));

  check_partition<offset_t>({9, 9, diagonal, {0, 2}, {1, 2}}, (diagonal + 1) / 2);
}

CUB_TEST("Proportional merge path partitions two empty runs", "[block][merge][offset]", CUB_SMALL, merge_path_offsets)
{
  using offset_t = c2h::get<0, TestType>;

  check_partition<offset_t>({0, 0, 0, {0, 0}, {0, 0}}, 0);
}

CUB_TEST("Proportional merge path partitions empty left runs", "[block][merge][offset]", CUB_SMALL, merge_path_offsets)
{
  using offset_t = c2h::get<0, TestType>;

  check_partition<offset_t>({0, 9, 7, {0, 0}, {0, 0}}, 0);
}

CUB_TEST(
  "Proportional merge path partitions an empty right run", "[block][merge][offset]", CUB_SMALL, merge_path_offsets)
{
  using offset_t = c2h::get<0, TestType>;

  check_partition<offset_t>({9, 0, 7, {0, 0}, {0, 0}}, 7);
}

CUB_TEST("Proportional merge path partitions equivalent keys near the offset limit",
         "[block][merge][offset]",
         CUB_SMALL,
         merge_path_large_offsets)
{
  using offset_t             = c2h::get<0, TestType>;
  constexpr offset_t maximum = cuda::std::numeric_limits<offset_t>::max();
  const offset_t diagonal =
    GENERATE_COPY(offset_t{0}, offset_t{1024}, offset_t(maximum - 2048), offset_t(maximum - 512), maximum);
  const offset_t count1 = maximum - 1024;

  check_partition<offset_t>({count1, 1024, diagonal, {0, 0}, {0, 0}}, cuda::std::min(diagonal, count1));
}

CUB_TEST("Proportional merge path partitions runs larger than INT_MAX",
         "[block][merge][offset]",
         CUB_SMALL,
         merge_path_wide_offsets)
{
  using offset_t           = c2h::get<0, TestType>;
  constexpr offset_t count = static_cast<offset_t>((cuda::std::numeric_limits<int>::max)()) + 18;
  const offset_t diagonal  = GENERATE_COPY(offset_t{0}, offset_t{1}, count - 1, count, count + 257, 2 * count);

  check_partition<offset_t>({count, count, diagonal, {0, 2}, {1, 2}}, (diagonal + 1) / 2);
}

CUB_TEST("Proportional merge path brackets a crossing below the prediction", "[block][merge][offset]", CUB_SMALL)
{
  const int diagonal =
    GENERATE(1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 2047, 4095);

  check_partition<int>({4096, 4096, diagonal, {10000, 1}, {0, 1}}, 0);
}

CUB_TEST("Proportional merge path brackets a crossing above the prediction", "[block][merge][offset]", CUB_SMALL)
{
  const int diagonal =
    GENERATE(1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 2047, 4095);

  check_partition<int>({4096, 4096, diagonal, {0, 1}, {10000, 1}}, diagonal);
}

CUB_TEST("Proportional merge path partitions uneven runs", "[block][merge][offset]", CUB_SMALL)
{
  const int diagonal = GENERATE(0, 1, 2, 3, 17, 255, 2047, 4097);

  check_partition<int>({3, 4094, diagonal, {0, 0}, {1, 0}}, cuda::std::min(diagonal, 3));
}

// A boolean-like result also checks that the search uses contextual conversion.
struct merge_comparison
{
  bool value;

  __host__ __device__ explicit operator bool() const
  {
    return value;
  }
};

struct merge_proxy_less
{
  template <typename T, typename U>
  __host__ __device__ merge_comparison operator()(T lhs, U rhs) const
  {
    static_assert(cuda::std::is_same_v<T, int> && cuda::std::is_same_v<U, int>);
    return {lhs < rhs};
  }
};

template <typename KeyIt1, typename KeyIt2, typename CompareOp>
_CCCL_KERNEL_ATTRIBUTES void
check_diagonals(KeyIt1 first, KeyIt2 second, int count1, int count2, int* result, CompareOp compare_op)
{
  for (int diagonal = threadIdx.x; diagonal <= count1 + count2; diagonal += blockDim.x)
  {
    result[diagonal] = cub::detail::block_merge_path(first, second, count1, count2, diagonal, compare_op);
  }
}

CUB_TEST("Proportional merge path partitions random runs at every diagonal", "[block][merge][random]", CUB_SMALL)
{
  const int count1 = GENERATE(129, 4097);
  const int count2 = 1023;
  c2h::device_vector<int> first(count1), second(count2);

  c2h::gen(C2H_SEED(2), first);
  c2h::gen(C2H_SEED(2), second);

  c2h::host_vector<int> host_first  = first;
  c2h::host_vector<int> host_second = second;
  std::sort(host_first.begin(), host_first.end());
  std::sort(host_second.begin(), host_second.end());
  first  = host_first;
  second = host_second;

  c2h::host_vector<int> expected(count1 + count2 + 1);
  int left = 0, right = 0;
  for (int diagonal = 0; diagonal < count1 + count2; ++diagonal)
  {
    if (left < count1 && (right == count2 || host_first[left] <= host_second[right]))
    {
      ++left;
    }
    else
    {
      ++right;
    }
    expected[diagonal + 1] = left;
  }

  c2h::device_vector<int> result(count1 + count2 + 1);
  check_diagonals<<<1, 256>>>(
    first.begin(), second.begin(), count1, count2, thrust::raw_pointer_cast(result.data()), cuda::std::less<>{});
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(expected == result);
}

CUB_TEST("Proportional merge path materializes proxy references", "[block][merge][iterator]", CUB_SMALL)
{
  c2h::device_vector<int> first{0, 2, 2, 4};
  c2h::device_vector<int> second{1, 2, 3};
  c2h::device_vector<int> result(8);
  const c2h::host_vector<int> expected{0, 1, 1, 2, 3, 3, 3, 4};

  check_diagonals<<<1, 32>>>(
    first.begin(), second.begin(), 4, 3, thrust::raw_pointer_cast(result.data()), merge_proxy_less{});
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(expected == result);
}

CUB_TEST("Proportional merge path supports descending keys", "[block][merge][compare]", CUB_SMALL)
{
  c2h::device_vector<int> first{4, 2, 2, 0};
  c2h::device_vector<int> second{3, 2, 1};
  c2h::device_vector<int> result(8);
  const c2h::host_vector<int> expected{0, 1, 1, 2, 3, 3, 3, 4};

  check_diagonals<<<1, 32>>>(
    first.begin(), second.begin(), 4, 3, thrust::raw_pointer_cast(result.data()), cuda::std::greater<>{});
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(expected == result);
}
