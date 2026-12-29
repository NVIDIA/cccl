// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/key_value_pair.cuh>
#include <cub/device/device_segmented_reduce.cuh>

#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/iterator/iterator_adaptor.h>

#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/utility>

#include <nv/target>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <iostream>

#include "cub_test_macros.h"
#include "thrust/detail/raw_pointer_cast.h"
#include <c2h/catch2_test_helper.h>

// example-begin segmented-reduce-custommin
struct CustomMin
{
  template <typename T>
  __device__ __forceinline__ T operator()(const T& a, const T& b) const
  {
    return (b < a) ? b : a;
  }
};

// example-end segmented-reduce-custommin

struct is_equal
{
  __device__ bool operator()(cub::KeyValuePair<int, int> lhs, cub::KeyValuePair<int, int> rhs)
  {
    return !(lhs != rhs);
  }

  __device__ bool operator()(cuda::std::pair<int, int> lhs, cuda::std::pair<int, int> rhs)
  {
    return !(lhs != rhs);
  }
};

CUB_TEST("cub::DeviceSegmentedReduce::Reduce works with int data elements", "[segmented_reduce][device]", CUB_SMALL)
{
  // example-begin segmented-reduce-reduce
  const int num_segments            = 3;
  c2h::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                 = thrust::raw_pointer_cast(d_offsets.data());
  c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(3);
  const CustomMin min_op;
  const int initial_value{INT_MAX};

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::Reduce(
    d_temp_storage,
    temp_storage_bytes,
    d_in.begin(),
    d_out.begin(),
    num_segments,
    d_offsets_it,
    d_offsets_it + 1,
    min_op,
    initial_value);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Reduce failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::Reduce(
    d_temp_storage,
    temp_storage_bytes,
    d_in.begin(),
    d_out.begin(),
    num_segments,
    d_offsets_it,
    d_offsets_it + 1,
    min_op,
    initial_value);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Reduce failed with status: " << error << '\n';
  }

  const c2h::device_vector<int> expected{6, INT_MAX, 0};
  // example-end segmented-reduce-reduce
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::Sum works with int data elements", "[segmented_reduce][device]", CUB_SMALL)
{
  // example-begin segmented-reduce-sum
  const int num_segments            = 3;
  c2h::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                 = thrust::raw_pointer_cast(d_offsets.data());
  c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(3);

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::Sum(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Sum failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::Sum(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Sum failed with status: " << error << '\n';
  }

  const c2h::device_vector<int> expected{21, 0, 17};
  // example-end segmented-reduce-sum
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::Min works with int data elements", "[segmented_reduce][device]", CUB_SMALL)
{
  // example-begin segmented-reduce-min
  const int num_segments            = 3;
  c2h::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                 = thrust::raw_pointer_cast(d_offsets.data());
  c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(3);

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::Min(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Min failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::Min(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Min failed with status: " << error << '\n';
  }

  const c2h::device_vector<int> expected{6, INT_MAX, 0};
  // example-end segmented-reduce-min
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMin works with int data elements", "[segmented_reduce][device]", CUB_SMALL)
{
  // example-begin segmented-reduce-argmin
  const int num_segments            = 3;
  c2h::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                 = thrust::raw_pointer_cast(d_offsets.data());
  c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<cub::KeyValuePair<int, int>> d_out(3);

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::ArgMin(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMin failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::ArgMin(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMin failed with status: " << error << '\n';
  }

  c2h::device_vector<cub::KeyValuePair<int, int>> expected{{1, 6}, {1, INT_MAX}, {2, 0}};
  // example-end segmented-reduce-argmin
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(thrust::equal(d_out.begin(), d_out.end(), expected.begin(), is_equal()));
}

CUB_TEST("cub::DeviceSegmentedReduce::Max works with int data elements", "[segmented_reduce][device]", CUB_SMALL)
{
  // example-begin segmented-reduce-max
  const int num_segments            = 3;
  c2h::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                 = thrust::raw_pointer_cast(d_offsets.data());
  c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(3);

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::Max(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Max failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::Max(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Max failed with status: " << error << '\n';
  }

  const c2h::device_vector<int> expected{8, INT_MIN, 9};
  // example-end segmented-reduce-max
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMax works with int data elements", "[segmented_reduce][device]", CUB_SMALL)
{
  // example-begin segmented-reduce-argmax
  const int num_segments            = 3;
  c2h::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                 = thrust::raw_pointer_cast(d_offsets.data());
  c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<cub::KeyValuePair<int, int>> d_out(3);

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::ArgMax(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMax failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::ArgMax(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMax failed with status: " << error << '\n';
  }

  c2h::device_vector<cub::KeyValuePair<int, int>> expected{{0, 8}, {1, INT_MIN}, {3, 9}};
  // example-end segmented-reduce-argmax
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(thrust::equal(d_out.begin(), d_out.end(), expected.begin(), is_equal()));
}

CUB_TEST("cub::DeviceSegmentedReduce::Reduce Fixed Segment Size works with int data elements",
         "[segmented_reduce][device]",
         CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-reduce
  const int num_segments = 3;
  const int segment_size = 2;
  c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(3);
  const CustomMin min_op;
  const int initial_value{INT_MAX};

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::Reduce(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size, min_op, initial_value);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Reduce failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::Reduce(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size, min_op, initial_value);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Reduce failed with status: " << error << '\n';
  }

  const c2h::device_vector<int> expected{6, 5, 0};
  // example-end fixed-size-segmented-reduce-reduce
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::Sum Fixed Segment Size works with int data elements",
         "[segmented_reduce][device]",
         CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-sum
  const int num_segments = 3;
  const int segment_size = 2;
  c2h::device_vector<int> d_in{6, 8, 7, 5, 3, 0};
  c2h::device_vector<int> d_out(3);

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::Sum(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Sum failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::Sum(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Sum failed with status: " << error << '\n';
  }

  const c2h::device_vector<int> d_expected{14, 12, 3};
  // example-end fixed-size-segmented-reduce-sum
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(d_expected == d_out);
}

CUB_TEST("cub::DeviceSegmentedReduce::Min Fixed Segment Size works with int data elements",
         "[segmented_reduce][device]",
         CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-min
  const int num_segments = 3;
  const int segment_size = 2;
  c2h::device_vector<int> d_in{6, 8, 7, 5, 3, 0};
  c2h::device_vector<int> d_out(3);

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::Min(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Min failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::Min(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Min failed with status: " << error << '\n';
  }

  const c2h::device_vector<int> d_expected{6, 5, 0};
  // example-end fixed-size-segmented-reduce-min
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(d_expected == d_out);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMin Fixed Segment Size works with int data elements",
         "[segmented_reduce][device]",
         CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-argmin
  const int num_segments = 3;
  const int segment_size = 2;
  c2h::device_vector<int> d_in{6, 8, 7, 5, 3, 0};
  c2h::device_vector<cuda::std::pair<int, int>> d_out(3);

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::ArgMin(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMin failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::ArgMin(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMin failed with status: " << error << '\n';
  }

  const c2h::host_vector<cuda::std::pair<int, int>> h_expected{{0, 6}, {1, 5}, {1, 0}};
  // example-end fixed-size-segmented-reduce-argmin
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  const c2h::host_vector<cuda::std::pair<int, int>> h_out(d_out);

  REQUIRE(h_expected == h_out);
}

CUB_TEST("cub::DeviceSegmentedReduce::Max Fixed Segment Size works with int data elements",
         "[segmented_reduce][device]",
         CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-max
  const int num_segments = 3;
  const int segment_size = 2;

  c2h::device_vector<int> d_in{6, 8, 7, 5, 3, 0};
  c2h::device_vector<int> d_out(3);

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::Max(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Max failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::Max(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Max failed with status: " << error << '\n';
  }

  const c2h::device_vector<int> d_expected{8, 7, 3};
  // example-end fixed-size-segmented-reduce-max
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(d_expected == d_out);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMax Fixed Segment Size works with int data elements",
         "[segmented_reduce][device]",
         CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-argmax
  const int num_segments = 3;
  const int segment_size = 2;
  c2h::device_vector<int> d_in{6, 8, 7, 5, 3, 0};
  c2h::device_vector<cuda::std::pair<int, int>> d_out(3);

  // Determine temporary device storage requirements
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  const auto query_error    = cub::DeviceSegmentedReduce::ArgMax(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMax failed with status: " << query_error << '\n';
  }

  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run reduction
  const auto error = cub::DeviceSegmentedReduce::ArgMax(
    d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), num_segments, segment_size);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMax failed with status: " << error << '\n';
  }

  const c2h::host_vector<cuda::std::pair<int, int>> h_expected{{1, 8}, {0, 7}, {0, 3}};
  // example-end fixed-size-segmented-reduce-argmax
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  const c2h::host_vector<cuda::std::pair<int, int>> h_out(d_out);
  REQUIRE(h_expected == h_out);
}

// Guard tests: each public DeviceSegmentedReduce method must resolve unambiguously
// to the legacy temp-storage overload when called in its minimal form (no explicit
// stream, all defaults left implicit), even though the env overloads are also in
// scope. If env-overload SFINAE drifts, these become "ambiguous overload" compile errors.

struct segmented_reduce_plus_t
{
  __host__ __device__ int operator()(int a, int b) const
  {
    return a + b;
  }
};

CUB_TEST("DeviceSegmentedReduce::Reduce legacy size-query is unambiguous", "[segmented_reduce][device]", CUB_SMALL)
{
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  int* d_in                 = nullptr;
  int* d_out                = nullptr;
  ::cuda::std::int64_t n    = 0;
  int* d_offsets            = nullptr;

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedReduce::Reduce(
            d_temp_storage, temp_storage_bytes, d_in, d_out, n, d_offsets, d_offsets, segmented_reduce_plus_t{}, 0));
}

CUB_TEST("DeviceSegmentedReduce::Sum legacy size-query is unambiguous", "[segmented_reduce][device]", CUB_SMALL)
{
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  int* d_in                 = nullptr;
  int* d_out                = nullptr;
  ::cuda::std::int64_t n    = 0;
  int* d_offsets            = nullptr;

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_out, n, d_offsets, d_offsets));
}

CUB_TEST("DeviceSegmentedReduce::Min legacy size-query is unambiguous", "[segmented_reduce][device]", CUB_SMALL)
{
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  int* d_in                 = nullptr;
  int* d_out                = nullptr;
  ::cuda::std::int64_t n    = 0;
  int* d_offsets            = nullptr;

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedReduce::Min(d_temp_storage, temp_storage_bytes, d_in, d_out, n, d_offsets, d_offsets));
}

CUB_TEST("DeviceSegmentedReduce::Max legacy size-query is unambiguous", "[segmented_reduce][device]", CUB_SMALL)
{
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  int* d_in                 = nullptr;
  int* d_out                = nullptr;
  ::cuda::std::int64_t n    = 0;
  int* d_offsets            = nullptr;

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedReduce::Max(d_temp_storage, temp_storage_bytes, d_in, d_out, n, d_offsets, d_offsets));
}

CUB_TEST("DeviceSegmentedReduce::ArgMin legacy size-query is unambiguous", "[segmented_reduce][device]", CUB_SMALL)
{
  void* d_temp_storage               = nullptr;
  size_t temp_storage_bytes          = 0;
  int* d_in                          = nullptr;
  cub::KeyValuePair<int, int>* d_out = nullptr;
  ::cuda::std::int64_t n             = 0;
  int* d_offsets                     = nullptr;

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedReduce::ArgMin(d_temp_storage, temp_storage_bytes, d_in, d_out, n, d_offsets, d_offsets));
}

CUB_TEST("DeviceSegmentedReduce::ArgMax legacy size-query is unambiguous", "[segmented_reduce][device]", CUB_SMALL)
{
  void* d_temp_storage               = nullptr;
  size_t temp_storage_bytes          = 0;
  int* d_in                          = nullptr;
  cub::KeyValuePair<int, int>* d_out = nullptr;
  ::cuda::std::int64_t n             = 0;
  int* d_offsets                     = nullptr;

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedReduce::ArgMax(d_temp_storage, temp_storage_bytes, d_in, d_out, n, d_offsets, d_offsets));
}

struct batch_iterator
    : thrust::iterator_adaptor<batch_iterator,
                               int*,
                               int,
                               thrust::device_system_tag,
                               thrust::random_access_traversal_tag,
                               int&,
                               std::ptrdiff_t>
{
  int* advances;
  int length;

  batch_iterator() = default;

  __host__ __device__ batch_iterator(int* data, int* count, int size)
      : iterator_adaptor(data)
      , advances(count)
      , length(size)
  {}

  __host__ __device__ batch_iterator& operator+=(std::ptrdiff_t n)
  {
    // Record invalid host advances without forming a pointer past the end of the allocation.
    NV_IF_TARGET(NV_IS_HOST, (++*advances; if (n > length) { return *this; }))
    iterator_adaptor::operator+=(n);
    return *this;
  }
};

CUB_TEST("Fixed-size reduction advances iterators only between batches", "[segmented_reduce][device]", CUB_SMALL)
{
  const int size = GENERATE(3, 33, 513, 4609);
  c2h::device_vector<int> input(2 * size, 3);
  c2h::device_vector<int> output(2);
  int input_advances  = 0;
  int output_advances = 0;
  batch_iterator first{thrust::raw_pointer_cast(input.data()), &input_advances, 2 * size};
  batch_iterator result{thrust::raw_pointer_cast(output.data()), &output_advances, 2};

  const auto status = cub::DeviceSegmentedReduce::Reduce(first, result, 2, size, cuda::std::plus<int>{}, 5);
  REQUIRE(status == cudaSuccess);
  REQUIRE(output[0] == 3 * size + 5);
  REQUIRE(output[1] == 3 * size + 5);
  CHECK(input_advances == 0);
  CHECK(output_advances == 0);
}
