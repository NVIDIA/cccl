// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

// Few segments per launch, so that the later launches have absolute offsets
#define CUB_VARIABLE_SIZE_SEGMENTED_REDUCE_MAX_SEGMENTS_PER_LAUNCH 2

#include <cub/device/dispatch/dispatch_segmented_reduce.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/limits>

#include <algorithm>
#include <cstddef>
#include <numeric>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

// only lid 0 is enabled, as this test only tests the dispatch directly

// %PARAM% TEST_LAUNCH lid 0

// An operator that is not const-callable
struct non_const_max_op
{
  _CCCL_HOST_DEVICE int operator()(int a, int b)
  {
    return a > b ? a : b;
  }
};

template <typename op_t>
c2h::host_vector<int>
reduce_with_csr_offsets(const c2h::host_vector<int>& h_in, const c2h::host_vector<int>& h_offsets, op_t op, int init)
{
  const int num_segments                = static_cast<int>(h_offsets.size()) - 1;
  const c2h::device_vector<int> in      = h_in;
  const c2h::device_vector<int> offsets = h_offsets;
  c2h::device_vector<int> out(num_segments);
  const auto* d_offsets = thrust::raw_pointer_cast(offsets.data());

  auto run = [&](void* d_temp, std::size_t& temp_size) {
    return cub::detail::segmented_reduce::dispatch<int>(
      d_temp,
      temp_size,
      thrust::raw_pointer_cast(in.data()),
      thrust::raw_pointer_cast(out.data()),
      ::cuda::std::int64_t{num_segments},
      d_offsets,
      d_offsets + 1,
      op,
      init,
      std::size_t{0},
      /* offsets_csr */ true,
      nullptr);
  };
  std::size_t temp_size{};
  REQUIRE(cudaSuccess == run(nullptr, temp_size));
  c2h::device_vector<::cuda::std::uint8_t> temp(temp_size, thrust::no_init);
  REQUIRE(cudaSuccess == run(thrust::raw_pointer_cast(temp.data()), temp_size));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  return out;
}

template <typename op_t>
void test_launches(const c2h::host_vector<int>& h_offsets, op_t op, int init)
{
  c2h::host_vector<int> h_in(h_offsets.back());
  for (std::size_t i = 0; i < h_in.size(); ++i)
  {
    h_in[i] = 1 + static_cast<int>((i * 2654435761u) % 1000u);
  }
  c2h::host_vector<int> expected(h_offsets.size() - 1);
  for (std::size_t s = 0; s < expected.size(); ++s)
  {
    int acc = init;
    for (int i = h_offsets[s]; i < h_offsets[s + 1]; ++i)
    {
      acc = op(acc, h_in[i]);
    }
    expected[s] = acc;
  }
  CAPTURE(h_offsets);
  REQUIRE(expected == reduce_with_csr_offsets(h_in, h_offsets, op, init));
}

// Segments that are long and short (the sizes are around the thresholds of the kernel), and empty ones
CUB_TEST_CASE("Device segmented reduce with CSR offsets in several launches", "[segmented][reduce][device]", CUB_SMALL)
{
  const c2h::host_vector<c2h::host_vector<int>> cases{
    {0, 64, 104}, // a segment of a later launch that a warp may reach before its first element
    {0, 3, 3, 10, 40, 40, 41},
    {0, 1000, 1010, 1010, 5000, 5001, 5002, 9000},
    {0, 500, 500, 500, 1500, 1520, 4000, 4000, 4100, 12000, 12001, 12033}};
  for (const auto& h_offsets : cases)
  {
    test_launches(h_offsets, ::cuda::minimum<>{}, ::cuda::std::numeric_limits<int>::max());
    test_launches(h_offsets, ::cuda::std::plus<>{}, 0);
  }
}

CUB_TEST_CASE("Device segmented reduce with CSR offsets accepts an operator that is not const-callable",
              "[segmented][reduce][device]",
              CUB_SMALL)
{
  test_launches(c2h::host_vector<int>{0, 3, 3, 10, 40, 40, 41, 1500, 1520, 4000}, non_const_max_op{}, 0);
}

// An accumulator that is trivially copyable but whose default constructor initializes it
struct init_accum_t
{
  int value;

  _CCCL_HOST_DEVICE init_accum_t()
      : value(1)
  {}
  _CCCL_HOST_DEVICE init_accum_t(int v)
      : value(v)
  {}
};

struct init_accum_plus_op
{
  _CCCL_HOST_DEVICE init_accum_t operator()(init_accum_t a, init_accum_t b) const
  {
    return init_accum_t(a.value + b.value);
  }
};

CUB_TEST_CASE("Device segmented reduce with CSR offsets accepts an accumulator with a default constructor that "
              "initializes it",
              "[segmented][reduce][device]",
              CUB_SMALL)
{
  const c2h::host_vector<int> h_offsets{0, 3, 3, 10, 40, 40, 41, 1500, 1520, 4000};
  const int num_segments = static_cast<int>(h_offsets.size()) - 1;
  c2h::host_vector<init_accum_t> h_in(h_offsets.back());
  for (std::size_t i = 0; i < h_in.size(); ++i)
  {
    h_in[i].value = 1 + static_cast<int>(i % 7);
  }
  const c2h::device_vector<init_accum_t> in = h_in;
  const c2h::device_vector<int> offsets     = h_offsets;
  c2h::device_vector<init_accum_t> out(num_segments);
  const auto* d_offsets = thrust::raw_pointer_cast(offsets.data());

  auto run = [&](void* d_temp, std::size_t& temp_size) {
    return cub::detail::segmented_reduce::dispatch<init_accum_t>(
      d_temp,
      temp_size,
      thrust::raw_pointer_cast(in.data()),
      thrust::raw_pointer_cast(out.data()),
      ::cuda::std::int64_t{num_segments},
      d_offsets,
      d_offsets + 1,
      init_accum_plus_op{},
      init_accum_t(0),
      std::size_t{0},
      /* offsets_csr */ true,
      nullptr);
  };
  std::size_t temp_size{};
  REQUIRE(cudaSuccess == run(nullptr, temp_size));
  c2h::device_vector<::cuda::std::uint8_t> temp(temp_size, thrust::no_init);
  REQUIRE(cudaSuccess == run(thrust::raw_pointer_cast(temp.data()), temp_size));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  const c2h::host_vector<init_accum_t> h_out = out;
  for (int s = 0; s < num_segments; ++s)
  {
    int expected = 0;
    for (int i = h_offsets[s]; i < h_offsets[s + 1]; ++i)
    {
      expected += h_in[i].value;
    }
    CAPTURE(s);
    REQUIRE(expected == h_out[s].value);
  }
}
