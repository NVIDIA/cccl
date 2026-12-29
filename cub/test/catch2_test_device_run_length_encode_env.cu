// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/dispatch/tuning/tuning_rle_encode.cuh>
#include <cub/device/dispatch/tuning/tuning_rle_non_trivial_runs.cuh>
#include <cub/thread/thread_load.cuh>

#include <thrust/device_vector.h>
#include <thrust/functional.h> // IWYU pragma: keep
#include <thrust/memory.h> // IWYU pragma: keep
#include <thrust/sequence.h> // IWYU pragma: keep
#include <thrust/tabulate.h> // IWYU pragma: keep

#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/iterator>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>
#include <sstream> // IWYU pragma: keep

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "stream_registry_factory.h" // IWYU pragma: keep
#include <c2h/catch2_test_helper.h>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceRunLengthEncode::Encode, run_length_encode_env);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceRunLengthEncode::NonTrivialRuns, non_trivial_runs_env);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

template <int ThreadsPerBlock, int ItemsPerThread = 1>
struct rle_encode_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::RleEncodePolicy
  {
    return {
      cub::RleAlgorithm::lookback,
      {ThreadsPerBlock, ItemsPerThread, cub::BLOCK_LOAD_DIRECT, cub::LOAD_DEFAULT, cub::BLOCK_SCAN_WARP_SCANS, {}},
      {},
    };
  }
};

template <int ThreadsPerBlock>
struct rle_non_trivial_runs_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::RleNonTrivialRunsPolicy
  {
    return {
      cub::RleNonTrivialRunsAlgorithm::lookback,
      {ThreadsPerBlock, 1, cub::BLOCK_LOAD_DIRECT, cub::LOAD_DEFAULT, false, cub::BLOCK_SCAN_WARP_SCANS, {}},
    };
  }
};

template <int ThreadsPerBlock>
struct rle_encode_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::RleEncodePolicy policy) const
    -> cub::RleEncodePolicy
  {
    // the default policy may select lookahead, but this test observes the lookback block size
    policy.algorithm                  = cub::RleAlgorithm::lookback;
    policy.lookback.threads_per_block = ThreadsPerBlock;
    return policy;
  }
};

template <int ThreadsPerBlock>
struct rle_non_trivial_runs_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::RleNonTrivialRunsPolicy policy) const
    -> cub::RleNonTrivialRunsPolicy
  {
    policy.lookback.threads_per_block = ThreadsPerBlock;
    return policy;
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

#if TEST_LAUNCH == 0

CUB_TEST_CASE("DeviceRunLengthEncode::Encode works with default environment", "[run_length_encode][device]", CUB_SMALL)
{
  auto d_in           = c2h::device_vector<int>{0, 2, 2, 9, 5, 5, 5, 8};
  auto d_unique_out   = c2h::device_vector<int>(8, thrust::no_init);
  auto d_counts_out   = c2h::device_vector<int>(8, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);

  REQUIRE(cudaSuccess
          == cub::DeviceRunLengthEncode::Encode(
            d_in.begin(), d_unique_out.begin(), d_counts_out.begin(), d_num_runs_out.begin(), (int) d_in.size()));

  const c2h::device_vector<int> expected_unique{0, 2, 9, 5, 8};
  const c2h::device_vector<int> expected_counts{1, 2, 1, 3, 1};
  const c2h::device_vector<int> expected_num_runs{5};

  REQUIRE(d_num_runs_out == expected_num_runs);
  d_unique_out.resize(d_num_runs_out[0]);
  d_counts_out.resize(d_num_runs_out[0]);
  REQUIRE(d_unique_out == expected_unique);
  REQUIRE(d_counts_out == expected_counts);
}

CUB_TEST_CASE("DeviceRunLengthEncode::NonTrivialRuns works with default environment",
              "[run_length_encode][device]",
              CUB_SMALL)
{
  auto d_in           = c2h::device_vector<int>{0, 2, 2, 9, 5, 5, 5, 8};
  auto d_offsets_out  = c2h::device_vector<int>(8, thrust::no_init);
  auto d_lengths_out  = c2h::device_vector<int>(8, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);

  REQUIRE(cudaSuccess
          == cub::DeviceRunLengthEncode::NonTrivialRuns(
            d_in.begin(), d_offsets_out.begin(), d_lengths_out.begin(), d_num_runs_out.begin(), (int) d_in.size()));

  const c2h::device_vector<int> expected_offsets{1, 4};
  const c2h::device_vector<int> expected_lengths{2, 3};
  const c2h::device_vector<int> expected_num_runs{2};

  REQUIRE(d_num_runs_out == expected_num_runs);
  d_offsets_out.resize(d_num_runs_out[0]);
  d_lengths_out.resize(d_num_runs_out[0]);
  REQUIRE(d_offsets_out == expected_offsets);
  REQUIRE(d_lengths_out == expected_lengths);
}

#endif

CUB_TEST("DeviceRunLengthEncode::Encode uses environment", "[run_length_encode][device]", CUB_SMALL)
{
  auto d_in           = c2h::device_vector<int>{1, 1, 1, 2, 2, 3, 4, 4, 4, 4};
  auto d_unique_out   = c2h::device_vector<int>(10, thrust::no_init);
  auto d_counts_out   = c2h::device_vector<int>(10, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);
  const int num_items = static_cast<int>(d_in.size());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRunLengthEncode::Encode(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_unique_out.begin(),
      d_counts_out.begin(),
      d_num_runs_out.begin(),
      num_items));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  run_length_encode_env(
    d_in.begin(), d_unique_out.begin(), d_counts_out.begin(), d_num_runs_out.begin(), num_items, env);

  const c2h::device_vector<int> expected_unique{1, 2, 3, 4};
  const c2h::device_vector<int> expected_counts{3, 2, 1, 4};
  const c2h::device_vector<int> expected_num_runs{4};

  REQUIRE(d_num_runs_out == expected_num_runs);
  d_unique_out.resize(d_num_runs_out[0]);
  d_counts_out.resize(d_num_runs_out[0]);
  REQUIRE(d_unique_out == expected_unique);
  REQUIRE(d_counts_out == expected_counts);
}

CUB_TEST("DeviceRunLengthEncode::NonTrivialRuns uses environment", "[run_length_encode][device]", CUB_SMALL)
{
  auto d_in           = c2h::device_vector<int>{1, 1, 1, 2, 2, 3, 4, 4, 4, 4};
  auto d_offsets_out  = c2h::device_vector<int>(10, thrust::no_init);
  auto d_lengths_out  = c2h::device_vector<int>(10, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);
  const int num_items = static_cast<int>(d_in.size());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRunLengthEncode::NonTrivialRuns(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_offsets_out.begin(),
      d_lengths_out.begin(),
      d_num_runs_out.begin(),
      num_items));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  non_trivial_runs_env(
    d_in.begin(), d_offsets_out.begin(), d_lengths_out.begin(), d_num_runs_out.begin(), num_items, env);

  const c2h::device_vector<int> expected_offsets{0, 3, 6};
  const c2h::device_vector<int> expected_lengths{3, 2, 4};
  const c2h::device_vector<int> expected_num_runs{3};

  REQUIRE(d_num_runs_out == expected_num_runs);
  d_offsets_out.resize(d_num_runs_out[0]);
  d_lengths_out.resize(d_num_runs_out[0]);
  REQUIRE(d_offsets_out == expected_offsets);
  REQUIRE(d_lengths_out == expected_lengths);
}

CUB_TEST_CASE("DeviceRunLengthEncode::Encode uses custom stream", "[run_length_encode][device]", CUB_SMALL)
{
  auto d_in           = c2h::device_vector<int>{0, 2, 2, 9, 5, 5, 5, 8};
  auto d_unique_out   = c2h::device_vector<int>(8, thrust::no_init);
  auto d_counts_out   = c2h::device_vector<int>(8, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);
  const int num_items = static_cast<int>(d_in.size());

  const cuda::stream custom_stream = c2h::make_current_device_stream();

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRunLengthEncode::Encode(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_unique_out.begin(),
      d_counts_out.begin(),
      d_num_runs_out.begin(),
      num_items));

  const cuda::stream_ref stream_ref{custom_stream};
  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, stream_ref};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  run_length_encode_env(
    d_in.begin(), d_unique_out.begin(), d_counts_out.begin(), d_num_runs_out.begin(), num_items, env);

  custom_stream.sync();

  const c2h::device_vector<int> expected_unique{0, 2, 9, 5, 8};
  const c2h::device_vector<int> expected_counts{1, 2, 1, 3, 1};
  const c2h::device_vector<int> expected_num_runs{5};

  REQUIRE(d_num_runs_out == expected_num_runs);
  d_unique_out.resize(d_num_runs_out[0]);
  d_counts_out.resize(d_num_runs_out[0]);
  REQUIRE(d_unique_out == expected_unique);
  REQUIRE(d_counts_out == expected_counts);
}

CUB_TEST_CASE("DeviceRunLengthEncode::NonTrivialRuns uses custom stream", "[run_length_encode][device]", CUB_SMALL)
{
  auto d_in           = c2h::device_vector<int>{0, 2, 2, 9, 5, 5, 5, 8};
  auto d_offsets_out  = c2h::device_vector<int>(8, thrust::no_init);
  auto d_lengths_out  = c2h::device_vector<int>(8, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);
  const int num_items = static_cast<int>(d_in.size());

  const cuda::stream custom_stream = c2h::make_current_device_stream();

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRunLengthEncode::NonTrivialRuns(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_offsets_out.begin(),
      d_lengths_out.begin(),
      d_num_runs_out.begin(),
      num_items));

  const cuda::stream_ref stream_ref{custom_stream};
  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, stream_ref};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  non_trivial_runs_env(
    d_in.begin(), d_offsets_out.begin(), d_lengths_out.begin(), d_num_runs_out.begin(), num_items, env);

  custom_stream.sync();

  const c2h::device_vector<int> expected_offsets{1, 4};
  const c2h::device_vector<int> expected_lengths{2, 3};
  const c2h::device_vector<int> expected_num_runs{2};

  REQUIRE(d_num_runs_out == expected_num_runs);
  d_offsets_out.resize(d_num_runs_out[0]);
  d_lengths_out.resize(d_num_runs_out[0]);
  REQUIRE(d_offsets_out == expected_offsets);
  REQUIRE(d_lengths_out == expected_lengths);
}

#if TEST_LAUNCH != 1

CUB_TEST("DeviceRunLengthEncode::Encode can be tuned", "[run_length_encode][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  constexpr int num_items                  = 256;

  auto d_block_size = c2h::device_vector<unsigned int>(1, 0);
  const block_size_extracting_constant_iterator d_in(42, thrust::raw_pointer_cast(d_block_size.data()));

  auto d_unique_out   = c2h::device_vector<int>(1, thrust::no_init);
  auto d_counts_out   = c2h::device_vector<int>(1, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);

  const auto env = cuda::execution::tune(rle_encode_tuning<target_block_size>{});

  run_length_encode_env(d_in, d_unique_out.begin(), d_counts_out.begin(), d_num_runs_out.begin(), num_items, env);

  REQUIRE(d_num_runs_out[0] == 1);
  REQUIRE(d_unique_out[0] == 42);
  REQUIRE(d_counts_out[0] == num_items);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST_CASE("DeviceRunLengthEncode::Encode tuning can be modified", "[run_length_encode][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  constexpr int num_items                  = 256;

  auto d_block_size = c2h::device_vector<unsigned int>(1, 0);
  const block_size_extracting_constant_iterator d_in(42, thrust::raw_pointer_cast(d_block_size.data()));

  auto d_unique_out   = c2h::device_vector<int>(1, thrust::no_init);
  auto d_counts_out   = c2h::device_vector<int>(1, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);

  const auto env = cuda::execution::tune(rle_encode_tuning_transform<target_block_size>{});

  {
    run_length_encode_env(
      d_in, d_unique_out.begin(), d_counts_out.begin(), d_num_runs_out.begin(), num_items, stdexec::env<>{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  run_length_encode_env(d_in, d_unique_out.begin(), d_counts_out.begin(), d_num_runs_out.begin(), num_items, env);
  REQUIRE(d_num_runs_out[0] == 1);
  REQUIRE(d_unique_out[0] == 42);
  REQUIRE(d_counts_out[0] == num_items);
  REQUIRE(d_block_size[0] == target_block_size);
}

// The agent's temporary storage for 32 threads x 256 items exceeds the static shared memory limit, so the kernel falls
// back to a larger block of 64 threads, which its launch bounds must allow
CUB_TEST_CASE("DeviceRunLengthEncode::Encode can be tuned with a small block size that needs the fallback policy",
              "[run_length_encode][device]",
              CUB_SMALL)
{
  constexpr int num_items = 10000;
  constexpr int run_size  = 7;
  constexpr int num_runs  = cuda::ceil_div(num_items, run_size);

  // runs of run_size equal keys 0, 0, ..., 1, 1, ..., 2, ...
  auto d_in = c2h::device_vector<int>(num_items, thrust::no_init);
  thrust::tabulate(d_in.begin(), d_in.end(), thrust::placeholders::_1 / run_size);
  auto d_unique_out   = c2h::device_vector<int>(num_runs, thrust::no_init);
  auto d_counts_out   = c2h::device_vector<int>(num_runs, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);

  const auto env = cuda::execution::tune(rle_encode_tuning<32, 256>{});

  run_length_encode_env(
    thrust::raw_pointer_cast(d_in.data()),
    thrust::raw_pointer_cast(d_unique_out.data()),
    thrust::raw_pointer_cast(d_counts_out.data()),
    thrust::raw_pointer_cast(d_num_runs_out.data()),
    num_items,
    env);

  REQUIRE(d_num_runs_out[0] == num_runs);
  auto expected_keys = c2h::device_vector<int>(num_runs, thrust::no_init);
  thrust::sequence(expected_keys.begin(), expected_keys.end());
  auto expected_counts   = c2h::device_vector<int>(num_runs, run_size);
  expected_counts.back() = num_items - ((num_runs - 1) * run_size); // the last run is shorter
  REQUIRE(d_unique_out == expected_keys);
  REQUIRE(d_counts_out == expected_counts);
}

CUB_TEST("DeviceRunLengthEncode::NonTrivialRuns can be tuned", "[run_length_encode][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  constexpr int num_items                  = 256;

  auto d_block_size = c2h::device_vector<unsigned int>(1, 0);
  const block_size_extracting_constant_iterator d_in(42, thrust::raw_pointer_cast(d_block_size.data()));

  auto d_offsets_out  = c2h::device_vector<int>(1, thrust::no_init);
  auto d_lengths_out  = c2h::device_vector<int>(1, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);

  const auto env = cuda::execution::tune(rle_non_trivial_runs_tuning<target_block_size>{});

  non_trivial_runs_env(d_in, d_offsets_out.begin(), d_lengths_out.begin(), d_num_runs_out.begin(), num_items, env);

  REQUIRE(d_num_runs_out[0] == 1);
  REQUIRE(d_offsets_out[0] == 0);
  REQUIRE(d_lengths_out[0] == num_items);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST_CASE("DeviceRunLengthEncode::NonTrivialRuns tuning can be modified", "[run_length_encode][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  constexpr int num_items                  = 256;

  auto d_block_size = c2h::device_vector<unsigned int>(1, 0);
  const block_size_extracting_constant_iterator d_in(42, thrust::raw_pointer_cast(d_block_size.data()));

  auto d_offsets_out  = c2h::device_vector<int>(1, thrust::no_init);
  auto d_lengths_out  = c2h::device_vector<int>(1, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);

  const auto env = cuda::execution::tune(rle_non_trivial_runs_tuning_transform<target_block_size>{});

  {
    non_trivial_runs_env(
      d_in, d_offsets_out.begin(), d_lengths_out.begin(), d_num_runs_out.begin(), num_items, stdexec::env<>{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  non_trivial_runs_env(d_in, d_offsets_out.begin(), d_lengths_out.begin(), d_num_runs_out.begin(), num_items, env);
  REQUIRE(d_num_runs_out[0] == 1);
  REQUIRE(d_offsets_out[0] == 0);
  REQUIRE(d_lengths_out[0] == num_items);
  REQUIRE(d_block_size[0] == target_block_size);
}

#endif // TEST_LAUNCH != 1

#if TEST_LAUNCH == 0

// The two-phase overloads take the same environment as the single-phase ones but never allocate, so they do not go
// through the launch wrappers and would run identically in every TEST_LAUNCH variant. Test them with host launch only.

CUB_TEST_CASE("DeviceRunLengthEncode::Encode works with user provided memory and environment",
              "[run_length_encode][device]",
              CUB_SMALL)
{
  auto d_in           = c2h::device_vector<int>{0, 2, 2, 9, 5, 5, 5, 8};
  auto d_unique_out   = c2h::device_vector<int>(8, thrust::no_init);
  auto d_counts_out   = c2h::device_vector<int>(8, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);
  const int num_items = static_cast<int>(d_in.size());

  size_t expected_bytes{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRunLengthEncode::Encode(
      nullptr,
      expected_bytes,
      d_in.begin(),
      d_unique_out.begin(),
      d_counts_out.begin(),
      d_num_runs_out.begin(),
      num_items));
  auto temp          = c2h::device_vector<cuda::std::uint8_t>(expected_bytes, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(temp.data());

  const auto test_encode = [&](const auto& env) {
    size_t num_bytes = 0;
    REQUIRE(
      cudaSuccess
      == cub::DeviceRunLengthEncode::Encode(
        nullptr,
        num_bytes,
        d_in.begin(),
        d_unique_out.begin(),
        d_counts_out.begin(),
        d_num_runs_out.begin(),
        num_items,
        env));
    REQUIRE(num_bytes == expected_bytes);

    REQUIRE(
      cudaSuccess
      == cub::DeviceRunLengthEncode::Encode(
        temp_storage,
        num_bytes,
        d_in.begin(),
        d_unique_out.begin(),
        d_counts_out.begin(),
        d_num_runs_out.begin(),
        num_items,
        env));
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    const c2h::device_vector<int> expected_unique{0, 2, 9, 5, 8};
    const c2h::device_vector<int> expected_counts{1, 2, 1, 3, 1};
    const c2h::device_vector<int> expected_num_runs{5};

    REQUIRE(d_num_runs_out == expected_num_runs);
    d_unique_out.resize(d_num_runs_out[0]);
    d_counts_out.resize(d_num_runs_out[0]);
    REQUIRE(d_unique_out == expected_unique);
    REQUIRE(d_counts_out == expected_counts);
  };

  test_with_custom_streams(test_encode);
}

CUB_TEST_CASE("DeviceRunLengthEncode::NonTrivialRuns works with user provided memory and environment",
              "[run_length_encode][device]",
              CUB_SMALL)
{
  auto d_in           = c2h::device_vector<int>{0, 2, 2, 9, 5, 5, 5, 8};
  auto d_offsets_out  = c2h::device_vector<int>(8, thrust::no_init);
  auto d_lengths_out  = c2h::device_vector<int>(8, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);
  const int num_items = static_cast<int>(d_in.size());

  size_t expected_bytes{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceRunLengthEncode::NonTrivialRuns(
      nullptr,
      expected_bytes,
      d_in.begin(),
      d_offsets_out.begin(),
      d_lengths_out.begin(),
      d_num_runs_out.begin(),
      num_items));
  auto temp          = c2h::device_vector<cuda::std::uint8_t>(expected_bytes, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(temp.data());

  const auto test_non_trivial_runs = [&](const auto& env) {
    size_t num_bytes = 0;
    REQUIRE(
      cudaSuccess
      == cub::DeviceRunLengthEncode::NonTrivialRuns(
        nullptr,
        num_bytes,
        d_in.begin(),
        d_offsets_out.begin(),
        d_lengths_out.begin(),
        d_num_runs_out.begin(),
        num_items,
        env));
    REQUIRE(num_bytes == expected_bytes);

    REQUIRE(
      cudaSuccess
      == cub::DeviceRunLengthEncode::NonTrivialRuns(
        temp_storage,
        num_bytes,
        d_in.begin(),
        d_offsets_out.begin(),
        d_lengths_out.begin(),
        d_num_runs_out.begin(),
        num_items,
        env));
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    const c2h::device_vector<int> expected_offsets{1, 4};
    const c2h::device_vector<int> expected_lengths{2, 3};
    const c2h::device_vector<int> expected_num_runs{2};

    REQUIRE(d_num_runs_out == expected_num_runs);
    d_offsets_out.resize(d_num_runs_out[0]);
    d_lengths_out.resize(d_num_runs_out[0]);
    REQUIRE(d_offsets_out == expected_offsets);
    REQUIRE(d_lengths_out == expected_lengths);
  };

  test_with_custom_streams(test_non_trivial_runs);
}

// Before the environment parameter, the two-phase overloads took `cudaStream_t stream = nullptr`, so callers passing
// nullptr or a literal 0 for the stream exist. Both must keep compiling and keep running on the default stream.
CUB_TEST_CASE("DeviceRunLengthEncode two-phase overloads accept legacy null stream arguments",
              "[run_length_encode][device]",
              CUB_SMALL)
{
  auto d_in           = c2h::device_vector<int>{0, 2, 2, 9, 5, 5, 5, 8};
  auto d_unique_out   = c2h::device_vector<int>(8, thrust::no_init);
  auto d_counts_out   = c2h::device_vector<int>(8, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);
  const int num_items = static_cast<int>(d_in.size());

  const auto encode_on = [&](const auto& stream) {
    size_t temp_storage_bytes = 0;
    REQUIRE(
      cudaSuccess
      == cub::DeviceRunLengthEncode::Encode(
        nullptr,
        temp_storage_bytes,
        d_in.begin(),
        d_unique_out.begin(),
        d_counts_out.begin(),
        d_num_runs_out.begin(),
        num_items,
        stream));

    c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
    const stream_scope scope{cudaStream_t{}};
    REQUIRE(
      cudaSuccess
      == cub::DeviceRunLengthEncode::Encode(
        thrust::raw_pointer_cast(temp_storage.data()),
        temp_storage_bytes,
        d_in.begin(),
        d_unique_out.begin(),
        d_counts_out.begin(),
        d_num_runs_out.begin(),
        num_items,
        stream));
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  };

  SECTION("nullptr")
  {
    encode_on(nullptr);
  }

  SECTION("literal 0")
  {
    encode_on(0);
  }

  const c2h::device_vector<int> expected_unique{0, 2, 9, 5, 8};
  const c2h::device_vector<int> expected_counts{1, 2, 1, 3, 1};
  const c2h::device_vector<int> expected_num_runs{5};

  REQUIRE(d_num_runs_out == expected_num_runs);
  d_unique_out.resize(d_num_runs_out[0]);
  d_counts_out.resize(d_num_runs_out[0]);
  REQUIRE(d_unique_out == expected_unique);
  REQUIRE(d_counts_out == expected_counts);
}

// Runs the two-phase overload wrapped by two_phase with the given environment: queries the temporary storage size
// and executes with user provided storage.
template <class TwoPhaseFn, class EnvT>
void run_two_phase(TwoPhaseFn two_phase, const EnvT& env)
{
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == two_phase(nullptr, temp_storage_bytes, env));

  c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  REQUIRE(cudaSuccess == two_phase(thrust::raw_pointer_cast(temp_storage.data()), temp_storage_bytes, env));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

CUB_TEST("DeviceRunLengthEncode::Encode can be tuned with user provided memory",
         "[run_length_encode][device]",
         CUB_SMALL,
         block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  constexpr int num_items                  = 256;

  auto d_block_size = c2h::device_vector<unsigned int>(1, 0);
  const block_size_extracting_constant_iterator d_in(42, thrust::raw_pointer_cast(d_block_size.data()));

  auto d_unique_out   = c2h::device_vector<int>(1, thrust::no_init);
  auto d_counts_out   = c2h::device_vector<int>(1, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);

  run_two_phase(
    [&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRunLengthEncode::Encode(
        d_temp_storage,
        temp_storage_bytes,
        d_in,
        d_unique_out.begin(),
        d_counts_out.begin(),
        d_num_runs_out.begin(),
        num_items,
        env);
    },
    cuda::execution::tune(rle_encode_tuning<target_block_size>{}));

  REQUIRE(d_num_runs_out[0] == 1);
  REQUIRE(d_unique_out[0] == 42);
  REQUIRE(d_counts_out[0] == num_items);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceRunLengthEncode::NonTrivialRuns can be tuned with user provided memory",
         "[run_length_encode][device]",
         CUB_SMALL,
         block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  constexpr int num_items                  = 256;

  auto d_block_size = c2h::device_vector<unsigned int>(1, 0);
  const block_size_extracting_constant_iterator d_in(42, thrust::raw_pointer_cast(d_block_size.data()));

  auto d_offsets_out  = c2h::device_vector<int>(1, thrust::no_init);
  auto d_lengths_out  = c2h::device_vector<int>(1, thrust::no_init);
  auto d_num_runs_out = c2h::device_vector<int>(1, thrust::no_init);

  run_two_phase(
    [&](void* d_temp_storage, size_t& temp_storage_bytes, const auto& env) {
      return cub::DeviceRunLengthEncode::NonTrivialRuns(
        d_temp_storage,
        temp_storage_bytes,
        d_in,
        d_offsets_out.begin(),
        d_lengths_out.begin(),
        d_num_runs_out.begin(),
        num_items,
        env);
    },
    cuda::execution::tune(rle_non_trivial_runs_tuning<target_block_size>{}));

  REQUIRE(d_num_runs_out[0] == 1);
  REQUIRE(d_offsets_out[0] == 0);
  REQUIRE(d_lengths_out[0] == num_items);
  REQUIRE(d_block_size[0] == target_block_size);
}

#endif // TEST_LAUNCH == 0

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test RleEncodePolicy properties", "[run_length_encode][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::RleEncodePolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::RleEncodePolicy>);

  // aggregate init
  constexpr auto p1 = cub::RleEncodePolicy{
    cub::RleAlgorithm::lookback,
    {128,
     7,
     cub::BLOCK_LOAD_DIRECT,
     cub::LOAD_DEFAULT,
     cub::BLOCK_SCAN_WARP_SCANS,
     {cub::LookbackDelayAlgorithm::fixed_delay, 832, 1165}},
    {32, 8, 5, 3, 5, 3, 128, 32}};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::RleEncodePolicy{
    .algorithm = cub::RleAlgorithm::lookback,
    .lookback =
      cub::RleLookbackPolicy{
        .threads_per_block = 128,
        .items_per_thread  = 7,
        .load_algorithm    = cub::BLOCK_LOAD_DIRECT,
        .load_modifier     = cub::LOAD_DEFAULT,
        .scan_algorithm    = cub::BLOCK_SCAN_WARP_SCANS,
        .lookback_delay =
          cub::LookbackDelayPolicy{
            .kind = cub::LookbackDelayAlgorithm::fixed_delay, .delay = 832, .l2_write_latency = 1165}},
    .lookahead = cub::RleLookaheadPolicy{
      .items_per_thread            = 32,
      .compute_warps               = 8,
      .key_ring_stages             = 5,
      .pos_ring_stages             = 3,
      .poll_items_per_thread       = 5,
      .dense_poll_items_per_thread = 3,
      .dense_mode_runs_per_tile    = 128,
      .flag_staging_threshold      = 32}};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2 = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  auto to_string = [](const auto& p) {
    std::ostringstream os;
    os << p;
    // the stream that CUB logs the policy with must format it like a standard stream with std::boolalpha
    std::ostringstream alpha_os;
    alpha_os << std::boolalpha << p;
    cub::detail::log_stream log_os;
    log_os << p;
    REQUIRE(alpha_os.str() == log_os.c_str());
    return os.str();
  };
  REQUIRE(
    to_string(p1)
    == "RleEncodePolicy { .algorithm = RleAlgorithm::lookback"
       ", .lookback = RleLookbackPolicy { .threads_per_block = 128, .items_per_thread = 7"
       ", .load_algorithm = BLOCK_LOAD_DIRECT, .load_modifier = LOAD_DEFAULT"
       ", .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
       ", .lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
       ", .delay = 832, .l2_write_latency = 1165 } }"
       ", .lookahead = RleLookaheadPolicy { .items_per_thread = 32, .compute_warps = 8"
       ", .key_ring_stages = 5, .pos_ring_stages = 3"
       ", .poll_items_per_thread = 5, .dense_poll_items_per_thread = 3"
       ", .dense_mode_runs_per_tile = 128, .flag_staging_threshold = 32 } }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test RleNonTrivialRunsPolicy properties", "[run_length_encode][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::RleNonTrivialRunsPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::RleNonTrivialRunsPolicy>);

  // aggregate init
  constexpr auto p1 = cub::RleNonTrivialRunsPolicy{
    cub::RleNonTrivialRunsAlgorithm::lookback,
    {128,
     7,
     cub::BlockLoadAlgorithm::BLOCK_LOAD_WARP_TRANSPOSE,
     cub::CacheLoadModifier::LOAD_LDG,
     false,
     cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS,
     {cub::LookbackDelayAlgorithm::fixed_delay, 350, 450}}};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::RleNonTrivialRunsPolicy{
    .algorithm = cub::RleNonTrivialRunsAlgorithm::lookback,
    .lookback  = cub::RleNonTrivialRunsLookbackPolicy{
      .threads_per_block       = 128,
      .items_per_thread        = 7,
      .load_algorithm          = cub::BlockLoadAlgorithm::BLOCK_LOAD_WARP_TRANSPOSE,
      .load_modifier           = cub::CacheLoadModifier::LOAD_LDG,
      .store_with_time_slicing = false,
      .scan_algorithm          = cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS,
      .lookback_delay          = cub::LookbackDelayPolicy{
        .kind = cub::LookbackDelayAlgorithm::fixed_delay, .delay = 350, .l2_write_latency = 450}}};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2 = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  auto to_string = [](const auto& p) {
    std::ostringstream os;
    os << p;
    // the stream that CUB logs the policy with must format it like a standard stream with std::boolalpha
    std::ostringstream alpha_os;
    alpha_os << std::boolalpha << p;
    cub::detail::log_stream log_os;
    log_os << p;
    REQUIRE(alpha_os.str() == log_os.c_str());
    return os.str();
  };
  REQUIRE(to_string(p1)
          == "RleNonTrivialRunsPolicy { .algorithm = RleNonTrivialRunsAlgorithm::lookback"
             ", .lookback = RleNonTrivialRunsLookbackPolicy { .threads_per_block = 128, .items_per_thread = 7"
             ", .load_algorithm = BLOCK_LOAD_WARP_TRANSPOSE, .load_modifier = LOAD_LDG"
             ", .store_with_time_slicing = 0, .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
             ", .lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
             ", .delay = 350, .l2_write_latency = 450 } } }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
