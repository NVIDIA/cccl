// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/key_value_pair.cuh>
#include <cub/device/device_segmented_reduce.cuh>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/memory.h>

#include <cuda/devices>
#include <cuda/execution.determinism.h>
#include <cuda/execution.require.h>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/utility>
#include <cuda/stream>

#include <iostream>
#include <limits>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

#if _CCCL_STD_VER >= 2020
#  include <cub/block/block_reduce.cuh>
#  include <cub/device/dispatch/tuning/tuning_reduce.cuh>
#  include <cub/device/dispatch/tuning/tuning_segmented_reduce.cuh>
#  include <cub/thread/thread_load.cuh>

#  include <cuda/execution.tune.h>
#endif // _CCCL_STD_VER >= 2020

CUB_TEST("cub::DeviceSegmentedReduce::Sum accepts env with stream and determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  // example-begin segmented-reduce-sum-env-both
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const auto req_env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);
  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};
  const auto env = ::cuda::std::execution::env{req_env, stream_ref};

  const auto error =
    cub::DeviceSegmentedReduce::Sum(d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, env);
  const thrust::device_vector<int> expected{21, 0, 17};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Sum failed with status: " << error << '\n';
  }
  // example-end segmented-reduce-sum-env-both

  stream.sync();
  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Sum accepts stream", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin segmented-reduce-sum-env-stream
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceSegmentedReduce::Sum(
    d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, stream_ref);
  const thrust::device_vector<int> expected{21, 0, 17};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Sum failed with status: " << error << '\n';
  }
  // example-end segmented-reduce-sum-env-stream

  stream.sync();
  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Sum accepts run_to_run determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  // example-begin segmented-reduce-sum-env-determinism
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::run_to_run);

  const auto error =
    cub::DeviceSegmentedReduce::Sum(d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, env);
  const thrust::device_vector<int> expected{21, 0, 17};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Sum failed with status: " << error << '\n';
  }
  // example-end segmented-reduce-sum-env-determinism

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Sum accepts not_guaranteed determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  // example-begin segmented-reduce-sum-env-non-determinism
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);

  const auto error =
    cub::DeviceSegmentedReduce::Sum(d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, env);
  const thrust::device_vector<int> expected{21, 0, 17};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Sum failed with status: " << error << '\n';
  }
  // example-end segmented-reduce-sum-env-non-determinism

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Reduce env-based API", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin segmented-reduce-reduce-env-stream
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceSegmentedReduce::Reduce(
    d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, ::cuda::std::plus<>{}, 0, stream_ref);
  const thrust::device_vector<int> expected{21, 0, 17};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Reduce failed with status: " << error << '\n';
  }
  // example-end segmented-reduce-reduce-env-stream
  stream.sync();

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Min env-based API", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin segmented-reduce-min-env
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceSegmentedReduce::Min(
    d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, stream_ref);
  const thrust::device_vector<int> expected{6, std::numeric_limits<int>::max(), 0};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Min failed with status: " << error << '\n';
  }
  // example-end segmented-reduce-min-env
  stream.sync();

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Max env-based API", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin segmented-reduce-max-env
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceSegmentedReduce::Max(
    d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, stream_ref);
  const thrust::device_vector<int> expected{8, std::numeric_limits<int>::lowest(), 9};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Max failed with status: " << error << '\n';
  }
  // example-end segmented-reduce-max-env
  stream.sync();

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMin env-based API", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin segmented-reduce-argmin-env
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<cub::KeyValuePair<int, int>> d_out(3);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceSegmentedReduce::ArgMin(
    d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, stream_ref);

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMin failed with status: " << error << '\n';
  }
  // example-end segmented-reduce-argmin-env
  stream.sync();

  const thrust::device_vector<cub::KeyValuePair<int, int>> expected{
    {1, 6},
    {1, std::numeric_limits<int>::max()},
    {2, 0},
  };
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMax env-based API", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin segmented-reduce-argmax-env
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<cub::KeyValuePair<int, int>> d_out(3);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceSegmentedReduce::ArgMax(
    d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, stream_ref);

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMax failed with status: " << error << '\n';
  }
  // example-end segmented-reduce-argmax-env
  stream.sync();

  const thrust::device_vector<cub::KeyValuePair<int, int>> expected{
    {0, 8},
    {1, std::numeric_limits<int>::lowest()},
    {3, 9},
  };
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::Min accepts run_to_run determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::run_to_run);

  const auto error =
    cub::DeviceSegmentedReduce::Min(d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, env);
  const thrust::device_vector<int> expected{6, std::numeric_limits<int>::max(), 0};

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Min accepts not_guaranteed determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);

  const auto error =
    cub::DeviceSegmentedReduce::Min(d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, env);
  const thrust::device_vector<int> expected{6, std::numeric_limits<int>::max(), 0};

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Max accepts run_to_run determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::run_to_run);

  const auto error =
    cub::DeviceSegmentedReduce::Max(d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, env);
  const thrust::device_vector<int> expected{8, std::numeric_limits<int>::lowest(), 9};

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Max accepts not_guaranteed determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);

  const auto error =
    cub::DeviceSegmentedReduce::Max(d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, env);
  const thrust::device_vector<int> expected{8, std::numeric_limits<int>::lowest(), 9};

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMin accepts run_to_run determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<cub::KeyValuePair<int, int>> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::run_to_run);

  const auto error =
    cub::DeviceSegmentedReduce::ArgMin(d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  REQUIRE(error == cudaSuccess);

  const thrust::device_vector<cub::KeyValuePair<int, int>> expected{
    {1, 6},
    {1, std::numeric_limits<int>::max()},
    {2, 0},
  };
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMin accepts not_guaranteed determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<cub::KeyValuePair<int, int>> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);

  const auto error =
    cub::DeviceSegmentedReduce::ArgMin(d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  REQUIRE(error == cudaSuccess);

  const thrust::device_vector<cub::KeyValuePair<int, int>> expected{
    {1, 6},
    {1, std::numeric_limits<int>::max()},
    {2, 0},
  };
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMax accepts run_to_run determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<cub::KeyValuePair<int, int>> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::run_to_run);

  const auto error =
    cub::DeviceSegmentedReduce::ArgMax(d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  REQUIRE(error == cudaSuccess);

  const thrust::device_vector<cub::KeyValuePair<int, int>> expected{
    {0, 8},
    {1, std::numeric_limits<int>::lowest()},
    {3, 9},
  };
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMax accepts not_guaranteed determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<cub::KeyValuePair<int, int>> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);

  const auto error =
    cub::DeviceSegmentedReduce::ArgMax(d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  REQUIRE(error == cudaSuccess);

  const thrust::device_vector<cub::KeyValuePair<int, int>> expected{
    {0, 8},
    {1, std::numeric_limits<int>::lowest()},
    {3, 9},
  };
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::Reduce accepts run_to_run determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  // example-begin segmented-reduce-reduce-env-determinism
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::run_to_run);

  const auto error = cub::DeviceSegmentedReduce::Reduce(
    d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, ::cuda::std::plus<>{}, 0, env);
  const thrust::device_vector<int> expected{21, 0, 17};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Reduce failed with status: " << error << '\n';
  }
  // example-end segmented-reduce-reduce-env-determinism

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Reduce accepts not_guaranteed determinism requirements",
         "[segmented_reduce][env]",
         CUB_SMALL)
{
  const int num_segments               = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3);

  const auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);

  const auto error = cub::DeviceSegmentedReduce::Reduce(
    d_in.begin(), d_out.begin(), num_segments, d_offsets_it, d_offsets_it + 1, ::cuda::std::plus<>{}, 0, env);
  const thrust::device_vector<int> expected{21, 0, 17};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Reduce failed with status: " << error << '\n';
  }

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}
CUB_TEST("cub::DeviceSegmentedReduce::Reduce fixed-size env-based API", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-reduce-env
  const int num_segments = 2;
  const int segment_size = 3;
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0};
  thrust::device_vector<int> d_out(2);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceSegmentedReduce::Reduce(
    d_in.begin(), d_out.begin(), num_segments, segment_size, ::cuda::std::plus<>{}, 0, stream_ref);
  const thrust::device_vector<int> expected{21, 8};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Reduce (fixed-size) failed with status: " << error << '\n';
  }
  // example-end fixed-size-segmented-reduce-reduce-env
  stream.sync();

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Sum fixed-size env-based API", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-sum-env
  const int num_segments = 2;
  const int segment_size = 3;
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0};
  thrust::device_vector<int> d_out(2);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error =
    cub::DeviceSegmentedReduce::Sum(d_in.begin(), d_out.begin(), num_segments, segment_size, stream_ref);
  const thrust::device_vector<int> expected{21, 8};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Sum (fixed-size) failed with status: " << error << '\n';
  }
  // example-end fixed-size-segmented-reduce-sum-env
  stream.sync();

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Min fixed-size env-based API", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-min-env
  const int num_segments = 2;
  const int segment_size = 3;
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0};
  thrust::device_vector<int> d_out(2);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error =
    cub::DeviceSegmentedReduce::Min(d_in.begin(), d_out.begin(), num_segments, segment_size, stream_ref);
  const thrust::device_vector<int> expected{6, 0};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Min (fixed-size) failed with status: " << error << '\n';
  }
  // example-end fixed-size-segmented-reduce-min-env
  stream.sync();

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::Max fixed-size env-based API", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-max-env
  const int num_segments = 2;
  const int segment_size = 3;
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0};
  thrust::device_vector<int> d_out(2);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error =
    cub::DeviceSegmentedReduce::Max(d_in.begin(), d_out.begin(), num_segments, segment_size, stream_ref);
  const thrust::device_vector<int> expected{8, 5};

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Max (fixed-size) failed with status: " << error << '\n';
  }
  // example-end fixed-size-segmented-reduce-max-env
  stream.sync();

  REQUIRE(d_out == expected);
  REQUIRE(error == cudaSuccess);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMin fixed-size env-based API", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-argmin-env
  const int num_segments = 2;
  const int segment_size = 3;
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0};
  thrust::device_vector<cuda::std::pair<int, int>> d_out(2);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error =
    cub::DeviceSegmentedReduce::ArgMin(d_in.begin(), d_out.begin(), num_segments, segment_size, stream_ref);

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMin (fixed-size) failed with status: " << error << '\n';
  }
  // example-end fixed-size-segmented-reduce-argmin-env
  stream.sync();

  const thrust::device_vector<cuda::std::pair<int, int>> expected{{1, 6}, {2, 0}};
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedReduce::ArgMax fixed-size env-based API", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin fixed-size-segmented-reduce-argmax-env
  const int num_segments = 2;
  const int segment_size = 3;
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0};
  thrust::device_vector<cuda::std::pair<int, int>> d_out(2);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error =
    cub::DeviceSegmentedReduce::ArgMax(d_in.begin(), d_out.begin(), num_segments, segment_size, stream_ref);

  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::ArgMax (fixed-size) failed with status: " << error << '\n';
  }
  // example-end fixed-size-segmented-reduce-argmax-env
  stream.sync();

  const thrust::device_vector<cuda::std::pair<int, int>> expected{{0, 8}, {0, 5}};
  REQUIRE(d_out == expected);
}

#if _CCCL_STD_VER >= 2020

// example-begin segmented-reduce-sum-policy-selector
struct SegmentedReducePolicySelector
{
  __host__ __device__ constexpr auto operator()(cuda::compute_capability cc) const -> cub::SegmentedReducePolicy
  {
    auto rp = cub::ReducePassPolicy{
      .threads_per_block = 128,
      .items_per_thread  = cc > cuda::compute_capability{9, 0} ? 11 : 7,
      .vec_size          = 4,
      .reduce_algorithm  = cub::BLOCK_REDUCE_WARP_REDUCTIONS,
      .load_modifier     = cub::LOAD_LDG};
    return {
      .large_reduce  = rp,
      .medium_reduce = {.threads_per_block = rp.threads_per_block,
                        .threads_per_warp  = 32,
                        .items_per_thread  = rp.items_per_thread,
                        .vec_size          = rp.vec_size,
                        .load_modifier     = rp.load_modifier},
      .small_reduce  = {.threads_per_block = rp.threads_per_block,
                        .threads_per_warp  = 1,
                        .items_per_thread  = rp.items_per_thread,
                        .vec_size          = rp.vec_size,
                        .load_modifier     = rp.load_modifier}};
  }
};
// example-end segmented-reduce-sum-policy-selector

CUB_TEST("cub::DeviceSegmentedReduce::Sum accepts a custom policy selector", "[segmented_reduce][env]", CUB_SMALL)
{
  // example-begin segmented-reduce-sum-tuning
  int num_segments                     = 3;
  thrust::device_vector<int> d_offsets = {0, 3, 3, 7};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  thrust::device_vector<int> d_out(3, thrust::no_init);

  const auto error = cub::DeviceSegmentedReduce::Sum(
    d_in.begin(),
    d_out.begin(),
    num_segments,
    d_offsets_it,
    d_offsets_it + 1,
    cuda::execution::tune(SegmentedReducePolicySelector{}));
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedReduce::Sum failed with status: " << error << '\n';
  }

  thrust::device_vector<int> expected{21, 0, 17};
  // example-end segmented-reduce-sum-tuning

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

#endif // _CCCL_STD_VER >= 2020
