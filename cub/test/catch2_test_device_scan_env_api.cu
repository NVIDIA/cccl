// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/future_value.cuh>
#include <cub/device/device_scan.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/argument>
#include <cuda/devices>
#include <cuda/execution.determinism.h>
#include <cuda/execution.require.h>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/stream>

#include <iostream>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

#if _CCCL_STD_VER >= 2020
#  include <cub/block/block_load.cuh>
#  include <cub/block/block_scan.cuh>
#  include <cub/block/block_store.cuh>
#  include <cub/device/dispatch/tuning/common.cuh>
#  include <cub/device/dispatch/tuning/tuning_scan.cuh>
#  include <cub/thread/thread_load.cuh>

#  include <cuda/execution.tune.h>
#endif // _CCCL_STD_VER >= 2020

CUB_TEST("cub::DeviceScan::ExclusiveScan accepts run_to_run determinism requirements", "[scan][env]", CUB_SMALL)
{
  // example-begin exclusive-scan-env-determinism
  const auto op   = cuda::std::plus{};
  auto input      = thrust::device_vector<int>{0, 1, 2, 3};
  auto output     = thrust::device_vector<int>(4);
  const auto init = 0;

  const auto env = cuda::execution::require(cuda::execution::determinism::run_to_run);

  const auto error = cub::DeviceScan::ExclusiveScan(input.begin(), output.begin(), op, init, input.size(), env);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::ExclusiveScan failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{0, 0, 1, 3};
  // example-end exclusive-scan-env-determinism

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::ExclusiveScan accepts stream and not_guaranteed determinism", "[scan][env]", CUB_SMALL)
{
  // example-begin exclusive-scan-env-stream
  const auto op   = cuda::std::plus{};
  auto input      = thrust::device_vector<float>{0.0f, 1.0f, 2.0f, 3.0f};
  auto output     = thrust::device_vector<float>(4);
  const auto init = 1.0f;

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};
  const auto req_env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);
  const auto env     = cuda::std::execution::env{stream_ref, req_env};

  const auto error = cub::DeviceScan::ExclusiveScan(input.begin(), output.begin(), op, init, input.size(), env);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::ExclusiveScan failed with status: " << error << '\n';
  }

  const thrust::device_vector<float> expected{1.0f, 1.0f, 2.0f, 4.0f};
  // example-end exclusive-scan-env-stream
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::ExclusiveSum accepts run_to_run determinism requirements", "[scan][env]", CUB_SMALL)
{
  // example-begin exclusive-sum-env-determinism
  auto input  = thrust::device_vector<int>{0, 1, 2, 3};
  auto output = thrust::device_vector<int>(4);

  const auto env = cuda::execution::require(cuda::execution::determinism::run_to_run);

  const auto error = cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), input.size(), env);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::ExclusiveSum failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{0, 0, 1, 3};
  // example-end exclusive-sum-env-determinism

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::ExclusiveSum accepts stream and not_guaranteed determinism", "[scan][env]", CUB_SMALL)
{
  // example-begin exclusive-sum-env-stream
  auto input  = thrust::device_vector<float>{0.0f, 1.0f, 2.0f, 3.0f};
  auto output = thrust::device_vector<float>(4);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};
  const auto req_env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);
  const auto env     = cuda::std::execution::env{stream_ref, req_env};

  const auto error = cub::DeviceScan::ExclusiveSum(input.begin(), output.begin(), input.size(), env);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::ExclusiveSum failed with status: " << error << '\n';
  }

  const thrust::device_vector<float> expected{0.0f, 0.0f, 1.0f, 3.0f};
  // example-end exclusive-sum-env-stream
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::InclusiveSum accepts run_to_run determinism requirements", "[scan][env]", CUB_SMALL)
{
  // example-begin inclusive-sum-env-determinism
  auto input  = thrust::device_vector<int>{1, 2, 3, 4};
  auto output = thrust::device_vector<int>(4);

  const auto env = cuda::execution::require(cuda::execution::determinism::run_to_run);

  const auto error = cub::DeviceScan::InclusiveSum(input.begin(), output.begin(), input.size(), env);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveSum failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{1, 3, 6, 10};
  // example-end inclusive-sum-env-determinism

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::InclusiveSum accepts stream and not_guaranteed determinism", "[scan][env]", CUB_SMALL)
{
  // example-begin inclusive-sum-env-stream
  auto input  = thrust::device_vector<float>{1.0f, 2.0f, 3.0f, 4.0f};
  auto output = thrust::device_vector<float>(4);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};
  const auto req_env = cuda::execution::require(cuda::execution::determinism::not_guaranteed);
  const auto env     = cuda::std::execution::env{stream_ref, req_env};

  const auto error = cub::DeviceScan::InclusiveSum(input.begin(), output.begin(), input.size(), env);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveSum failed with status: " << error << '\n';
  }

  const thrust::device_vector<float> expected{1.0f, 3.0f, 6.0f, 10.0f};
  // example-end inclusive-sum-env-stream
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::ExclusiveScan with FutureValue accepts environment", "[scan][env]", CUB_SMALL)
{
  // example-begin exclusive-scan-future-env-determinism
  auto input  = thrust::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto output = thrust::device_vector<int>(7);

  auto init_value_vec    = thrust::device_vector<int>{5};
  const auto future_init = cub::FutureValue<int>(thrust::raw_pointer_cast(init_value_vec.data()));

  const auto env = cuda::execution::require(cuda::execution::determinism::run_to_run);

  const auto error =
    cub::DeviceScan::ExclusiveScan(input.begin(), output.begin(), cuda::std::plus{}, future_init, input.size(), env);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::ExclusiveScan (FutureValue) failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{5, 13, 19, 26, 31, 34, 34};
  // example-end exclusive-scan-future-env-determinism

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::ExclusiveScan with FutureValue accepts stream environment", "[scan][env]", CUB_SMALL)
{
  // example-begin exclusive-scan-future-env-stream
  auto input  = thrust::device_vector<int>{1, 2, 3, 4};
  auto output = thrust::device_vector<int>(4);

  auto init_value_vec    = thrust::device_vector<int>{10};
  const auto future_init = cub::FutureValue<int>(thrust::raw_pointer_cast(init_value_vec.data()));

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceScan::ExclusiveScan(
    input.begin(), output.begin(), cuda::std::plus{}, future_init, input.size(), stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::ExclusiveScan (FutureValue) failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{10, 11, 13, 16};
  // example-end exclusive-scan-future-env-stream
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::InclusiveScan accepts environment", "[scan][env]", CUB_SMALL)
{
  // example-begin inclusive-scan-env-basic
  constexpr auto op = cuda::std::plus{};
  auto input        = thrust::device_vector<int>{1, 2, 3, 4};
  auto output       = thrust::device_vector<int>(4);

  const auto error = cub::DeviceScan::InclusiveScan(input.begin(), output.begin(), op, input.size());
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveScan failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{1, 3, 6, 10};
  // example-end inclusive-scan-env-basic

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::InclusiveScan accepts stream environment", "[scan][env]", CUB_SMALL)
{
  // example-begin inclusive-scan-env-stream
  const auto op = cuda::std::plus{};
  auto input    = thrust::device_vector<float>{1.0f, 2.0f, 3.0f, 4.0f};
  auto output   = thrust::device_vector<float>(4);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceScan::InclusiveScan(input.begin(), output.begin(), op, input.size(), stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveScan failed with status: " << error << '\n';
  }

  const thrust::device_vector<float> expected{1.0f, 3.0f, 6.0f, 10.0f};
  // example-end inclusive-scan-env-stream
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::InclusiveScanInit accepts environment", "[scan][env]", CUB_SMALL)
{
  // example-begin inclusive-scan-init-env-basic
  constexpr auto op   = cuda::std::plus{};
  auto input          = thrust::device_vector<int>{1, 2, 3, 4};
  auto output         = thrust::device_vector<int>(4);
  constexpr auto init = 10;

  const auto error = cub::DeviceScan::InclusiveScanInit(input.begin(), output.begin(), op, init, input.size());
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveScanInit failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{11, 13, 16, 20};
  // example-end inclusive-scan-init-env-basic

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::InclusiveScanInit with args::deferred accepts environment", "[scan][env]", CUB_SMALL)
{
  // example-begin inclusive-scan-future-init-env
  const auto op = cuda::std::plus{};
  auto input    = thrust::device_vector<int>{1, 2, 3, 4};
  auto output   = thrust::device_vector<int>(4);

  auto init_value_vec    = thrust::device_vector<int>{10};
  const auto future_init = cuda::args::deferred(init_value_vec.begin());

  const auto env = cuda::execution::require(cuda::execution::determinism::run_to_run);

  const auto error =
    cub::DeviceScan::InclusiveScanInit(input.begin(), output.begin(), op, future_init, input.size(), env);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveScanInit (FutureValue) failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{11, 13, 16, 20};
  // example-end inclusive-scan-future-init-env

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::InclusiveScanInit accepts stream environment", "[scan][env]", CUB_SMALL)
{
  // example-begin inclusive-scan-init-env-stream
  const auto op   = cuda::std::plus{};
  auto input      = thrust::device_vector<float>{1.0f, 2.0f, 3.0f, 4.0f};
  auto output     = thrust::device_vector<float>(4);
  const auto init = 10.0f;

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error =
    cub::DeviceScan::InclusiveScanInit(input.begin(), output.begin(), op, init, input.size(), stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveScanInit failed with status: " << error << '\n';
  }

  const thrust::device_vector<float> expected{11.0f, 13.0f, 16.0f, 20.0f};
  // example-end inclusive-scan-init-env-stream
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

CUB_TEST("cub::DeviceScan::ExclusiveSum in-place accepts stream", "[scan][env]", CUB_SMALL)
{
  // example-begin exclusive-sum-inplace-env
  auto data = thrust::device_vector<int>{1, 2, 3, 4};

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceScan::ExclusiveSum(data.begin(), static_cast<int>(data.size()), stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::ExclusiveSum in-place failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{0, 1, 3, 6};
  // example-end exclusive-sum-inplace-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(data == expected);
}

CUB_TEST("cub::DeviceScan::ExclusiveScan in-place accepts stream", "[scan][env]", CUB_SMALL)
{
  // example-begin exclusive-scan-inplace-env
  auto data = thrust::device_vector<int>{1, 2, 3, 4};

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error =
    cub::DeviceScan::ExclusiveScan(data.begin(), cuda::std::plus{}, 42, static_cast<int>(data.size()), stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::ExclusiveScan in-place failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{42, 43, 45, 48};
  // example-end exclusive-scan-inplace-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(data == expected);
}

CUB_TEST("cub::DeviceScan::ExclusiveScan with FutureValue in-place accepts stream", "[scan][env]", CUB_SMALL)
{
  // example-begin exclusive-scan-future-inplace-env
  auto data = thrust::device_vector<int>{1, 2, 3, 4};

  auto init_value_vec    = thrust::device_vector<int>{10};
  const auto future_init = cub::FutureValue<int>(thrust::raw_pointer_cast(init_value_vec.data()));

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceScan::ExclusiveScan(
    data.begin(), cuda::std::plus{}, future_init, static_cast<int>(data.size()), stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::ExclusiveScan (FutureValue) in-place failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{10, 11, 13, 16};
  // example-end exclusive-scan-future-inplace-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(data == expected);
}

CUB_TEST("cub::DeviceScan::InclusiveSum in-place accepts stream", "[scan][env]", CUB_SMALL)
{
  // example-begin inclusive-sum-inplace-env
  auto data = thrust::device_vector<int>{1, 2, 3, 4};

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceScan::InclusiveSum(data.begin(), static_cast<int>(data.size()), stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveSum in-place failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{1, 3, 6, 10};
  // example-end inclusive-sum-inplace-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(data == expected);
}

CUB_TEST("cub::DeviceScan::InclusiveScan in-place accepts stream", "[scan][env]", CUB_SMALL)
{
  // example-begin inclusive-scan-inplace-env
  auto data = thrust::device_vector<int>{1, 2, 3, 4};

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error =
    cub::DeviceScan::InclusiveScan(data.begin(), cuda::std::plus{}, static_cast<int>(data.size()), stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveScan in-place failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{1, 3, 6, 10};
  // example-end inclusive-scan-inplace-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(data == expected);
}

#if _CCCL_STD_VER >= 2020

// example-begin exclusive-sum-policy-selector
struct ScanPolicySelector
{
  __host__ __device__ constexpr auto operator()(cuda::compute_capability cc) const -> cub::ScanPolicy
  {
    return {
      .algorithm = cub::ScanAlgorithm::lookback,
      .lookback =
        cub::ScanLookbackPolicy{
          .threads_per_block = 256,
          .items_per_thread  = cc > cuda::compute_capability{9, 0} ? 15 : 12,
          .load_algorithm    = cub::BLOCK_LOAD_WARP_TRANSPOSE,
          .load_modifier     = cub::LOAD_DEFAULT,
          .store_algorithm   = cub::BLOCK_STORE_WARP_TRANSPOSE,
          .scan_algorithm    = cub::BLOCK_SCAN_WARP_SCANS,
          .lookback_delay =
            cub::LookbackDelayPolicy{
              .kind = cub::LookbackDelayAlgorithm::fixed_delay, .delay = 832, .l2_write_latency = 1165}},
      .lookahead = cub::ScanLookaheadPolicy{} // ignored since algorithm is lookback
    };
  }
};
// example-end exclusive-sum-policy-selector

CUB_TEST("cub::DeviceScan::ExclusiveSum accepts a custom policy selector", "[scan][env]", CUB_SMALL)
{
  // example-begin exclusive-sum-tuning
  auto input  = thrust::device_vector<int>{1, 2, 3, 4};
  auto output = thrust::device_vector<int>(4, thrust::no_init);

  const auto error = cub::DeviceScan::ExclusiveSum(
    input.begin(), output.begin(), input.size(), cuda::execution::tune(ScanPolicySelector{}));
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::ExclusiveSum failed with status: " << error << '\n';
  }

  thrust::device_vector<int> expected{0, 1, 3, 6};
  // example-end exclusive-sum-tuning

  REQUIRE(error == cudaSuccess);
  REQUIRE(output == expected);
}

#endif // _CCCL_STD_VER >= 2020
