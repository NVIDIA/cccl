// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/detail/future_value.cuh>
#include <cub/device/device_scan.cuh>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/memory.h>

#include <cuda/argument>
#include <cuda/functional>
#include <cuda/std/cstdint>
#include <cuda/std/functional>

#include <cstddef>
#include <cstdint>
#include <iostream>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/vector.h>

CUB_TEST("Device inclusive scan works", "[scan][device]", CUB_SMALL)
{
  // example-begin device-inclusive-scan-basic
  thrust::device_vector<int> input{0, -1, 2, -3, 4, -5, 6};
  thrust::device_vector<int> out(input.size());

  const int init = 1;
  size_t temp_storage_bytes{};

  const auto query_error = cub::DeviceScan::InclusiveScanInit(
    nullptr, temp_storage_bytes, input.begin(), out.begin(), cuda::maximum<>{}, init, static_cast<int>(input.size()));
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveScanInit failed with status: " << query_error << '\n';
  }

  // Allocate temporary storage for inclusive scan
  thrust::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);

  // Run inclusive prefix sum
  const auto error = cub::DeviceScan::InclusiveScanInit(
    thrust::raw_pointer_cast(temp_storage.data()),
    temp_storage_bytes,
    input.begin(),
    out.begin(),
    cuda::maximum<>{},
    init,
    static_cast<int>(input.size()));
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveScanInit failed with status: " << error << '\n';
  }

  const thrust::host_vector<int> expected{1, 1, 2, 2, 4, 4, 6};
  // example-end device-inclusive-scan-basic
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(expected == out);
}

CUB_TEST("cub::DeviceScan::ExclusiveSum non-env overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> input(1);
  thrust::device_vector<int> out(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(nullptr, temp_storage_bytes, input.begin(), out.begin(), 1));
}

CUB_TEST("cub::DeviceScan::ExclusiveSum non-env in-place overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> data(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSum(nullptr, temp_storage_bytes, data.begin(), 1));
}

CUB_TEST("cub::DeviceScan::ExclusiveScan non-env overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> input(1);
  thrust::device_vector<int> out(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveScan(
            nullptr, temp_storage_bytes, input.begin(), out.begin(), cuda::std::plus<>{}, 5, 1));
}

CUB_TEST("cub::DeviceScan::ExclusiveScan non-env in-place overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> data(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveScan(nullptr, temp_storage_bytes, data.begin(), cuda::std::plus<>{}, 5, 1));
}

CUB_TEST("cub::DeviceScan::ExclusiveScan FutureValue non-env overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> input(1);
  thrust::device_vector<int> out(1);
  thrust::device_vector<int> init_storage(1, 5);
  const auto future_init    = cub::FutureValue<int>(thrust::raw_pointer_cast(init_storage.data()));
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveScan(
            nullptr, temp_storage_bytes, input.begin(), out.begin(), cuda::std::plus<>{}, future_init, 1));
}

CUB_TEST("cub::DeviceScan::ExclusiveScan FutureValue non-env in-place overload is not ambiguous",
         "[scan][device]",
         CUB_SMALL)
{
  thrust::device_vector<int> data(1);
  thrust::device_vector<int> init_storage(1, 5);
  const auto future_init    = cub::FutureValue<int>(thrust::raw_pointer_cast(init_storage.data()));
  size_t temp_storage_bytes = 0;
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveScan(nullptr, temp_storage_bytes, data.begin(), cuda::std::plus<>{}, future_init, 1));
}

CUB_TEST("cub::DeviceScan::InclusiveSum non-env overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> input(1);
  thrust::device_vector<int> out(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveSum(nullptr, temp_storage_bytes, input.begin(), out.begin(), 1));
}

CUB_TEST("cub::DeviceScan::InclusiveSum non-env in-place overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> data(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveSum(nullptr, temp_storage_bytes, data.begin(), 1));
}

CUB_TEST("cub::DeviceScan::InclusiveScan non-env overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> input(1);
  thrust::device_vector<int> out(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::InclusiveScan(nullptr, temp_storage_bytes, input.begin(), out.begin(), cuda::std::plus<>{}, 1));
}

CUB_TEST("cub::DeviceScan::InclusiveScan non-env in-place overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> data(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(
    cudaSuccess == cub::DeviceScan::InclusiveScan(nullptr, temp_storage_bytes, data.begin(), cuda::std::plus<>{}, 1));
}

CUB_TEST("cub::DeviceScan::InclusiveScanInit non-env overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> input(1);
  thrust::device_vector<int> out(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScanInit(
            nullptr, temp_storage_bytes, input.begin(), out.begin(), cuda::std::plus<>{}, 5, 1));
}

CUB_TEST("cub::DeviceScan::InclusiveScanInit args::deferred non-env overload is not ambiguous",
         "[scan][device]",
         CUB_SMALL)
{
  thrust::device_vector<int> input(1);
  thrust::device_vector<int> out(1);
  thrust::device_vector<int> init_storage(1, 5);
  const auto deferred_init  = cuda::args::deferred(init_storage.begin());
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScanInit(
            nullptr, temp_storage_bytes, input.begin(), out.begin(), cuda::std::plus<>{}, deferred_init, 1));
}

CUB_TEST("cub::DeviceScan::InclusiveScanInit args::deferred non-env overload works", "[scan][device]", CUB_SMALL)
{
  // example-begin device-inclusive-scan-init-deferred
  thrust::device_vector<int> input{0, -1, 2, -3, 4, -5, 6};
  thrust::device_vector<int> out(input.size());
  thrust::device_vector<int> init_storage{1};
  const auto deferred_init = cuda::args::deferred(init_storage.begin());

  size_t temp_storage_bytes{};
  const auto query_error = cub::DeviceScan::InclusiveScanInit(
    nullptr,
    temp_storage_bytes,
    input.begin(),
    out.begin(),
    cuda::maximum<>{},
    deferred_init,
    static_cast<int>(input.size()));
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveScanInit failed with status: " << query_error << '\n';
  }

  thrust::device_vector<std::uint8_t> temp_storage(temp_storage_bytes);

  const auto error = cub::DeviceScan::InclusiveScanInit(
    thrust::raw_pointer_cast(temp_storage.data()),
    temp_storage_bytes,
    input.begin(),
    out.begin(),
    cuda::maximum<>{},
    deferred_init,
    static_cast<int>(input.size()));
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceScan::InclusiveScanInit failed with status: " << error << '\n';
  }

  const thrust::host_vector<int> expected{1, 1, 2, 2, 4, 4, 6};
  // example-end device-inclusive-scan-init-deferred
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);

  REQUIRE(expected == out);
}

CUB_TEST("cub::DeviceScan::InclusiveScanInit accepts a runtime-bounded deferred initial value",
         "[scan][device]",
         CUB_SMALL)
{
  c2h::device_vector<int> input{1, 2, 3, 4};
  c2h::device_vector<int> single_phase_output(input.size());
  c2h::device_vector<int> two_phase_output(input.size());
  c2h::device_vector<int> init_storage{10};
  const auto init     = cuda::args::deferred{init_storage.begin(), cuda::args::bounds(0, 10)};
  const int num_items = static_cast<int>(input.size());
  const c2h::device_vector<int> expected{11, 13, 16, 20};

  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScanInit(
            input.begin(), single_phase_output.begin(), cuda::std::plus<>{}, init, num_items));
  REQUIRE(single_phase_output == expected);

  size_t temp_storage_bytes{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::InclusiveScanInit(
      nullptr, temp_storage_bytes, input.begin(), two_phase_output.begin(), cuda::std::plus<>{}, init, num_items));
  c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes);
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::InclusiveScanInit(
      thrust::raw_pointer_cast(temp_storage.data()),
      temp_storage_bytes,
      input.begin(),
      two_phase_output.begin(),
      cuda::std::plus<>{},
      init,
      num_items));
  REQUIRE(two_phase_output == expected);
}

CUB_TEST("cub::DeviceScan::ExclusiveSumByKey non-env overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> keys(1);
  thrust::device_vector<int> values_in(1);
  thrust::device_vector<int> values_out(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveSumByKey(
            nullptr, temp_storage_bytes, keys.begin(), values_in.begin(), values_out.begin(), 1));
}

CUB_TEST("cub::DeviceScan::ExclusiveScanByKey non-env overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> keys(1);
  thrust::device_vector<int> values_in(1);
  thrust::device_vector<int> values_out(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveScanByKey(
      nullptr, temp_storage_bytes, keys.begin(), values_in.begin(), values_out.begin(), cuda::std::plus<>{}, 5, 1));
}

CUB_TEST("cub::DeviceScan::InclusiveSumByKey non-env overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> keys(1);
  thrust::device_vector<int> values_in(1);
  thrust::device_vector<int> values_out(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveSumByKey(
            nullptr, temp_storage_bytes, keys.begin(), values_in.begin(), values_out.begin(), 1));
}

CUB_TEST("cub::DeviceScan::InclusiveScanByKey non-env overload is not ambiguous", "[scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> keys(1);
  thrust::device_vector<int> values_in(1);
  thrust::device_vector<int> values_out(1);
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScanByKey(
            nullptr, temp_storage_bytes, keys.begin(), values_in.begin(), values_out.begin(), cuda::std::plus<>{}, 1));
}
