// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// TODO(bgruber): Drop this entire test in CCCL 4.0 when we drop all CUB dispatchers
// This file tests calling cub::DispatchReduce directly

// disable deprecation warnings for DispatchReduce and AgentReducePolicy
#define CCCL_IGNORE_DEPRECATED_API

#include "insert_nested_NVTX_range_guard.h"

#include <cub/agent/agent_reduce.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/device/dispatch/dispatch_reduce.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_device.cuh>

#include <cuda/buffer>
#include <cuda/std/functional>

#include <cstddef>
#include <cstdint>

#include "catch2_test_device_reduce.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

using value_types = c2h::type_list<std::int8_t, std::int16_t, std::int32_t, std::int64_t, float, double>;

template <typename AccumT>
struct policy_hub_t
{
  struct policy_t : cub::detail::chained_policy<300, policy_t, policy_t>
  {
    static constexpr int threads_per_block  = 256;
    static constexpr int items_per_thread   = 16;
    static constexpr int items_per_vec_load = 4;

    using ReducePolicy =
      cub::AgentReducePolicy<threads_per_block,
                             items_per_thread,
                             AccumT,
                             items_per_vec_load,
                             cub::BLOCK_REDUCE_WARP_REDUCTIONS,
                             cub::LOAD_DEFAULT>;

    using SingleTilePolicy      = ReducePolicy;
    using SegmentedReducePolicy = ReducePolicy;
  };

  using MaxPolicy = policy_t;
};

CUB_TEST("Dispatch reduce can be called with custom policy_hub", "[reduce][device]", CUB_SMALL, value_types)
{
  const auto stream = c2h::make_current_device_stream();

  using T            = c2h::get<0, TestType>;
  using offset_t     = int32_t;
  using init_value_t = T;
  using op_t         = cuda::std::plus<>;
  using accum_t      = cuda::std::__accumulator_t<op_t, T, T>;

  const int num_items = 12'345;

  // Prepare input data and output
  const auto in_items = c2h::make_device_buffer<T>(stream, num_items, T{42});

  auto out_result = c2h::make_device_buffer<T>(stream, 1, cuda::no_init);

  // Run test
  using dispatch_t = cub::
    DispatchReduce<const T*, T*, offset_t, op_t, init_value_t, accum_t, ::cuda::std::identity, policy_hub_t<accum_t>>;

  size_t temp_storage_bytes = 0;
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      nullptr, temp_storage_bytes, in_items.data(), out_result.data(), num_items, op_t{}, init_value_t{}, stream.get()));

  auto temp_storage = c2h::make_device_buffer<char>(stream, temp_storage_bytes, cuda::no_init);
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      temp_storage.data(),
      temp_storage_bytes,
      in_items.data(),
      out_result.data(),
      num_items,
      op_t{},
      init_value_t{},
      stream.get()));

  // Verify result
  auto host_items = c2h::make_host_buffer<T>(stream, in_items.size(), cuda::no_init);
  c2h::copy_to_host(stream, in_items, host_items);
  const T expected_result =
    static_cast<T>(compute_single_problem_reference(host_items.begin(), host_items.end(), op_t{}, accum_t{}));
  REQUIRE(expected_result == c2h::read_single(stream, out_result));
}
