// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// TODO(bgruber): drop this test with CCCL 4.0 when we drop the reduce-by-key dispatcher

#define CCCL_IGNORE_DEPRECATED_API

#include "insert_nested_NVTX_range_guard.h"

#include <cub/agent/agent_reduce_by_key.cuh>
#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/dispatch/dispatch_reduce_by_key.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_device.cuh>

#include <cuda/buffer>
#include <cuda/std/functional>

#include <cstddef>

#include <driver_types.h>

#include "catch2_test_reduce_by_key.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

using namespace cub;

template <class ReductionOpT, class AccumT, class KeyT>
struct my_policy_hub
{
  // from Policy500 of the CUB reduce-by-key tunings
  struct MaxPolicy : cub::detail::chained_policy<500, MaxPolicy, MaxPolicy>
  {
    using ReduceByKeyPolicyT =
      AgentReduceByKeyPolicy<128,
                             6,
                             BLOCK_LOAD_DIRECT,
                             LOAD_LDG,
                             BLOCK_SCAN_WARP_SCANS,
                             cub::detail::default_reduce_by_key_delay_constructor_t<AccumT, int>>;
  };
};

CUB_TEST("DispatchReduceByKey::Dispatch: custom policy hub", "[reduce_by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t          = int;
  using value_t        = int;
  using offset_t       = int;
  using equality_op_t  = cuda::std::equal_to<>;
  using reduction_op_t = cuda::std::plus<>;
  using accum_t        = cuda::std::__accumulator_t<reduction_op_t, value_t, value_t>;

  const auto h_keys_in   = c2h::make_host_buffer<key_t>(stream, {1, 1, 2, 2, 2, 3, 3});
  const auto h_values_in = c2h::make_host_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7});

  auto d_keys_in        = c2h::make_device_buffer<key_t>(stream, h_keys_in);
  auto d_values_in      = c2h::make_device_buffer<value_t>(stream, h_values_in);
  auto d_keys_out       = c2h::make_device_buffer<key_t>(stream, h_keys_in.size(), cuda::no_init);
  auto d_aggregates_out = c2h::make_device_buffer<value_t>(stream, h_values_in.size(), cuda::no_init);
  auto d_num_runs       = c2h::make_device_buffer<offset_t>(stream, 1, cuda::no_init);

  const auto expected_keys   = c2h::make_host_buffer<key_t>(stream, {1, 2, 3});
  const auto expected_values = c2h::make_host_buffer<value_t>(stream, {3, 12, 13});

  using policy_hub_t = my_policy_hub<reduction_op_t, accum_t, key_t>;
  using dispatch_t   = cub::DispatchReduceByKey<
    key_t*,
    key_t*,
    value_t*,
    value_t*,
    offset_t*,
    equality_op_t,
    reduction_op_t,
    offset_t,
    accum_t,
    policy_hub_t>;

  size_t temp_size = 0;
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      nullptr,
      temp_size,
      d_keys_in.data(),
      d_keys_out.data(),
      d_values_in.data(),
      d_aggregates_out.data(),
      d_num_runs.data(),
      equality_op_t{},
      reduction_op_t{},
      static_cast<offset_t>(h_keys_in.size()),
      stream.get()));
  auto temp_storage = c2h::make_device_buffer<unsigned char>(stream, temp_size, cuda::no_init);
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      temp_storage.data(),
      temp_size,
      d_keys_in.data(),
      d_keys_out.data(),
      d_values_in.data(),
      d_aggregates_out.data(),
      d_num_runs.data(),
      equality_op_t{},
      reduction_op_t{},
      static_cast<offset_t>(h_keys_in.size()),
      stream.get()));

  REQUIRE(c2h::read_single(stream, d_num_runs) == static_cast<offset_t>(expected_keys.size()));
  check_reduce_by_key_prefix(stream, d_keys_out, expected_keys);
  check_reduce_by_key_prefix(stream, d_aggregates_out, expected_values);
}
