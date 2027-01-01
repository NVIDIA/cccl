// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// TODO(bgruber): drop this test with CCCL 4.0 when we drop the unique by key dispatcher

#define CCCL_IGNORE_DEPRECATED_API

#include "insert_nested_NVTX_range_guard.h"

#include <cub/agent/agent_unique_by_key.cuh>
#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/dispatch/dispatch_unique_by_key.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_device.cuh>

#include <cuda/buffer>
#include <cuda/std/functional>

#include <cstddef>

#include "catch2_test_unique_by_key.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

using namespace cub;

template <class KeyT, class ValueT>
struct my_policy_hub
{
  // from Policy500 of the CUB unique-by-key tunings
  struct MaxPolicy : cub::detail::chained_policy<500, MaxPolicy, MaxPolicy>
  {
    using UniqueByKeyPolicyT =
      AgentUniqueByKeyPolicy<128,
                             9,
                             BLOCK_LOAD_WARP_TRANSPOSE,
                             LOAD_LDG,
                             BLOCK_SCAN_WARP_SCANS,
                             cub::detail::default_delay_constructor_t<int>>;
  };
};

CUB_TEST("DispatchUniqueByKey::Dispatch: custom policy hub", "[select_unique_by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t    = int;
  using value_t  = int;
  using offset_t = int;
  using eq_op_t  = cuda::std::equal_to<>;

  const auto keys_in    = c2h::make_device_buffer<key_t>(stream, {1, 1, 2, 2, 2, 3, 1});
  const auto vals_in    = c2h::make_device_buffer<value_t>(stream, {10, 11, 20, 21, 22, 30, 40});
  auto keys_out         = c2h::make_device_buffer<key_t>(stream, keys_in.size(), cuda::no_init);
  auto vals_out         = c2h::make_device_buffer<value_t>(stream, vals_in.size(), cuda::no_init);
  auto num_selected_out = c2h::make_device_buffer<offset_t>(stream, 1, cuda::no_init);

  const auto expected_keys = c2h::make_host_buffer<key_t>(stream, {1, 2, 3, 1});
  const auto expected_vals = c2h::make_host_buffer<value_t>(stream, {10, 20, 30, 40});

  using policy_hub_t = my_policy_hub<key_t, value_t>;
  using dispatch_t =
    DispatchUniqueByKey<const key_t*, const value_t*, key_t*, value_t*, offset_t*, eq_op_t, offset_t, policy_hub_t>;

  std::size_t temp_size = 0;
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      nullptr,
      temp_size,
      keys_in.data(),
      vals_in.data(),
      keys_out.data(),
      vals_out.data(),
      num_selected_out.data(),
      eq_op_t{},
      static_cast<offset_t>(keys_in.size()),
      stream.get()));
  auto temp_storage = c2h::make_device_buffer<unsigned char>(stream, temp_size, cuda::no_init);
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      temp_storage.data(),
      temp_size,
      keys_in.data(),
      vals_in.data(),
      keys_out.data(),
      vals_out.data(),
      num_selected_out.data(),
      eq_op_t{},
      static_cast<offset_t>(keys_in.size()),
      stream.get()));

  const auto num_selected = static_cast<std::size_t>(c2h::read_single(stream, num_selected_out));
  REQUIRE(num_selected == expected_keys.size());
  require_unique_by_key_prefix(stream, keys_out, expected_keys, num_selected);
  require_unique_by_key_prefix(stream, vals_out, expected_vals, num_selected);
}
