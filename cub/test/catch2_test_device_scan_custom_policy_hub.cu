// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// TODO(bgruber): drop this test with CCCL 4.0 when we drop the scan dispatcher

// disable deprecation warnings for DispatchScan
#define CCCL_IGNORE_DEPRECATED_API

#include "insert_nested_NVTX_range_guard.h"

#include <cub/agent/agent_scan.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_store.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/dispatch_scan.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_device.cuh>

#include <cuda/buffer>
#include <cuda/std/functional>

#include <cstddef>
#include <cstdint>

#include "catch2_test_scan_reference.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

using namespace cub;

template <typename InputValueT, typename OutputValueT, typename AccumT, typename OffsetT, typename ScanOpT>
struct my_policy_hub
{
  // from Policy500 of the CUB scan tunings
  struct MaxPolicy : cub::detail::chained_policy<500, MaxPolicy, MaxPolicy>
  {
    using ScanPolicyT =
      AgentScanPolicy<128, 12, AccumT, BLOCK_LOAD_DIRECT, LOAD_CA, BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED, BLOCK_SCAN_RAKING>;
  };
};

CUB_TEST("DispatchScan::Dispatch: custom policy hub", "[scan][device]", CUB_SMALL)
{
  using value_t            = int;
  using offset_t           = unsigned;
  using scan_op_t          = cuda::std::plus<>;
  using accum_t            = cuda::std::__accumulator_t<scan_op_t, value_t, value_t>;
  const offset_t num_items = 12345;

  const auto stream = c2h::make_current_device_stream();

  auto in_items  = c2h::make_device_buffer<value_t>(stream, num_items, value_t{});
  auto out_items = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  c2h::gen(stream, C2H_SEED(1), in_items.subspan(0));

  auto expected   = c2h::make_host_buffer<value_t>(stream, num_items, value_t{});
  auto host_items = c2h::make_host_buffer<value_t>(stream, in_items);
  stream.sync();
  compute_inclusive_scan_reference(host_items.cbegin(), host_items.cend(), expected.begin(), scan_op_t{}, value_t{});

  using policy_hub_t = my_policy_hub<value_t, value_t, accum_t, offset_t, scan_op_t>;
  using dispatch_t =
    DispatchScan<value_t*, value_t*, scan_op_t, NullType, offset_t, accum_t, ForceInclusive::No, policy_hub_t>;
  size_t temp_size = 0;
  REQUIRE(cudaSuccess
          == dispatch_t::Dispatch(
            nullptr, temp_size, in_items.data(), out_items.data(), scan_op_t{}, NullType{}, num_items, stream.get()));
  auto temp_storage = c2h::make_device_buffer<uint8_t>(stream, temp_size, cuda::no_init);
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      temp_storage.data(),
      temp_size,
      in_items.data(),
      out_items.data(),
      scan_op_t{},
      NullType{},
      num_items,
      stream.get()));

  REQUIRE_THAT_QUIET(out_items, c2h::Equals(stream, expected));
}
