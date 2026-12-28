// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// TODO(bgruber): drop this test with CCCL 4.0 when we drop DispatchScanByKey

// disable deprecation warnings for DispatchScanByKey
#define CCCL_IGNORE_DEPRECATED_API

#include "insert_nested_NVTX_range_guard.h"

#include <cub/agent/agent_scan_by_key.cuh>
#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_store.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/device/dispatch/dispatch_scan_by_key.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_device.cuh>

#include <cuda/buffer>
#include <cuda/std/functional>

#include <cstddef>

#include <driver_types.h>

#include "catch2_test_device_scan.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

using namespace cub;

template <typename KeysInputIteratorT, typename AccumT>
struct my_policy_hub
{
  using key_t = cub::detail::it_value_t<KeysInputIteratorT>;

  // from Policy500 of the CUB scan-by-key tunings
  struct MaxPolicy : cub::detail::chained_policy<500, MaxPolicy, MaxPolicy>
  {
    using ScanByKeyPolicyT =
      AgentScanByKeyPolicy<128,
                           6,
                           BLOCK_LOAD_WARP_TRANSPOSE,
                           LOAD_CA,
                           BLOCK_SCAN_WARP_SCANS,
                           BLOCK_STORE_WARP_TRANSPOSE,
                           cub::detail::default_reduce_by_key_delay_constructor_t<AccumT, int>>;
  };
};

CUB_TEST("DispatchScanByKey::Dispatch: custom policy hub", "[scan_by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t     = int;
  using value_t   = int;
  using offset_t  = unsigned int;
  using scan_op_t = cuda::std::plus<>;
  using eq_op_t   = cuda::std::equal_to<>;
  using accum_t   = cuda::std::__accumulator_t<scan_op_t, value_t, value_t>;

  const auto d_keys =
    c2h::make_device_buffer<key_t>(stream, {1, 1, 23, 2, 2, 1, 35, 2, 4, 67, 8, 2, 6, 8, 434, 6, 8, 8});
  const auto d_values =
    c2h::make_device_buffer<value_t>(stream, {3, 4, 1, 2, 3, 5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});

  auto d_out = c2h::make_device_buffer<value_t>(stream, d_values.size(), cuda::no_init);

  auto expected    = c2h::make_host_buffer<value_t>(stream, d_values.size(), cuda::no_init);
  auto host_keys   = c2h::make_host_buffer<key_t>(stream, d_keys);
  auto host_values = c2h::make_host_buffer<value_t>(stream, d_values);
  stream.sync();
  compute_inclusive_scan_by_key_reference(
    host_values.cbegin(), host_keys.cbegin(), expected.begin(), scan_op_t{}, eq_op_t{}, d_values.size());

  using policy_hub_t = my_policy_hub<key_t*, accum_t>;
  using dispatch_t =
    DispatchScanByKey<const key_t*, const value_t*, value_t*, eq_op_t, scan_op_t, NullType, offset_t, accum_t, policy_hub_t>;

  size_t temp_size = 0;
  auto num_items   = static_cast<offset_t>(d_values.size());
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      nullptr,
      temp_size,
      d_keys.data(),
      d_values.data(),
      d_out.data(),
      eq_op_t{},
      scan_op_t{},
      NullType{},
      num_items,
      stream.get()));
  auto temp_storage = c2h::make_device_buffer<unsigned char>(stream, temp_size, cuda::no_init);
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      temp_storage.data(),
      temp_size,
      d_keys.data(),
      d_values.data(),
      d_out.data(),
      eq_op_t{},
      scan_op_t{},
      NullType{},
      num_items,
      stream.get()));

  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
}
