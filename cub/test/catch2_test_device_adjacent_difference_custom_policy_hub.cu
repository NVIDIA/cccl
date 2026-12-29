// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// TODO(bgruber): drop this test with CCCL 4.0 when we drop the adjacent difference dispatcher

// disable deprecation warnings for DispatchAdjacentDifference
#define CCCL_IGNORE_DEPRECATED_API

#include "insert_nested_NVTX_range_guard.h"

#include <cub/agent/agent_adjacent_difference.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_store.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/device/dispatch/dispatch_adjacent_difference.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_device.cuh>

#include <cuda/buffer>
#include <cuda/std/functional>

#include <cstddef>
#include <cstdint>
#include <numeric>

#include <driver_types.h>

#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

using namespace cub;

template <typename InputIteratorT>
struct my_policy_hub
{
  using ValueT = cub::detail::it_value_t<InputIteratorT>;

  // from Policy500 of the CUB adjacent difference tunings
  struct MaxPolicy : cub::detail::chained_policy<500, MaxPolicy, MaxPolicy>
  {
    using AdjacentDifferencePolicy =
      AgentAdjacentDifferencePolicy<128,
                                    Nominal8BItemsToItems<ValueT>(7),
                                    BLOCK_LOAD_WARP_TRANSPOSE,
                                    LOAD_LDG,
                                    BLOCK_STORE_WARP_TRANSPOSE>;
  };
};

CUB_TEST("DispatchAdjacentDifference::Dispatch: custom policy hub", "[device][adjacent_difference]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t            = int;
  using offset_t           = unsigned;
  using difference_op_t    = cuda::std::minus<>;
  const offset_t num_items = 12345;

  auto input     = c2h::gen_buffers<value_t>(stream, C2H_SEED(1), num_items);
  auto out_items = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto expected  = c2h::make_host_buffer<value_t>(stream, num_items, cuda::no_init);
  std::adjacent_difference(input.h_items.cbegin(), input.h_items.cend(), expected.begin(), cuda::std::minus<value_t>{});

  using policy_hub_t = my_policy_hub<value_t*>;
  using dispatch_t =
    DispatchAdjacentDifference<value_t*, value_t*, difference_op_t, offset_t, MayAlias::No, ReadOption::Left, policy_hub_t>;
  size_t temp_size = 0;
  REQUIRE(cudaSuccess
          == dispatch_t::Dispatch(
            nullptr, temp_size, input.d_items.data(), out_items.data(), num_items, difference_op_t{}, stream.get()));
  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, temp_size, cuda::no_init);
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      temp_storage.data(),
      temp_size,
      input.d_items.data(),
      out_items.data(),
      num_items,
      difference_op_t{},
      stream.get()));

  REQUIRE_THAT_QUIET(out_items, c2h::Equals(stream, expected));
}
