// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// TODO(bgruber): drop this test with CCCL 4.0 when we drop the select if dispatcher

#define CCCL_IGNORE_DEPRECATED_API

#include "insert_nested_NVTX_range_guard.h"

#include <cub/agent/agent_select_if.cuh>
#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/dispatch_select_if.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_device.cuh>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/stream>

#include <cstddef>

#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

using namespace cub;

template <class InputT>
struct my_policy_hub
{
  struct MaxPolicy : cub::detail::chained_policy<500, MaxPolicy, MaxPolicy>
  {
    static constexpr int nominal_4b_items_per_thread = 10;
    static constexpr int items_per_thread =
      cuda::std::clamp(nominal_4b_items_per_thread * 4 / int{sizeof(InputT)}, 1, nominal_4b_items_per_thread);
    using SelectIfPolicyT =
      AgentSelectIfPolicy<128,
                          items_per_thread,
                          BLOCK_LOAD_DIRECT,
                          LOAD_CA,
                          BLOCK_SCAN_WARP_SCANS,
                          cub::detail::fixed_delay_constructor_t<350, 450>>;
  };
};

CUB_TEST("DispatchSelectIf::Dispatch: custom policy hub", "[select_if][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t  = int;
  using offset_t = int;

  const auto in         = c2h::make_device_buffer<value_t>(stream, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  auto out              = c2h::make_device_buffer<value_t>(stream, in.size(), cuda::no_init);
  auto num_selected_out = c2h::make_device_buffer<offset_t>(stream, 1, 0);
  constexpr cuda::std::array<value_t, 5> expected{0, 2, 4, 6, 8};

  using policy_hub_t = my_policy_hub<value_t>;
  using dispatch_t =
    DispatchSelectIf<const value_t*,
                     NullType*,
                     value_t*,
                     offset_t*,
                     cuda::__is_even,
                     NullType,
                     offset_t,
                     SelectImpl::Select,
                     policy_hub_t>;

  size_t temp_size = 0;
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      nullptr,
      temp_size,
      in.data(),
      nullptr,
      out.data(),
      num_selected_out.data(),
      cuda::__is_even{},
      NullType{},
      static_cast<offset_t>(in.size()),
      stream.get()));
  auto temp_storage = c2h::make_device_buffer<unsigned char>(stream, temp_size, cuda::no_init);
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      temp_storage.data(),
      temp_size,
      in.data(),
      nullptr,
      out.data(),
      num_selected_out.data(),
      cuda::__is_even{},
      NullType{},
      static_cast<offset_t>(in.size()),
      stream.get()));

  REQUIRE(c2h::read_single(stream, num_selected_out) == static_cast<offset_t>(expected.size()));
  auto actual = c2h::make_host_buffer<value_t>(stream, expected.size(), cuda::no_init);
  c2h::copy_to_host(stream, out.first(expected.size()), actual);
  REQUIRE_THAT_QUIET(actual, Catch::Matchers::RangeEquals(expected));
}
