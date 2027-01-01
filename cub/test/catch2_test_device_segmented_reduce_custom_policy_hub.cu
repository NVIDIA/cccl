// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// TODO(bgruber): drop this test with CCCL 4.0 when we drop the segmented reduce dispatcher

// disable deprecation warnings for DispatchSegmentedReduce and AgentReducePolicy
#define CCCL_IGNORE_DEPRECATED_API

#include "insert_nested_NVTX_range_guard.h"

#include <cub/agent/agent_reduce.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/device/dispatch/dispatch_segmented_reduce.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_device.cuh>

#include <cuda/buffer>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/stream>

#include <cstddef>

#include "catch2_test_device_reduce.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

using namespace cub;

template <typename AccumT, typename OffsetT, typename ReductionOpT>
struct my_policy_hub
{
  // from Policy500 of the CUB segmented reduce tunings
  struct MaxPolicy : cub::detail::chained_policy<500, MaxPolicy, MaxPolicy>
  {
    using ReducePolicy          = AgentReducePolicy<256, 20, AccumT, 4, BLOCK_REDUCE_WARP_REDUCTIONS, LOAD_LDG>;
    using SingleTilePolicy      = ReducePolicy;
    using SegmentedReducePolicy = ReducePolicy;
  };
};

CUB_TEST("DispatchSegmentedReduce::Dispatch: custom policy hub", "[segmented][reduce][device]", CUB_SMALL)
{
  using input_t     = int;
  using output_t    = int;
  using offset_t    = int;
  using reduction_t = cuda::std::plus<>;
  using accum_t     = cuda::std::__accumulator_t<reduction_t, input_t, output_t>;

  const auto stream    = c2h::make_current_device_stream();
  const auto h_offsets = c2h::make_host_buffer<offset_t>(stream, {0, 3, 3, 7, 9, 15});
  auto offsets         = c2h::make_device_buffer<offset_t>(stream, h_offsets);
  const auto h_items   = c2h::make_host_buffer<input_t>(
    stream,
    {
      8, 6, 7, 5, 3, 0, 9, 25, 24, 6, 7, 2, 46, 8, 123, 2, 5, 3, 76, 48,
    });
  auto in_items           = c2h::make_device_buffer<input_t>(stream, h_items);
  const auto num_segments = static_cast<::cuda::std::int64_t>(offsets.size() - 1);

  auto out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);

  auto expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
  compute_segmented_problem_reference(h_items.cbegin(), h_offsets, reduction_t{}, accum_t{}, expected_result.begin());

  using policy_hub_t = my_policy_hub<accum_t, offset_t, reduction_t>;
  using dispatch_t   = DispatchSegmentedReduce<
    input_t*,
    output_t*,
    const offset_t*,
    const offset_t*,
    offset_t,
    reduction_t,
    output_t,
    accum_t,
    policy_hub_t>;

  size_t temp_size = 0;
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      nullptr,
      temp_size,
      in_items.data(),
      out_result.data(),
      num_segments,
      offsets.data(),
      offsets.data() + 1,
      reduction_t{},
      output_t{},
      stream.get()));
  auto temp_storage = c2h::make_device_buffer<unsigned char>(stream, temp_size, cuda::no_init);
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      temp_storage.data(),
      temp_size,
      in_items.data(),
      out_result.data(),
      num_segments,
      offsets.data(),
      offsets.data() + 1,
      reduction_t{},
      output_t{},
      stream.get()));

  REQUIRE_THAT(out_result, c2h::Equals(stream, expected_result));
}
