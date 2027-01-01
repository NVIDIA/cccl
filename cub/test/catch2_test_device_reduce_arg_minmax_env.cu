// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/dispatch/tuning/tuning_reduce.cuh>
#include <cub/thread/thread_load.cuh>

#include <cuda/buffer>
#include <cuda/devices>
#if TEST_LAUNCH != 1
#  include <cuda/algorithm>
#  include <cuda/execution>
#endif
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cstddef>

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceReduce::ArgMinMax, device_arg_minmax);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceReduce::ArgMinLastMax, device_arg_minlastmax);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

template <typename... Args>
cudaError_t call_argminmax_api(bool last_max, Args&&... args)
{
  return last_max ? cub::DeviceReduce::ArgMinLastMax(::cuda::std::forward<Args>(args)...)
                  : cub::DeviceReduce::ArgMinMax(::cuda::std::forward<Args>(args)...);
}

template <typename... Args>
void call_argminmax_launch_wrapper(bool last_max, Args&&... args)
{
  if (last_max)
  {
    device_arg_minlastmax(::cuda::std::forward<Args>(args)...);
  }
  else
  {
    device_arg_minmax(::cuda::std::forward<Args>(args)...);
  }
}

// Custom tuning that forces a specific block size, used to verify a tuning environment reaches the kernel.
template <int ThreadsPerBlock>
struct reduce_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::ReducePolicy
  {
    const auto policy =
      cub::ReducePassPolicy{ThreadsPerBlock, 1, 1, cub::BLOCK_REDUCE_WARP_REDUCTIONS, cub::LOAD_DEFAULT};
    return {policy, policy};
  }
};

template <int ThreadsPerBlock>
struct reduce_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::ReducePolicy policy) const
    -> cub::ReducePolicy
  {
    policy.multi_tile.threads_per_block  = ThreadsPerBlock;
    policy.single_tile.threads_per_block = ThreadsPerBlock;
    return policy;
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 32>, cuda::std::integral_constant<unsigned int, 64>>;

#if TEST_LAUNCH == 0

CUB_TEST_CASE("Device ArgMin[Last]Max works with default environment", "[reduce][device]", CUB_SMALL)
{
  const bool last_max = GENERATE(false, true);

  const auto stream = c2h::make_current_device_stream();

  auto input     = c2h::make_device_buffer<float>(stream, 5, cuda::no_init);
  auto min_out   = c2h::make_device_buffer<float>(stream, 1, cuda::no_init);
  auto min_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);
  auto max_out   = c2h::make_device_buffer<float>(stream, 1, cuda::no_init);
  auto max_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);

  const auto host_input = c2h::make_host_buffer<float>(stream, {3.0f, 1.0f, 4.0f, 0.0f, 2.0f});

  // Queue setup after all allocations so none can implicitly complete the copy.
  cuda::copy_configuration config{};
  config.src_access_order = cuda::source_access_order::stream;
  cuda::copy_bytes(stream, host_input, input, config);

  // Order the streamless API after setup
  const auto default_stream = c2h::default_stream_ref();
  default_stream.wait(stream);
  auto error = call_argminmax_api(
    last_max,
    input.begin(),
    min_out.begin(),
    min_index.begin(),
    max_out.begin(),
    max_index.begin(),
    static_cast<::cuda::std::int64_t>(input.size()));
  REQUIRE(error == cudaSuccess);
  REQUIRE(c2h::read_single(default_stream, min_out) == 0.0f);
  REQUIRE(c2h::read_single(default_stream, min_index) == 3);
  REQUIRE(c2h::read_single(default_stream, max_out) == 4.0f);
  REQUIRE(c2h::read_single(default_stream, max_index) == 2);
}

#endif // TEST_LAUNCH == 0

CUB_TEST("Device ArgMin[Last]Max uses environment", "[reduce][device]", CUB_SMALL)
{
  const bool last_max = GENERATE(false, true);

  const auto stream = c2h::make_current_device_stream();
  const auto input  = c2h::make_device_buffer<float>(stream, {3.0f, 1.0f, 4.0f, 0.0f, 2.0f});

  auto min_out   = c2h::make_device_buffer<float>(stream, 1, cuda::no_init);
  auto min_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);
  auto max_out   = c2h::make_device_buffer<float>(stream, 1, cuda::no_init);
  auto max_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);

  const auto n = static_cast<::cuda::std::int64_t>(input.size());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == call_argminmax_api(
      last_max,
      nullptr,
      expected_bytes_allocated,
      input.begin(),
      min_out.begin(),
      min_index.begin(),
      max_out.begin(),
      max_index.begin(),
      n));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  call_argminmax_launch_wrapper(
    last_max, input.begin(), min_out.begin(), min_index.begin(), max_out.begin(), max_index.begin(), n, env);

  REQUIRE(c2h::read_single(stream, min_out) == 0.0f);
  REQUIRE(c2h::read_single(stream, min_index) == 3);
  REQUIRE(c2h::read_single(stream, max_out) == 4.0f);
  REQUIRE(c2h::read_single(stream, max_index) == 2);
}

CUB_TEST("Device ArgMin[Last]Max with compare_op uses environment", "[reduce][device]", CUB_SMALL)
{
  const bool last_max = GENERATE(false, true);

  const auto stream = c2h::make_current_device_stream();
  const auto input  = c2h::make_device_buffer<float>(stream, {3.0f, 1.0f, 4.0f, 0.0f, 2.0f});

  auto min_out   = c2h::make_device_buffer<float>(stream, 1, cuda::no_init);
  auto min_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);
  auto max_out   = c2h::make_device_buffer<float>(stream, 1, cuda::no_init);
  auto max_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);

  const auto n = static_cast<::cuda::std::int64_t>(input.size());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == call_argminmax_api(
      last_max,
      nullptr,
      expected_bytes_allocated,
      input.begin(),
      min_out.begin(),
      min_index.begin(),
      max_out.begin(),
      max_index.begin(),
      n,
      cuda::std::less{}));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  call_argminmax_launch_wrapper(
    last_max,
    input.begin(),
    min_out.begin(),
    min_index.begin(),
    max_out.begin(),
    max_index.begin(),
    n,
    cuda::std::less{},
    env);

  REQUIRE(c2h::read_single(stream, min_out) == 0.0f);
  REQUIRE(c2h::read_single(stream, min_index) == 3);
  REQUIRE(c2h::read_single(stream, max_out) == 4.0f);
  REQUIRE(c2h::read_single(stream, max_index) == 2);
}

#if TEST_LAUNCH == 0
CUB_TEST("Device ArgMin[Last]Max uses custom stream", "[reduce][device]", CUB_SMALL)
{
  const bool last_max = GENERATE(false, true);

  const auto stream = c2h::make_current_device_stream();
  // The maximum value 4 appears twice, so first-max and last-max disagree on the reported index.
  const auto input = c2h::make_device_buffer<float>(stream, {3.0f, 4.0f, 4.0f, 0.0f, 2.0f});
  const auto n     = static_cast<::cuda::std::int64_t>(input.size());

  auto min_out   = c2h::make_device_buffer<float>(stream, 1, cuda::no_init);
  auto min_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);
  auto max_out   = c2h::make_device_buffer<float>(stream, 1, cuda::no_init);
  auto max_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);

  const cuda::std::int64_t expected_max_index = last_max ? 2 : 1;

  const auto error = call_argminmax_api(
    last_max, input.begin(), min_out.begin(), min_index.begin(), max_out.begin(), max_index.begin(), n, stream);
  REQUIRE(error == cudaSuccess);
  REQUIRE(c2h::read_single(stream, min_out) == 0.0f);
  REQUIRE(c2h::read_single(stream, min_index) == 3);
  REQUIRE(c2h::read_single(stream, max_out) == 4.0f);
  REQUIRE(c2h::read_single(stream, max_index) == expected_max_index);
}
#endif // TEST_LAUNCH == 0

// Device-side (CDP) launch cannot apply a host-provided tuning environment, so skip it there (matches the other
// tuning tests in catch2_test_device_reduce_env.cu).
#if TEST_LAUNCH != 1
CUB_TEST("Device ArgMin[Last]Max can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const bool last_max = GENERATE(false, true);

  const auto stream = c2h::make_current_device_stream();

  auto d_block_size = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);
  using compare_t   = block_size_extracting_op<cuda::std::less<>>;
  const compare_t compare_op{d_block_size.data()};

  // The maximum value 4 appears twice, so first-max and last-max disagree on the reported index.
  const auto input = c2h::make_device_buffer<int>(stream, {3, 4, 4, 0, 2});
  const auto n     = static_cast<int>(input.size());

  auto min_out   = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);
  auto min_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);
  auto max_out   = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);
  auto max_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);

  const cuda::std::int64_t expected_max_index = last_max ? 2 : 1;

  auto env = stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(reduce_tuning<target_block_size>{})};

  call_argminmax_launch_wrapper(
    last_max, input.begin(), min_out.begin(), min_index.begin(), max_out.begin(), max_index.begin(), n, compare_op, env);

  REQUIRE(c2h::read_single(stream, min_out) == 0);
  REQUIRE(c2h::read_single(stream, min_index) == 3);
  REQUIRE(c2h::read_single(stream, max_out) == 4);
  REQUIRE(c2h::read_single(stream, max_index) == expected_max_index);
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST_CASE("Device ArgMin[Last]Max tuning can be modified", "[reduce][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production

  const auto stream = c2h::make_current_device_stream();

  const bool last_max = GENERATE(false, true);

  auto d_block_size = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);
  using compare_t   = block_size_extracting_op<cuda::std::less<>>;
  const compare_t compare_op{d_block_size.data()};

  const auto input = c2h::make_device_buffer<int>(stream, {3, 4, 4, 0, 2});
  const auto n     = static_cast<int>(input.size());

  auto min_out   = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);
  auto min_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);
  auto max_out   = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);
  auto max_index = c2h::make_device_buffer<cuda::std::int64_t>(stream, 1, cuda::no_init);

  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(reduce_tuning_transform<target_block_size>{})};

  {
    // A streamless wrapper may execute on its own stream.
    stream.sync();
    call_argminmax_launch_wrapper(
      last_max,
      input.begin(),
      min_out.begin(),
      min_index.begin(),
      max_out.begin(),
      max_index.begin(),
      n,
      compare_op,
      stdexec::env<>{});
    const unsigned int default_block_size = c2h::read_single(stream, d_block_size);
    REQUIRE(default_block_size != target_block_size);
    cuda::fill_bytes(stream, d_block_size, 0);
  }

  call_argminmax_launch_wrapper(
    last_max, input.begin(), min_out.begin(), min_index.begin(), max_out.begin(), max_index.begin(), n, compare_op, env);
  REQUIRE(c2h::read_single(stream, max_out) == 4);
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}
#endif // TEST_LAUNCH != 1
