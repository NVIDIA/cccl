// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_load.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/detail/choose_offset.cuh>
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_reduce.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/dispatch_reduce.cuh>
#include <cub/device/dispatch/dispatch_reduce_deterministic.cuh>
#include <cub/device/dispatch/kernels/kernel_reduce.cuh>
#include <cub/device/dispatch/kernels/kernel_reduce_deterministic.cuh>
#include <cub/device/dispatch/tuning/tuning_reduce.cuh>
#include <cub/device/dispatch/tuning/tuning_reduce_by_key.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_device.cuh> // IWYU pragma: keep

#include <thrust/device_vector.h>
#include <thrust/functional.h> // IWYU pragma: keep
#include <thrust/memory.h>
#include <thrust/sequence.h> // IWYU pragma: keep
#include <thrust/tabulate.h> // IWYU pragma: keep

#include <cuda/__functional/call_or.h> // IWYU pragma: keep
#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/array>
#include <cuda/std/execution>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/stream> // IWYU pragma: keep

#include <cstddef>

#include "block_size_extracting_helpers.h"
#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "stream_registry_factory.h"
#include <c2h/catch2_test_helper.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceReduce::Reduce, device_reduce);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceReduce::Sum, device_reduce_sum);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceReduce::Min, device_reduce_min);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceReduce::Max, device_reduce_max);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceReduce::TransformReduce, device_transform_reduce);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceReduce::ReduceByKey, device_reduce_by_key);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceReduce::ArgMin, device_arg_min);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceReduce::ArgMax, device_arg_max);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceReduce::ArgMinMax, device_arg_minmax);

DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::Reduce, device_reduce_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::Sum, device_reduce_sum_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::Min, device_reduce_min_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::Max, device_reduce_max_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::TransformReduce, device_transform_reduce_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::ReduceByKey, device_reduce_by_key_two_phase);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include <cuda/execution.determinism.h>
#include <cuda/execution.require.h>
#include <cuda/std/cstdint>

#include <sstream> // IWYU pragma: keep

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;
using cuda::execution::determinism::__determinism_t;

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

// Selects a non-deterministic block reduce. This is only valid if the reduction is not required to be run-to-run
// deterministic, which includes a determinism::not_guaranteed request that falls back to a run-to-run deterministic
// dispatch (e.g., for min/max or arg-min/arg-max).
struct nondeterministic_reduce_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::ReducePolicy
  {
    const auto policy =
      cub::ReducePassPolicy{128, 4, 1, cub::BLOCK_REDUCE_WARP_REDUCTIONS_NONDETERMINISTIC, cub::LOAD_DEFAULT};
    return {policy, policy};
  }
};

// not a known operator, so the reduction is not considered stable
struct custom_max_op
{
  __host__ __device__ int operator()(int a, int b) const
  {
    return a < b ? b : a;
  }
};

struct unrelated_policy
{};

struct unrelated_tuning
{
  // should never be called
  auto operator()(cuda::compute_capability) const -> unrelated_policy
  {
    throw 1337;
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 32>, cuda::std::integral_constant<unsigned int, 64>>;

using block_size_check_plus_t = block_size_extracting_op<cuda::std::plus<>>;

// Launcher helper always passes an environment.
// We need a test of simple use to check if default environment works.
// ifdef it out not to spend time compiling and running it twice.
#if TEST_LAUNCH == 0
CUB_TEST_CASE("Device reduce works with default environment", "[reduce][device]", CUB_SMALL)
{
  using num_items_t = int;
  using value_t     = int;
  using offset_t    = cub::detail::choose_offset_t<num_items_t>;

  cuda::compute_capability cc{};
  REQUIRE(cudaSuccess == cub::detail::ptx_compute_cap(cc));

  const unsigned int target_block_size =
    cub::detail::reduce::policy_selector_from_types<value_t, offset_t, block_size_check_plus_t>{}(cc)
      .single_tile.threads_per_block;

  const num_items_t num_items = 1;
  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_check_plus_t block_size_check{thrust::raw_pointer_cast(d_block_size.data())};
  auto d_in  = cuda::constant_iterator(value_t{1});
  auto d_out = thrust::device_vector<value_t>(1);

  REQUIRE(cudaSuccess == cub::DeviceReduce::Reduce(d_in, d_out.begin(), num_items, block_size_check, value_t{0}));
  REQUIRE(d_out[0] == num_items);

  // Make sure we use default tuning
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST_CASE("Device Sum works with default environment", "[reduce][device]", CUB_SMALL)
{
  using num_items_t           = int;
  using value_t               = int;
  const num_items_t num_items = 1;

  auto d_in  = cuda::constant_iterator(value_t{1});
  auto d_out = thrust::device_vector<value_t>(1);

  REQUIRE(cudaSuccess == cub::DeviceReduce::Sum(d_in, d_out.begin(), num_items));
  REQUIRE(d_out[0] == num_items);
}
#endif

#if TEST_LAUNCH != 1
CUB_TEST("Device reduce can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);

  auto d_in  = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  auto d_out = thrust::device_vector<int>(1);

  auto env = cuda::execution::tune(reduce_tuning<target_block_size>{}, unrelated_tuning{});

  device_reduce(d_in, d_out.begin(), 1, cuda::std::plus<>{}, 0, env);
  REQUIRE(d_out[0] == 1);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST_CASE("Device reduce tuning can be modified", "[reduce][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  c2h::device_vector<unsigned int> d_block_size(1);

  auto d_in  = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  auto d_out = thrust::device_vector<int>(1, thrust::no_init);

  auto env = cuda::execution::tune(reduce_tuning_transform<target_block_size>{});

  {
    device_reduce(d_in, d_out.begin(), 1, cuda::std::plus<>{}, 0, stdexec::env<>{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  device_reduce(d_in, d_out.begin(), 1, cuda::std::plus<>{}, 0, env);
  REQUIRE(d_out[0] == 1);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device reduce not_guaranteed can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);

  auto d_in  = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  auto d_out = thrust::device_vector<int>(1);

  auto env = cuda::std::execution::env{cuda::execution::require(cuda::execution::determinism::not_guaranteed),
                                       cuda::execution::tune(reduce_tuning<target_block_size>{}, unrelated_tuning{})};

  device_reduce(d_in, d_out.begin(), 1, cuda::std::plus<>{}, 0, env);
  REQUIRE(d_out[0] == 1);
  REQUIRE(d_block_size[0] == target_block_size);
}
CUB_TEST("Device reduce run_to_run can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);

  auto d_in  = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  auto d_out = thrust::device_vector<int>(1);

  auto env = cuda::std::execution::env{cuda::execution::require(cuda::execution::determinism::run_to_run),
                                       cuda::execution::tune(reduce_tuning<target_block_size>{}, unrelated_tuning{})};

  device_reduce(d_in, d_out.begin(), 1, cuda::std::plus<>{}, 0, env);
  REQUIRE(d_out[0] == 1);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device reduce gpu_to_gpu can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);

  auto d_in  = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  auto d_out = thrust::device_vector<int>(1);

  auto env = cuda::std::execution::env{cuda::execution::require(cuda::execution::determinism::gpu_to_gpu),
                                       cuda::execution::tune(unrelated_tuning{}, reduce_tuning<target_block_size>{})};

  device_reduce(d_in, d_out.begin(), 1, cuda::std::plus<float>{}, 0, env); // make accum_t float to select RFA
  REQUIRE(d_out[0] == 1);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device Sum can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);

  auto d_in  = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  auto d_out = c2h::device_vector<int>(1);

  auto env = cuda::execution::tune(reduce_tuning<target_block_size>{});

  device_reduce_sum(d_in, d_out.begin(), 1, env);
  REQUIRE(d_out[0] == 1);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device Min can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);

  auto d_in  = block_size_extracting_constant_iterator(42, thrust::raw_pointer_cast(d_block_size.data()));
  auto d_out = c2h::device_vector<int>(1);

  auto env = cuda::execution::tune(reduce_tuning<target_block_size>{});

  device_reduce_min(d_in, d_out.begin(), 1, env);
  REQUIRE(d_out[0] == 42);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device Max can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);

  auto d_in  = block_size_extracting_constant_iterator(42, thrust::raw_pointer_cast(d_block_size.data()));
  auto d_out = c2h::device_vector<int>(1);

  auto env = cuda::execution::tune(reduce_tuning<target_block_size>{});

  device_reduce_max(d_in, d_out.begin(), 1, env);
  REQUIRE(d_out[0] == 42);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device TransformReduce can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);

  auto d_in  = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  auto d_out = c2h::device_vector<int>(1);

  auto env = cuda::execution::tune(reduce_tuning<target_block_size>{}, unrelated_tuning{});

  device_transform_reduce(d_in, d_out.begin(), 1, cuda::std::plus<>{}, cuda::std::negate<int>{}, 0, env);
  REQUIRE(d_out[0] == -1);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device ArgMin can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);
  using compare_t = block_size_extracting_op<cuda::std::less<>>;
  const compare_t compare_op{thrust::raw_pointer_cast(d_block_size.data())};

  auto input        = c2h::device_vector<int>{3, 1, 4, 0, 2};
  auto min_output   = c2h::device_vector<int>(1);
  auto index_output = c2h::device_vector<cuda::std::int64_t>(1);

  auto env = cuda::execution::tune(reduce_tuning<target_block_size>{});

  device_arg_min(
    input.begin(), min_output.begin(), index_output.begin(), static_cast<int>(input.size()), compare_op, env);
  REQUIRE(min_output[0] == 0);
  REQUIRE(index_output[0] == 3);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device ArgMax can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);
  using compare_t = block_size_extracting_op<cuda::std::less<>>;
  const compare_t compare_op{thrust::raw_pointer_cast(d_block_size.data())};

  auto input        = c2h::device_vector<int>{3, 1, 4, 0, 2};
  auto max_output   = c2h::device_vector<int>(1);
  auto index_output = c2h::device_vector<cuda::std::int64_t>(1);

  auto env = cuda::execution::tune(reduce_tuning<target_block_size>{});

  device_arg_max(
    input.begin(), max_output.begin(), index_output.begin(), static_cast<int>(input.size()), compare_op, env);
  REQUIRE(max_output[0] == 4);
  REQUIRE(index_output[0] == 2);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST_CASE("Device reduce not_guaranteed accepts a nondeterministic tuning when falling back to run_to_run",
              "[reduce][device]",
              CUB_SMALL)
{
  auto env = stdexec::env{cuda::execution::require(cuda::execution::determinism::not_guaranteed),
                          cuda::execution::tune(nondeterministic_reduce_tuning{})};

  SECTION("non-plus operator on floats")
  {
    auto input  = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
    auto output = c2h::device_vector<float>(1);
    device_reduce(
      input.begin(),
      output.begin(),
      static_cast<int>(input.size()),
      cuda::maximum<>{},
      cuda::std::numeric_limits<float>::lowest(),
      env);
    REQUIRE(output[0] == 4.0f);
  }
  SECTION("custom operator on ints")
  {
    auto input  = c2h::device_vector<int>{3, 1, 4, 0, 2};
    auto output = c2h::device_vector<int>(1);
    device_reduce(input.begin(), output.begin(), static_cast<int>(input.size()), custom_max_op{}, 0, env);
    REQUIRE(output[0] == 4);
  }
  SECTION("output type differs from the accumulator type")
  {
    auto input  = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
    auto output = c2h::device_vector<double>(1);
    device_reduce(input.begin(), output.begin(), static_cast<int>(input.size()), cuda::std::plus<>{}, 0.0f, env);
    REQUIRE(output[0] == 10.0);
  }
}

CUB_TEST_CASE("Device Min and Max not_guaranteed accept a nondeterministic tuning", "[reduce][device]", CUB_SMALL)
{
  auto env = stdexec::env{cuda::execution::require(cuda::execution::determinism::not_guaranteed),
                          cuda::execution::tune(nondeterministic_reduce_tuning{})};

  auto input  = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto output = c2h::device_vector<float>(1);

  SECTION("Min")
  {
    device_reduce_min(input.begin(), output.begin(), static_cast<int>(input.size()), env);
    REQUIRE(output[0] == 0.0f);
  }
  SECTION("Max")
  {
    device_reduce_max(input.begin(), output.begin(), static_cast<int>(input.size()), env);
    REQUIRE(output[0] == 4.0f);
  }
}

CUB_TEST_CASE("Device ArgMin, ArgMax and ArgMinMax not_guaranteed accept a nondeterministic tuning",
              "[reduce][device]",
              CUB_SMALL)
{
  auto env = stdexec::env{cuda::execution::require(cuda::execution::determinism::not_guaranteed),
                          cuda::execution::tune(nondeterministic_reduce_tuning{})};

  auto input        = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  const auto n      = static_cast<int>(input.size());
  auto extremum_out = c2h::device_vector<float>(1);
  auto index_out    = c2h::device_vector<cuda::std::int64_t>(1);

  SECTION("ArgMin")
  {
    device_arg_min(input.begin(), extremum_out.begin(), index_out.begin(), n, env);
    REQUIRE(extremum_out[0] == 0.0f);
    REQUIRE(index_out[0] == 3);
  }
  SECTION("ArgMax")
  {
    device_arg_max(input.begin(), extremum_out.begin(), index_out.begin(), n, env);
    REQUIRE(extremum_out[0] == 4.0f);
    REQUIRE(index_out[0] == 2);
  }
  SECTION("ArgMinMax")
  {
    auto max_extremum_out = c2h::device_vector<float>(1);
    auto max_index_out    = c2h::device_vector<cuda::std::int64_t>(1);
    device_arg_minmax(
      input.begin(), extremum_out.begin(), index_out.begin(), max_extremum_out.begin(), max_index_out.begin(), n, env);
    REQUIRE(extremum_out[0] == 0.0f);
    REQUIRE(index_out[0] == 3);
    REQUIRE(max_extremum_out[0] == 4.0f);
    REQUIRE(max_index_out[0] == 2);
  }
}

#endif // TEST_LAUNCH != 1

template <int BlockThreads, int ItemsPerThread = 1>
struct reduce_by_key_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::ReduceByKeyPolicy
  {
    return {cub::ReduceByKeyAlgorithm::lookback,
            {BlockThreads, ItemsPerThread, cub::BLOCK_LOAD_DIRECT, cub::LOAD_DEFAULT, cub::BLOCK_SCAN_WARP_SCANS, {}}};
  }
};

template <int BlockThreads>
struct reduce_by_key_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::ReduceByKeyPolicy policy) const
    -> cub::ReduceByKeyPolicy
  {
    policy.lookback.threads_per_block = BlockThreads;
    return policy;
  }
};

using reduce_by_key_block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

#if TEST_LAUNCH != 1

using block_size_extracting_minimum_t = block_size_extracting_op<cuda::minimum<int>>;

CUB_TEST("Device ReduceByKey can be tuned", "[reduce][device]", CUB_SMALL, reduce_by_key_block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_keys_in                           = c2h::device_vector<int>{0, 2, 2, 9, 5, 5, 5, 8};
  auto d_values_in                         = c2h::device_vector<int>{0, 7, 1, 6, 2, 5, 3, 4};
  auto d_unique_out                        = c2h::device_vector<int>(8);
  auto d_aggregates_out                    = c2h::device_vector<int>(8);
  auto d_num_runs_out                      = c2h::device_vector<int>(1);
  auto d_block_size                        = c2h::device_vector<unsigned int>(1);

  const block_size_extracting_minimum_t reduction_op{thrust::raw_pointer_cast(d_block_size.data())};
  auto env = cuda::execution::tune(reduce_by_key_tuning<target_block_size>{});

  device_reduce_by_key(
    d_keys_in.begin(),
    d_unique_out.begin(),
    d_values_in.begin(),
    d_aggregates_out.begin(),
    d_num_runs_out.begin(),
    reduction_op,
    static_cast<int>(d_keys_in.size()),
    env);

  REQUIRE(d_num_runs_out[0] == 5);
  const c2h::device_vector<int> expected_keys{0, 2, 9, 5, 8};
  const c2h::device_vector<int> expected_aggregates{0, 1, 6, 2, 4};
  d_unique_out.resize(5);
  d_aggregates_out.resize(5);
  REQUIRE(d_unique_out == expected_keys);
  REQUIRE(d_aggregates_out == expected_aggregates);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST_CASE("Device ReduceByKey tuning can be modified", "[reduce][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  auto d_keys_in                           = c2h::device_vector<int>{0, 2, 2, 9, 5, 5, 5, 8};
  auto d_values_in                         = c2h::device_vector<int>{0, 7, 1, 6, 2, 5, 3, 4};
  auto d_unique_out                        = c2h::device_vector<int>(8);
  auto d_aggregates_out                    = c2h::device_vector<int>(8);
  auto d_num_runs_out                      = c2h::device_vector<int>(1, thrust::no_init);
  auto d_block_size                        = c2h::device_vector<unsigned int>(1);

  const block_size_extracting_minimum_t reduction_op{thrust::raw_pointer_cast(d_block_size.data())};
  auto env = cuda::execution::tune(reduce_by_key_tuning_transform<target_block_size>{});

  {
    device_reduce_by_key(
      d_keys_in.begin(),
      d_unique_out.begin(),
      d_values_in.begin(),
      d_aggregates_out.begin(),
      d_num_runs_out.begin(),
      reduction_op,
      static_cast<int>(d_keys_in.size()),
      stdexec::env<>{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  device_reduce_by_key(
    d_keys_in.begin(),
    d_unique_out.begin(),
    d_values_in.begin(),
    d_aggregates_out.begin(),
    d_num_runs_out.begin(),
    reduction_op,
    static_cast<int>(d_keys_in.size()),
    env);
  REQUIRE(d_num_runs_out[0] == 5);
  REQUIRE(d_block_size[0] == target_block_size);
}

// The agent's temporary storage for 32 threads x 100 items exceeds the static shared memory limit, so the kernel falls
// back to a larger block of 64 threads, which its launch bounds must allow
CUB_TEST_CASE("Device ReduceByKey can be tuned with a small block size that needs the fallback policy",
              "[reduce][device]",
              CUB_SMALL)
{
  constexpr int num_items = 10000;
  constexpr int run_size  = 7;
  constexpr int num_runs  = cuda::ceil_div(num_items, run_size);

  // runs of run_size equal keys 0, 0, ..., 1, 1, ..., 2, ...; all values are 1
  auto d_keys_in = c2h::device_vector<long long>(num_items, thrust::no_init);
  thrust::tabulate(d_keys_in.begin(), d_keys_in.end(), thrust::placeholders::_1 / run_size);
  auto d_values_in      = c2h::device_vector<double>(num_items, 1.0);
  auto d_unique_out     = c2h::device_vector<long long>(num_runs, thrust::no_init);
  auto d_aggregates_out = c2h::device_vector<double>(num_runs, thrust::no_init);
  auto d_num_runs_out   = c2h::device_vector<int>(1, thrust::no_init);

  auto env = cuda::execution::tune(reduce_by_key_tuning<32, 100>{});

  device_reduce_by_key(
    d_keys_in.begin(),
    d_unique_out.begin(),
    d_values_in.begin(),
    d_aggregates_out.begin(),
    d_num_runs_out.begin(),
    cuda::std::plus<>{},
    num_items,
    env);

  REQUIRE(d_num_runs_out[0] == num_runs);
  auto expected_keys = c2h::device_vector<long long>(num_runs, thrust::no_init);
  thrust::sequence(expected_keys.begin(), expected_keys.end());
  auto expected_aggregates   = c2h::device_vector<double>(num_runs, run_size);
  expected_aggregates.back() = num_items - ((num_runs - 1) * run_size); // the last run is shorter
  REQUIRE(d_unique_out == expected_keys);
  REQUIRE(d_aggregates_out == expected_aggregates);
}

#endif // TEST_LAUNCH != 1

using requirements =
  c2h::type_list<cuda::execution::determinism::gpu_to_gpu_t,
                 cuda::execution::determinism::run_to_run_t,
                 cuda::execution::determinism::not_guaranteed_t>;

CUB_TEST("Device reduce uses environment", "[reduce][device]", CUB_SMALL, requirements)
{
  using determinism_t = c2h::get<0, TestType>;
  using accumulator_t = float;
  using op_t          = cuda::std::plus<>;
  using num_items_t   = int;
  using offset_t      = cub::detail::choose_offset_t<num_items_t>;
  using transform_t   = cuda::std::identity;
  using init_value_t  = accumulator_t;

  num_items_t num_items = GENERATE(1 << 4, 1 << 24);
  auto d_in             = cuda::constant_iterator(1.0f);
  auto d_out            = thrust::device_vector<accumulator_t>(1);

  init_value_t init = 0;
  size_t expected_bytes_allocated{};

  // MSVC yields a reference type for `decltype(d_in)`/`decltype(d_out.begin())` when `d_in`/`d_out` are ODR-used inside
  // the by-reference-capturing lambda, which would select different kernel instantiations than the ones dispatched
  // below. Hoisting the decltypes and decay-ing them to make the aliases position independent.
  using input_it_t  = ::cuda::std::decay_t<decltype(d_in)>;
  using output_it_t = ::cuda::std::decay_t<decltype(d_out.begin())>;

  // To check if a given algorithm implementation is used, we check if associated kernels are invoked.
  auto kernels = [&]() {
    if constexpr (std::is_same_v<determinism_t, cuda::execution::determinism::run_to_run_t>)
    {
      REQUIRE(
        cudaSuccess
        == cub::DeviceReduce::Reduce(nullptr, expected_bytes_allocated, d_in, d_out.begin(), num_items, op_t{}, init));

      using policy_t = cub::detail::reduce::policy_selector_from_types<accumulator_t, offset_t, op_t>;
      return cuda::std::array<void*, 3>{
        reinterpret_cast<void*>(
          cub::detail::reduce::DeviceReduceSingleTileKernel<
            policy_t,
            input_it_t,
            output_it_t,
            offset_t,
            op_t,
            init_value_t,
            accumulator_t,
            transform_t>),
        reinterpret_cast<void*>(
          cub::detail::reduce::DeviceReduceKernel<
            policy_t,
            /* StableReductionOrder */ true,
            input_it_t,
            accumulator_t*,
            offset_t,
            offset_t,
            op_t,
            accumulator_t,
            init_value_t,
            transform_t>),
        reinterpret_cast<void*>(
          cub::detail::reduce::DeviceReduceSingleTileKernel<
            policy_t,
            accumulator_t*,
            output_it_t,
            int, // always used with int offset
            op_t,
            init_value_t,
            accumulator_t>)};
    }
    else if constexpr (cub::detail::is_non_deterministic_v<determinism_t>)
    {
      using policy_t =
        cub::detail::reduce::policy_selector_from_types<accumulator_t, offset_t, op_t, __determinism_t::__not_guaranteed>;
      auto* raw_ptr = thrust::raw_pointer_cast(d_out.data());

      REQUIRE(
        cudaSuccess
        == cub::detail::reduce::dispatch<cub::detail::use_default, /* StableReductionOrder */ false>(
          nullptr,
          expected_bytes_allocated,
          d_in,
          raw_ptr,
          num_items,
          op_t{},
          init,
          /* stream */ nullptr,
          transform_t{}));

      // DeviceReduceInitKernel is only launched when PDL is available, otherwise a memset is used
      return cuda::std::array<void*, 2>{
        reinterpret_cast<void*>(cub::detail::reduce::DeviceReduceInitKernel<accumulator_t>),
        reinterpret_cast<void*>(
          cub::detail::reduce::DeviceReduceKernel<
            policy_t,
            /* StableReductionOrder */ false,
            input_it_t,
            decltype(raw_ptr),
            offset_t,
            offset_t,
            op_t,
            accumulator_t,
            init_value_t,
            transform_t>)};
    }
    else
    {
      using deterministic_add_t = cub::detail::rfa::deterministic_sum_t<accumulator_t>;
      using reduction_op_t      = deterministic_add_t;
      using policy_t            = cub::detail::reduce::
        policy_selector_from_types<accumulator_t, offset_t, reduction_op_t, __determinism_t::__gpu_to_gpu>;
      using deterministic_accum_t = deterministic_add_t::DeterministicAcc;

      REQUIRE(
        cudaSuccess
        == cub::detail::rfa::dispatch<input_it_t, output_it_t, offset_t, init_value_t, transform_t, accumulator_t>(
          nullptr, expected_bytes_allocated, d_in, d_out.begin(), num_items, init));

      auto k1 = cub::detail::reduce::DeterministicDeviceReduceSingleTileKernel<
        policy_t,
        input_it_t,
        output_it_t,
        reduction_op_t,
        init_value_t,
        deterministic_accum_t,
        transform_t>;
      auto k2 = cub::detail::reduce::
        DeterministicDeviceReduceKernel<policy_t, input_it_t, int, reduction_op_t, deterministic_accum_t, transform_t>;
      auto k3 = cub::detail::reduce::DeterministicDeviceReduceSingleTileKernel<
        policy_t,
        deterministic_accum_t*,
        output_it_t,
        reduction_op_t,
        init_value_t,
        deterministic_accum_t,
        transform_t>;
      // TODO(bgruber): enable this when we have Catch2 3.13+
      // UNSCOPED_CAPTURE(c2h::type_name<decltype(k1)>(), c2h::type_name<decltype(k2)>(),
      // c2h::type_name<decltype(k3)>());
      return cuda::std::array<void*, 3>{
        reinterpret_cast<void*>(k1), reinterpret_cast<void*>(k2), reinterpret_cast<void*>(k3)};
    }
  }();

  // Equivalent to `cuexec::require(cuexec::determinism::run_to_run)` and
  //               `cuexec::require(cuexec::determinism::not_guaranteed)`
  auto env = stdexec::env{cuda::execution::require(determinism_t{}), // determinism
                          allowed_kernels(kernels), // allowed kernels for the given determinism
                          expected_allocation_size(expected_bytes_allocated)}; // temp storage size

  device_reduce(d_in, d_out.begin(), num_items, op_t{}, init, env);

  REQUIRE(d_out[0] == num_items);

#if TEST_LAUNCH == 0
  // The two-phase overload uses the same kernels for the requested determinism
  const kernel_scope two_phase_kernels{kernels};
  const auto requirements   = cuda::execution::require(determinism_t{});
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceReduce::Reduce(
            nullptr, temp_storage_bytes, d_in, d_out.begin(), num_items, op_t{}, init, requirements));
  c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::Reduce(
      thrust::raw_pointer_cast(temp_storage.data()),
      temp_storage_bytes,
      d_in,
      d_out.begin(),
      num_items,
      op_t{},
      init,
      requirements));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(d_out[0] == num_items);
#endif // TEST_LAUNCH == 0
}

CUB_TEST("Device sum uses environment", "[reduce][device]", CUB_SMALL, requirements)
{
  using determinism_t = c2h::get<0, TestType>;
  using accumulator_t = float;
  using op_t          = cuda::std::plus<>;
  using num_items_t   = int;
  using offset_t      = cub::detail::choose_offset_t<num_items_t>;
  using transform_t   = cuda::std::identity;
  using init_value_t  = accumulator_t;

  num_items_t num_items = GENERATE(1 << 4, 1 << 24);
  auto d_in             = cuda::constant_iterator(1.0f);
  auto d_out            = thrust::device_vector<accumulator_t>(1);

  // MSVC yields a reference type for `decltype(d_in)`/`decltype(d_out.begin())` when `d_in`/`d_out` are ODR-used inside
  // the by-reference-capturing lambda, which would select different kernel instantiations than the ones dispatched
  // below. Hoisting the decltypes and decay-ing them to make the aliases position independent.
  using input_it_t  = ::cuda::std::decay_t<decltype(d_in)>;
  using output_it_t = ::cuda::std::decay_t<decltype(d_out.begin())>;

  [[maybe_unused]] const init_value_t init = 0;
  size_t expected_bytes_allocated{};

  // To check if a given algorithm implementation is used, we check if associated kernels are invoked.
  auto kernels = [&]() {
    if constexpr (std::is_same_v<determinism_t, cuda::execution::determinism::run_to_run_t>)
    {
      REQUIRE(cudaSuccess == cub::DeviceReduce::Sum(nullptr, expected_bytes_allocated, d_in, d_out.begin(), num_items));

      using policy_t = cub::detail::reduce::policy_selector_from_types<accumulator_t, offset_t, op_t>;
      return cuda::std::array<void*, 3>{
        reinterpret_cast<void*>(
          cub::detail::reduce::DeviceReduceSingleTileKernel<
            policy_t,
            input_it_t,
            output_it_t,
            offset_t,
            op_t,
            init_value_t,
            accumulator_t,
            transform_t>),
        reinterpret_cast<void*>(
          cub::detail::reduce::DeviceReduceKernel<
            policy_t,
            /* StableReductionOrder */ true,
            input_it_t,
            accumulator_t*,
            offset_t,
            offset_t,
            op_t,
            accumulator_t,
            init_value_t,
            transform_t>),
        reinterpret_cast<void*>(
          cub::detail::reduce::DeviceReduceSingleTileKernel<
            policy_t,
            accumulator_t*,
            output_it_t,
            int, // always used with int offset
            op_t,
            init_value_t,
            accumulator_t>)};
    }
    else if constexpr (cub::detail::is_non_deterministic_v<determinism_t>)
    {
      using policy_t =
        cub::detail::reduce::policy_selector_from_types<accumulator_t, offset_t, op_t, __determinism_t::__not_guaranteed>;
      auto* raw_ptr = thrust::raw_pointer_cast(d_out.data());

      REQUIRE(
        cudaSuccess
        == cub::detail::reduce::dispatch<cub::detail::use_default, /* StableReductionOrder */ false>(
          nullptr,
          expected_bytes_allocated,
          d_in,
          raw_ptr,
          num_items,
          op_t{},
          init,
          /* stream */ nullptr,
          transform_t{}));

      // DeviceReduceInitKernel is only launched when PDL is available, otherwise a memset is used
      return cuda::std::array<void*, 2>{
        reinterpret_cast<void*>(cub::detail::reduce::DeviceReduceInitKernel<accumulator_t>),
        reinterpret_cast<void*>(
          cub::detail::reduce::DeviceReduceKernel<
            policy_t,
            /* StableReductionOrder */ false,
            input_it_t,
            decltype(raw_ptr),
            offset_t,
            offset_t,
            op_t,
            accumulator_t,
            init_value_t,
            transform_t>)};
    }
    else
    {
      using deterministic_add_t = cub::detail::rfa::deterministic_sum_t<accumulator_t>;
      using reduction_op_t      = deterministic_add_t;
      using policy_t            = cub::detail::reduce::
        policy_selector_from_types<accumulator_t, offset_t, reduction_op_t, __determinism_t::__gpu_to_gpu>;
      using deterministic_accum_t = deterministic_add_t::DeterministicAcc;

      REQUIRE(
        cudaSuccess
        == cub::detail::rfa::dispatch<input_it_t, output_it_t, offset_t, init_value_t, transform_t, accumulator_t>(
          nullptr, expected_bytes_allocated, d_in, d_out.begin(), num_items, init));

      auto k1 = cub::detail::reduce::DeterministicDeviceReduceSingleTileKernel<
        policy_t,
        input_it_t,
        output_it_t,
        reduction_op_t,
        init_value_t,
        deterministic_accum_t,
        transform_t>;
      auto k2 = cub::detail::reduce::
        DeterministicDeviceReduceKernel<policy_t, input_it_t, int, reduction_op_t, deterministic_accum_t, transform_t>;
      auto k3 = cub::detail::reduce::DeterministicDeviceReduceSingleTileKernel<
        policy_t,
        deterministic_accum_t*,
        output_it_t,
        reduction_op_t,
        init_value_t,
        deterministic_accum_t,
        transform_t>;
      // TODO(bgruber): enable this when we have Catch2 3.13+
      // UNSCOPED_CAPTURE(c2h::type_name<decltype(k1)>(), c2h::type_name<decltype(k2)>(),
      // c2h::type_name<decltype(k3)>());
      return cuda::std::array<void*, 3>{
        reinterpret_cast<void*>(k1), reinterpret_cast<void*>(k2), reinterpret_cast<void*>(k3)};
    }
  }();

  // Equivalent to `cuexec::require(cuexec::determinism::run_to_run)` and
  //               `cuexec::require(cuexec::determinism::not_guaranteed)`
  auto env = stdexec::env{cuda::execution::require(determinism_t{}), // determinism
                          allowed_kernels(kernels), // allowed kernels for the given determinism
                          expected_allocation_size(expected_bytes_allocated)}; // temp storage size

  device_reduce_sum(d_in, d_out.begin(), num_items, env);

  REQUIRE(d_out[0] == num_items);

#if TEST_LAUNCH == 0
  // The two-phase overload uses the same kernels for the requested determinism
  const kernel_scope two_phase_kernels{kernels};
  const auto requirements   = cuda::execution::require(determinism_t{});
  size_t temp_storage_bytes = 0;
  REQUIRE(
    cudaSuccess == cub::DeviceReduce::Sum(nullptr, temp_storage_bytes, d_in, d_out.begin(), num_items, requirements));
  c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::Sum(
      thrust::raw_pointer_cast(temp_storage.data()), temp_storage_bytes, d_in, d_out.begin(), num_items, requirements));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(d_out[0] == num_items);
#endif // TEST_LAUNCH == 0
}

CUB_TEST("Device reduce not_guaranteed falls back when output type differs from accumulator",
         "[reduce][device]",
         CUB_SMALL)
{
  using input_t       = cuda::std::uint8_t;
  using output_t      = cuda::std::uint8_t;
  using accumulator_t = int;
  using op_t          = cuda::std::plus<>;
  using init_value_t  = input_t;
  using num_items_t   = int;
  using offset_t      = cub::detail::choose_offset_t<num_items_t>;
  using transform_t   = cuda::std::identity;

  const auto d_in             = thrust::device_vector<input_t>{0, 1, 2, 3};
  auto d_out                  = thrust::device_vector<output_t>(1);
  const num_items_t num_items = static_cast<num_items_t>(d_in.size());
  const init_value_t init{};
  size_t expected_bytes_allocated{};

  REQUIRE(cudaSuccess
          == cub::DeviceReduce::Reduce(
            nullptr, expected_bytes_allocated, d_in.begin(), d_out.begin(), num_items, op_t{}, init));

  using policy_t = cub::detail::reduce::policy_selector_from_types<accumulator_t, offset_t, op_t>;
  auto kernels   = cuda::std::array<void*, 3>{
    reinterpret_cast<void*>(
      cub::detail::reduce::DeviceReduceSingleTileKernel<
        policy_t,
        decltype(d_in.begin()),
        decltype(d_out.begin()),
        offset_t,
        op_t,
        init_value_t,
        accumulator_t,
        transform_t>),
    reinterpret_cast<void*>(
      cub::detail::reduce::DeviceReduceKernel<
        policy_t,
        /* StableReductionOrder */ true,
        decltype(d_in.begin()),
        accumulator_t*,
        offset_t,
        offset_t,
        op_t,
        accumulator_t,
        init_value_t,
        transform_t>),
    reinterpret_cast<void*>(
      cub::detail::reduce::DeviceReduceSingleTileKernel<
        policy_t,
        accumulator_t*,
        decltype(d_out.begin()),
        int, // always used with int offset
        op_t,
        init_value_t,
        accumulator_t>)};

  auto env = stdexec::env{cuda::execution::require(cuda::execution::determinism::not_guaranteed),
                          allowed_kernels(kernels),
                          expected_allocation_size(expected_bytes_allocated)};

  device_reduce(d_in.begin(), d_out.begin(), num_items, op_t{}, init, env);

  REQUIRE(d_out[0] == output_t{6});
}

CUB_TEST("Device sum not_guaranteed falls back when output type differs from accumulator", "[reduce][device]", CUB_SMALL)
{
  using input_t       = cuda::std::uint8_t;
  using output_t      = cuda::std::uint8_t;
  using accumulator_t = int;
  using op_t          = cuda::std::plus<>;
  using init_value_t  = output_t;
  using num_items_t   = int;
  using offset_t      = cub::detail::choose_offset_t<num_items_t>;
  using transform_t   = cuda::std::identity;

  auto d_in                   = thrust::device_vector<input_t>{0, 1, 2, 3};
  auto d_out                  = thrust::device_vector<output_t>(1);
  const num_items_t num_items = static_cast<num_items_t>(d_in.size());
  size_t expected_bytes_allocated{};

  REQUIRE(
    cudaSuccess == cub::DeviceReduce::Sum(nullptr, expected_bytes_allocated, d_in.begin(), d_out.begin(), num_items));

  using policy_t = cub::detail::reduce::policy_selector_from_types<accumulator_t, offset_t, op_t>;
  auto kernels   = cuda::std::array<void*, 3>{
    reinterpret_cast<void*>(
      cub::detail::reduce::DeviceReduceSingleTileKernel<
        policy_t,
        decltype(d_in.begin()),
        decltype(d_out.begin()),
        offset_t,
        op_t,
        init_value_t,
        accumulator_t,
        transform_t>),
    reinterpret_cast<void*>(
      cub::detail::reduce::DeviceReduceKernel<
        policy_t,
        /* StableReductionOrder */ true,
        decltype(d_in.begin()),
        accumulator_t*,
        offset_t,
        offset_t,
        op_t,
        accumulator_t,
        init_value_t,
        transform_t>),
    reinterpret_cast<void*>(
      cub::detail::reduce::DeviceReduceSingleTileKernel<
        policy_t,
        accumulator_t*,
        decltype(d_out.begin()),
        int, // always used with int offset
        op_t,
        init_value_t,
        accumulator_t>)};

  auto env = stdexec::env{cuda::execution::require(cuda::execution::determinism::not_guaranteed),
                          allowed_kernels(kernels),
                          expected_allocation_size(expected_bytes_allocated)};

  device_reduce_sum(d_in.begin(), d_out.begin(), num_items, env);

  REQUIRE(d_out[0] == output_t{6});
}

#if TEST_LAUNCH == 0

CUB_TEST_CASE("Device Min works with default environment", "[reduce][device]", CUB_SMALL)
{
  auto input  = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto output = c2h::device_vector<float>(1);

  auto error = cub::DeviceReduce::Min(input.begin(), output.begin(), static_cast<int>(input.size()));
  REQUIRE(error == cudaSuccess);
  REQUIRE(output[0] == 0.0f);
}

CUB_TEST_CASE("Device Max works with default environment", "[reduce][device]", CUB_SMALL)
{
  auto input  = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto output = c2h::device_vector<float>(1);

  auto error = cub::DeviceReduce::Max(input.begin(), output.begin(), static_cast<int>(input.size()));
  REQUIRE(error == cudaSuccess);
  REQUIRE(output[0] == 4.0f);
}

CUB_TEST_CASE("Device TransformReduce works with default environment", "[reduce][device]", CUB_SMALL)
{
  auto d_in  = c2h::device_vector<int>{1, 2, 3, 4};
  auto d_out = thrust::device_vector<int>(1);

  auto negate = cuda::std::negate<int>{};

  REQUIRE(cudaSuccess
          == cub::DeviceReduce::TransformReduce(
            d_in.begin(), d_out.begin(), static_cast<int>(d_in.size()), cuda::std::plus<int>{}, negate, 0));

  REQUIRE(d_out[0] == -10);
}

CUB_TEST_CASE("Device ReduceByKey works with default environment", "[reduce][device]", CUB_SMALL)
{
  auto d_keys_in        = c2h::device_vector<int>{0, 2, 2, 9, 5, 5, 5, 8};
  auto d_values_in      = c2h::device_vector<int>{0, 7, 1, 6, 2, 5, 3, 4};
  auto d_unique_out     = c2h::device_vector<int>(8);
  auto d_aggregates_out = c2h::device_vector<int>(8);
  auto d_num_runs_out   = c2h::device_vector<int>(1);

  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::ReduceByKey(
      d_keys_in.begin(),
      d_unique_out.begin(),
      d_values_in.begin(),
      d_aggregates_out.begin(),
      d_num_runs_out.begin(),
      cuda::minimum<int>{},
      static_cast<int>(d_keys_in.size())));

  REQUIRE(d_num_runs_out[0] == 5);
  const c2h::device_vector<int> expected_keys{0, 2, 9, 5, 8};
  const c2h::device_vector<int> expected_aggregates{0, 1, 6, 2, 4};
  d_unique_out.resize(5);
  d_aggregates_out.resize(5);
  REQUIRE(d_unique_out == expected_keys);
  REQUIRE(d_aggregates_out == expected_aggregates);
}

CUB_TEST_CASE("Device ArgMin works with default environment", "[reduce][device]", CUB_SMALL)
{
  auto input        = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto min_output   = c2h::device_vector<float>(1);
  auto index_output = c2h::device_vector<cuda::std::int64_t>(1);

  auto error =
    cub::DeviceReduce::ArgMin(input.begin(), min_output.begin(), index_output.begin(), static_cast<int>(input.size()));
  REQUIRE(error == cudaSuccess);
  REQUIRE(min_output[0] == 0.0f);
  REQUIRE(index_output[0] == 3);
}

CUB_TEST_CASE("Device ArgMax works with default environment", "[reduce][device]", CUB_SMALL)
{
  auto input        = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto max_output   = c2h::device_vector<float>(1);
  auto index_output = c2h::device_vector<cuda::std::int64_t>(1);

  auto error =
    cub::DeviceReduce::ArgMax(input.begin(), max_output.begin(), index_output.begin(), static_cast<int>(input.size()));
  REQUIRE(error == cudaSuccess);
  REQUIRE(max_output[0] == 4.0f);
  REQUIRE(index_output[0] == 2);
}

CUB_TEST_CASE("Device ArgMin with compare_op works with default environment", "[reduce][device]", CUB_SMALL)
{
  auto input        = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto min_output   = c2h::device_vector<float>(1);
  auto index_output = c2h::device_vector<cuda::std::int64_t>(1);

  auto error = cub::DeviceReduce::ArgMin(
    input.begin(), min_output.begin(), index_output.begin(), static_cast<int>(input.size()), cuda::std::less{});
  REQUIRE(error == cudaSuccess);
  REQUIRE(min_output[0] == 0.0f);
  REQUIRE(index_output[0] == 3);
}

CUB_TEST_CASE("Device ArgMax with compare_op works with default environment", "[reduce][device]", CUB_SMALL)
{
  auto input        = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto max_output   = c2h::device_vector<float>(1);
  auto index_output = c2h::device_vector<cuda::std::int64_t>(1);

  auto error = cub::DeviceReduce::ArgMax(
    input.begin(), max_output.begin(), index_output.begin(), static_cast<int>(input.size()), cuda::std::less{});
  REQUIRE(error == cudaSuccess);
  REQUIRE(max_output[0] == 4.0f);
  REQUIRE(index_output[0] == 2);
}

#endif

CUB_TEST("Device TransformReduce uses environment", "[reduce][device]", CUB_SMALL)
{
  auto d_in  = c2h::device_vector<int>{1, 2, 3, 4};
  auto d_out = thrust::device_vector<int>(1);

  auto negate = cuda::std::negate<int>{};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::TransformReduce(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_out.begin(),
      static_cast<int>(d_in.size()),
      cuda::std::plus<int>{},
      negate,
      0));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_transform_reduce(
    d_in.begin(), d_out.begin(), static_cast<int>(d_in.size()), cuda::std::plus<int>{}, negate, 0, env);

  REQUIRE(d_out[0] == -10);
}

CUB_TEST("Device Min uses environment", "[reduce][device]", CUB_SMALL)
{
  auto input  = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto output = c2h::device_vector<float>(1);

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceReduce::Min(
            nullptr, expected_bytes_allocated, input.begin(), output.begin(), static_cast<int>(input.size())));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_reduce_min(input.begin(), output.begin(), static_cast<int>(input.size()), env);

  REQUIRE(output[0] == 0.0f);
}

CUB_TEST("Device Max uses environment", "[reduce][device]", CUB_SMALL)
{
  auto input  = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto output = c2h::device_vector<float>(1);

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceReduce::Max(
            nullptr, expected_bytes_allocated, input.begin(), output.begin(), static_cast<int>(input.size())));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_reduce_max(input.begin(), output.begin(), static_cast<int>(input.size()), env);

  REQUIRE(output[0] == 4.0f);
}

CUB_TEST("Device ReduceByKey uses environment", "[reduce][device]", CUB_SMALL)
{
  auto d_keys_in        = c2h::device_vector<int>{0, 2, 2, 9, 5, 5, 5, 8};
  auto d_values_in      = c2h::device_vector<int>{0, 7, 1, 6, 2, 5, 3, 4};
  auto d_unique_out     = c2h::device_vector<int>(8);
  auto d_aggregates_out = c2h::device_vector<int>(8);
  auto d_num_runs_out   = c2h::device_vector<int>(1);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::ReduceByKey(
      nullptr,
      expected_bytes_allocated,
      d_keys_in.begin(),
      d_unique_out.begin(),
      d_values_in.begin(),
      d_aggregates_out.begin(),
      d_num_runs_out.begin(),
      cuda::minimum<int>{},
      static_cast<int>(d_keys_in.size())));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_reduce_by_key(
    d_keys_in.begin(),
    d_unique_out.begin(),
    d_values_in.begin(),
    d_aggregates_out.begin(),
    d_num_runs_out.begin(),
    cuda::minimum<int>{},
    static_cast<int>(d_keys_in.size()),
    env);

  REQUIRE(d_num_runs_out[0] == 5);
  const c2h::device_vector<int> expected_keys{0, 2, 9, 5, 8};
  const c2h::device_vector<int> expected_aggregates{0, 1, 6, 2, 4};
  d_unique_out.resize(5);
  d_aggregates_out.resize(5);
  REQUIRE(d_unique_out == expected_keys);
  REQUIRE(d_aggregates_out == expected_aggregates);
}

CUB_TEST("Device ArgMin uses environment", "[reduce][device]", CUB_SMALL)
{
  auto input        = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto min_output   = c2h::device_vector<float>(1);
  auto index_output = c2h::device_vector<cuda::std::int64_t>(1);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::ArgMin(
      nullptr,
      expected_bytes_allocated,
      input.begin(),
      min_output.begin(),
      index_output.begin(),
      static_cast<int>(input.size())));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_arg_min(input.begin(), min_output.begin(), index_output.begin(), static_cast<int>(input.size()), env);

  REQUIRE(min_output[0] == 0.0f);
  REQUIRE(index_output[0] == 3);
}

CUB_TEST("Device ArgMin with compare_op uses environment", "[reduce][device]", CUB_SMALL)
{
  auto input        = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto min_output   = c2h::device_vector<float>(1);
  auto index_output = c2h::device_vector<cuda::std::int64_t>(1);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::ArgMin(
      nullptr,
      expected_bytes_allocated,
      input.begin(),
      min_output.begin(),
      index_output.begin(),
      static_cast<int>(input.size()),
      cuda::std::less{}));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_arg_min(
    input.begin(), min_output.begin(), index_output.begin(), static_cast<int>(input.size()), cuda::std::less{}, env);

  REQUIRE(min_output[0] == 0.0f);
  REQUIRE(index_output[0] == 3);
}

CUB_TEST("Device ArgMax uses environment", "[reduce][device]", CUB_SMALL)
{
  auto input        = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto max_output   = c2h::device_vector<float>(1);
  auto index_output = c2h::device_vector<cuda::std::int64_t>(1);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::ArgMax(
      nullptr,
      expected_bytes_allocated,
      input.begin(),
      max_output.begin(),
      index_output.begin(),
      static_cast<int>(input.size())));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_arg_max(input.begin(), max_output.begin(), index_output.begin(), static_cast<int>(input.size()), env);

  REQUIRE(max_output[0] == 4.0f);
  REQUIRE(index_output[0] == 2);
}

CUB_TEST("Device ArgMax with compare_op uses environment", "[reduce][device]", CUB_SMALL)
{
  auto input        = c2h::device_vector<float>{3.0f, 1.0f, 4.0f, 0.0f, 2.0f};
  auto max_output   = c2h::device_vector<float>(1);
  auto index_output = c2h::device_vector<cuda::std::int64_t>(1);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::ArgMax(
      nullptr,
      expected_bytes_allocated,
      input.begin(),
      max_output.begin(),
      index_output.begin(),
      static_cast<int>(input.size()),
      cuda::std::less{}));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_arg_max(
    input.begin(), max_output.begin(), index_output.begin(), static_cast<int>(input.size()), cuda::std::less{}, env);

  REQUIRE(max_output[0] == 4.0f);
  REQUIRE(index_output[0] == 2);
}

CUB_TEST("cub::DeviceReduce::Reduce allows no_init in env overloads", "[reduce][env]", CUB_SMALL)
{
  auto input  = thrust::device_vector<int>{1, 2, 3, 4, 5};
  auto output = thrust::device_vector<int>(1, thrust::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::Reduce(
      nullptr,
      expected_bytes_allocated,
      input.begin(),
      output.begin(),
      input.size(),
      cuda::std::plus<>{},
      cub::detail::reduce::no_init));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_reduce(input.begin(), output.begin(), input.size(), cuda::std::plus<>{}, cub::detail::reduce::no_init, env);
  REQUIRE(output[0] == 15);
}

#if TEST_LAUNCH == 0

template <class EnvT, class TwoPhaseFn>
void run_two_phase(const EnvT& env, TwoPhaseFn two_phase)
{
  const stream_scope scope{cuda::__call_or(cuda::get_stream, cuda::stream_ref{cudaStream_t{}}, env).get()};

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == two_phase(nullptr, temp_storage_bytes));

  c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  REQUIRE(cudaSuccess == two_phase(thrust::raw_pointer_cast(temp_storage.data()), temp_storage_bytes));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

// The launch wrappers copy their arguments, which the non-copyable streams of test_with_custom_streams do not allow
CUB_TEST_CASE("Device Reduce two-phase works with custom streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(1, thrust::no_init);

  test_with_custom_streams([&](const auto& env) {
    run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceReduce::Reduce(
        d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), 7, cuda::std::plus<>{}, 10, env);
    });
    REQUIRE(d_out[0] == 48);
  });
}

CUB_TEST_CASE("Device Sum two-phase works with custom streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(1, thrust::no_init);

  test_with_custom_streams([&](const auto& env) {
    run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), 7, env);
    });
    REQUIRE(d_out[0] == 38);
  });
}

CUB_TEST_CASE("Device Min two-phase works with custom streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(1, thrust::no_init);

  test_with_custom_streams([&](const auto& env) {
    run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceReduce::Min(d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), 7, env);
    });
    REQUIRE(d_out[0] == 0);
  });
}

CUB_TEST_CASE("Device Max two-phase works with custom streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(1, thrust::no_init);

  test_with_custom_streams([&](const auto& env) {
    run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceReduce::Max(d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), 7, env);
    });
    REQUIRE(d_out[0] == 9);
  });
}

CUB_TEST_CASE("Device TransformReduce two-phase works with custom streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(1, thrust::no_init);

  test_with_custom_streams([&](const auto& env) {
    run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceReduce::TransformReduce(
        d_temp_storage,
        temp_storage_bytes,
        d_in.begin(),
        d_out.begin(),
        7,
        cuda::std::plus<>{},
        cuda::std::negate<int>{},
        0,
        env);
    });
    REQUIRE(d_out[0] == -38);
  });
}

CUB_TEST_CASE("Device ReduceByKey two-phase works with custom streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_keys_in{0, 2, 2, 9, 5, 5, 5, 8};
  const c2h::device_vector<int> d_values_in{0, 7, 1, 6, 2, 5, 3, 4};
  c2h::device_vector<int> d_unique_out(5, thrust::no_init);
  c2h::device_vector<int> d_aggregates_out(5, thrust::no_init);
  c2h::device_vector<int> d_num_runs_out(1, thrust::no_init);

  test_with_custom_streams([&](const auto& env) {
    run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceReduce::ReduceByKey(
        d_temp_storage,
        temp_storage_bytes,
        d_keys_in.begin(),
        d_unique_out.begin(),
        d_values_in.begin(),
        d_aggregates_out.begin(),
        d_num_runs_out.begin(),
        cuda::minimum<>{},
        8,
        env);
    });
    REQUIRE(d_num_runs_out[0] == 5);
    REQUIRE(d_unique_out == c2h::device_vector<int>{0, 2, 9, 5, 8});
    REQUIRE(d_aggregates_out == c2h::device_vector<int>{0, 1, 6, 2, 4});
  });
}

#endif // TEST_LAUNCH == 0

// The graph launch appends its own stream argument, which cannot be combined with an environment
#if TEST_LAUNCH != 2

CUB_TEST_CASE("Device Reduce two-phase accepts legacy null streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(1, thrust::no_init);
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_reduce_two_phase(d_in.begin(), d_out.begin(), 7, cuda::std::plus<>{}, 10, nullptr);
  }
  SECTION("literal 0")
  {
    device_reduce_two_phase(d_in.begin(), d_out.begin(), 7, cuda::std::plus<>{}, 10, 0);
  }
  SECTION("cudaStream_t{}")
  {
    device_reduce_two_phase(d_in.begin(), d_out.begin(), 7, cuda::std::plus<>{}, 10, cudaStream_t{});
  }

  REQUIRE(d_out[0] == 48);
}

CUB_TEST_CASE("Device Sum two-phase accepts legacy null streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(1, thrust::no_init);
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_reduce_sum_two_phase(d_in.begin(), d_out.begin(), 7, nullptr);
  }
  SECTION("literal 0")
  {
    device_reduce_sum_two_phase(d_in.begin(), d_out.begin(), 7, 0);
  }
  SECTION("cudaStream_t{}")
  {
    device_reduce_sum_two_phase(d_in.begin(), d_out.begin(), 7, cudaStream_t{});
  }

  REQUIRE(d_out[0] == 38);
}

CUB_TEST_CASE("Device Min two-phase accepts legacy null streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(1, thrust::no_init);
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_reduce_min_two_phase(d_in.begin(), d_out.begin(), 7, nullptr);
  }
  SECTION("literal 0")
  {
    device_reduce_min_two_phase(d_in.begin(), d_out.begin(), 7, 0);
  }
  SECTION("cudaStream_t{}")
  {
    device_reduce_min_two_phase(d_in.begin(), d_out.begin(), 7, cudaStream_t{});
  }

  REQUIRE(d_out[0] == 0);
}

CUB_TEST_CASE("Device Max two-phase accepts legacy null streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(1, thrust::no_init);
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_reduce_max_two_phase(d_in.begin(), d_out.begin(), 7, nullptr);
  }
  SECTION("literal 0")
  {
    device_reduce_max_two_phase(d_in.begin(), d_out.begin(), 7, 0);
  }
  SECTION("cudaStream_t{}")
  {
    device_reduce_max_two_phase(d_in.begin(), d_out.begin(), 7, cudaStream_t{});
  }

  REQUIRE(d_out[0] == 9);
}

CUB_TEST_CASE("Device TransformReduce two-phase accepts legacy null streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9};
  c2h::device_vector<int> d_out(1, thrust::no_init);
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_transform_reduce_two_phase(
      d_in.begin(), d_out.begin(), 7, cuda::std::plus<>{}, cuda::std::negate<int>{}, 0, nullptr);
  }
  SECTION("literal 0")
  {
    device_transform_reduce_two_phase(
      d_in.begin(), d_out.begin(), 7, cuda::std::plus<>{}, cuda::std::negate<int>{}, 0, 0);
  }
  SECTION("cudaStream_t{}")
  {
    device_transform_reduce_two_phase(
      d_in.begin(), d_out.begin(), 7, cuda::std::plus<>{}, cuda::std::negate<int>{}, 0, cudaStream_t{});
  }

  REQUIRE(d_out[0] == -38);
}

CUB_TEST_CASE("Device ReduceByKey two-phase accepts legacy null streams", "[reduce][device]", CUB_SMALL)
{
  const c2h::device_vector<int> d_keys_in{0, 2, 2, 9, 5, 5, 5, 8};
  const c2h::device_vector<int> d_values_in{0, 7, 1, 6, 2, 5, 3, 4};
  c2h::device_vector<int> d_unique_out(5, thrust::no_init);
  c2h::device_vector<int> d_aggregates_out(5, thrust::no_init);
  c2h::device_vector<int> d_num_runs_out(1, thrust::no_init);
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_reduce_by_key_two_phase(
      d_keys_in.begin(),
      d_unique_out.begin(),
      d_values_in.begin(),
      d_aggregates_out.begin(),
      d_num_runs_out.begin(),
      cuda::minimum<>{},
      8,
      nullptr);
  }
  SECTION("literal 0")
  {
    device_reduce_by_key_two_phase(
      d_keys_in.begin(),
      d_unique_out.begin(),
      d_values_in.begin(),
      d_aggregates_out.begin(),
      d_num_runs_out.begin(),
      cuda::minimum<>{},
      8,
      0);
  }
  SECTION("cudaStream_t{}")
  {
    device_reduce_by_key_two_phase(
      d_keys_in.begin(),
      d_unique_out.begin(),
      d_values_in.begin(),
      d_aggregates_out.begin(),
      d_num_runs_out.begin(),
      cuda::minimum<>{},
      8,
      cudaStream_t{});
  }

  REQUIRE(d_num_runs_out[0] == 5);
  REQUIRE(d_unique_out == c2h::device_vector<int>{0, 2, 9, 5, 8});
  REQUIRE(d_aggregates_out == c2h::device_vector<int>{0, 1, 6, 2, 4});
}

// The tuning environments are empty classes, which older CTKs (at least 12.9 and 13.0) cannot pass as kernel
// parameters, so these tests cannot use the device launch (TEST_LAUNCH == 1).
#  if TEST_LAUNCH == 0

CUB_TEST("Device Reduce two-phase can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  const auto d_in = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  c2h::device_vector<int> d_out(1, thrust::no_init);
  const auto env = cuda::execution::tune(reduce_tuning<target_block_size>{});

  device_reduce_two_phase(d_in, d_out.begin(), 1, cuda::std::plus<>{}, 0, env);

  REQUIRE(d_out[0] == 1);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device Sum two-phase can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  const auto d_in = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  c2h::device_vector<int> d_out(1, thrust::no_init);
  const auto env = cuda::execution::tune(reduce_tuning<target_block_size>{});

  device_reduce_sum_two_phase(d_in, d_out.begin(), 1, env);

  REQUIRE(d_out[0] == 1);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device Min two-phase can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  const auto d_in = block_size_extracting_constant_iterator(42, thrust::raw_pointer_cast(d_block_size.data()));
  c2h::device_vector<int> d_out(1, thrust::no_init);
  const auto env = cuda::execution::tune(reduce_tuning<target_block_size>{});

  device_reduce_min_two_phase(d_in, d_out.begin(), 1, env);

  REQUIRE(d_out[0] == 42);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device Max two-phase can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  const auto d_in = block_size_extracting_constant_iterator(42, thrust::raw_pointer_cast(d_block_size.data()));
  c2h::device_vector<int> d_out(1, thrust::no_init);
  const auto env = cuda::execution::tune(reduce_tuning<target_block_size>{});

  device_reduce_max_two_phase(d_in, d_out.begin(), 1, env);

  REQUIRE(d_out[0] == 42);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device TransformReduce two-phase can be tuned", "[reduce][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  const auto d_in = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  c2h::device_vector<int> d_out(1, thrust::no_init);
  const auto env = cuda::execution::tune(reduce_tuning<target_block_size>{});

  device_transform_reduce_two_phase(d_in, d_out.begin(), 1, cuda::std::plus<>{}, cuda::std::negate<int>{}, 0, env);

  REQUIRE(d_out[0] == -1);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device ReduceByKey two-phase can be tuned", "[reduce][device]", CUB_SMALL, reduce_by_key_block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const c2h::device_vector<int> d_keys_in{0, 2, 2, 9, 5, 5, 5, 8};
  const c2h::device_vector<int> d_values_in{0, 7, 1, 6, 2, 5, 3, 4};
  c2h::device_vector<int> d_unique_out(5, thrust::no_init);
  c2h::device_vector<int> d_aggregates_out(5, thrust::no_init);
  c2h::device_vector<int> d_num_runs_out(1, thrust::no_init);
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  const block_size_extracting_op<cuda::minimum<int>> reduction_op{thrust::raw_pointer_cast(d_block_size.data())};
  const auto env = cuda::execution::tune(reduce_by_key_tuning<target_block_size>{});

  device_reduce_by_key_two_phase(
    d_keys_in.begin(),
    d_unique_out.begin(),
    d_values_in.begin(),
    d_aggregates_out.begin(),
    d_num_runs_out.begin(),
    reduction_op,
    8,
    env);

  REQUIRE(d_num_runs_out[0] == 5);
  REQUIRE(d_unique_out == c2h::device_vector<int>{0, 2, 9, 5, 8});
  REQUIRE(d_aggregates_out == c2h::device_vector<int>{0, 1, 6, 2, 4});
  REQUIRE(d_block_size[0] == target_block_size);
}

#  endif // TEST_LAUNCH == 0

#endif // TEST_LAUNCH != 2

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test ReducePolicy properties", "[reduce][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::ReducePolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::ReducePolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::ReducePassPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::ReducePassPolicy>);

  // aggregate init
  constexpr auto p1_multi = cub::ReducePassPolicy{
    256, 16, 4, cub::BlockReduceAlgorithm::BLOCK_REDUCE_WARP_REDUCTIONS, cub::CacheLoadModifier::LOAD_LDG};
  constexpr auto p1_single = cub::ReducePassPolicy{
    128, 8, 2, cub::BlockReduceAlgorithm::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, cub::CacheLoadModifier::LOAD_DEFAULT};
  constexpr auto p1 = cub::ReducePolicy{p1_multi, p1_single};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2_multi = cub::ReducePassPolicy{
    .threads_per_block = 256,
    .items_per_thread  = 16,
    .vec_size          = 4,
    .reduce_algorithm  = cub::BlockReduceAlgorithm::BLOCK_REDUCE_WARP_REDUCTIONS,
    .load_modifier     = cub::CacheLoadModifier::LOAD_LDG};
  constexpr auto p2_single = cub::ReducePassPolicy{
    .threads_per_block = 128,
    .items_per_thread  = 8,
    .vec_size          = 2,
    .reduce_algorithm  = cub::BlockReduceAlgorithm::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY,
    .load_modifier     = cub::CacheLoadModifier::LOAD_DEFAULT};
  constexpr auto p2 = cub::ReducePolicy{.multi_tile = p2_multi, .single_tile = p2_single};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2_multi  = p1_multi;
  constexpr auto p2_single = p1_single;
  constexpr auto p2        = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1_multi == p2_multi);
  STATIC_REQUIRE_FALSE(p1_multi != p2_multi);

  STATIC_REQUIRE(p1_single == p2_single);
  STATIC_REQUIRE_FALSE(p1_single != p2_single);

  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  auto to_string = [](const auto& p) {
    std::ostringstream os;
    os << p;
    // the stream that CUB logs the policy with must format it like a standard stream with std::boolalpha
    std::ostringstream alpha_os;
    alpha_os << std::boolalpha << p;
    cub::detail::log_stream log_os;
    log_os << p;
    REQUIRE(alpha_os.str() == log_os.c_str());
    return os.str();
  };
  REQUIRE(to_string(p1_multi)
          == "ReducePassPolicy { .threads_per_block = 256, .items_per_thread = 16, .vec_size = 4"
             ", .reduce_algorithm = BLOCK_REDUCE_WARP_REDUCTIONS, .load_modifier = LOAD_LDG }");
  REQUIRE(to_string(p1_single)
          == "ReducePassPolicy { .threads_per_block = 128, .items_per_thread = 8, .vec_size = 2"
             ", .reduce_algorithm = BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, .load_modifier = LOAD_DEFAULT }");
  REQUIRE(to_string(p1)
          == "ReducePolicy { .multi_tile = ReducePassPolicy { .threads_per_block = 256"
             ", .items_per_thread = 16, .vec_size = 4"
             ", .reduce_algorithm = BLOCK_REDUCE_WARP_REDUCTIONS, .load_modifier = LOAD_LDG }"
             ", .single_tile = ReducePassPolicy { .threads_per_block = 128"
             ", .items_per_thread = 8, .vec_size = 2"
             ", .reduce_algorithm = BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, .load_modifier = LOAD_DEFAULT } }");
}

CUB_TEST("Test ReduceByKeyPolicy properties", "[reduce][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::ReduceByKeyPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::ReduceByKeyPolicy>);

  // aggregate init
  constexpr auto p1 = cub::ReduceByKeyPolicy{
    cub::ReduceByKeyAlgorithm::lookback,
    {128,
     7,
     cub::BLOCK_LOAD_DIRECT,
     cub::LOAD_DEFAULT,
     cub::BLOCK_SCAN_WARP_SCANS,
     {cub::LookbackDelayAlgorithm::fixed_delay, 832, 1165}}};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::ReduceByKeyPolicy{
    .algorithm = cub::ReduceByKeyAlgorithm::lookback,
    .lookback  = cub::ReduceByKeyLookbackPolicy{
      .threads_per_block = 128,
      .items_per_thread  = 7,
      .load_algorithm    = cub::BLOCK_LOAD_DIRECT,
      .load_modifier     = cub::LOAD_DEFAULT,
      .scan_algorithm    = cub::BLOCK_SCAN_WARP_SCANS,
      .lookback_delay    = cub::LookbackDelayPolicy{
        .kind = cub::LookbackDelayAlgorithm::fixed_delay, .delay = 832, .l2_write_latency = 1165}}};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2 = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  auto to_string = [](const auto& p) {
    std::ostringstream os;
    os << p;
    // the stream that CUB logs the policy with must format it like a standard stream with std::boolalpha
    std::ostringstream alpha_os;
    alpha_os << std::boolalpha << p;
    cub::detail::log_stream log_os;
    log_os << p;
    REQUIRE(alpha_os.str() == log_os.c_str());
    return os.str();
  };
  REQUIRE(to_string(p1)
          == "ReduceByKeyPolicy { .algorithm = ReduceByKeyAlgorithm::lookback"
             ", .lookback = ReduceByKeyLookbackPolicy { .threads_per_block = 128, .items_per_thread = 7"
             ", .load_algorithm = BLOCK_LOAD_DIRECT, .load_modifier = LOAD_DEFAULT"
             ", .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
             ", .lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
             ", .delay = 832, .l2_write_latency = 1165 } } }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
