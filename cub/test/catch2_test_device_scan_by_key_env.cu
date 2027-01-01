// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_load.cuh> // IWYU pragma: keep
#include <cub/block/block_scan.cuh> // IWYU pragma: keep
#include <cub/block/block_store.cuh> // IWYU pragma: keep
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_scan.cuh>
#include <cub/device/dispatch/tuning/tuning_scan_by_key.cuh> // IWYU pragma: keep
#include <cub/thread/thread_load.cuh> // IWYU pragma: keep

#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/iterator>
#include <cuda/memory_resource> // IWYU pragma: keep
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/stream> // IWYU pragma: keep

#include <driver_types.h>
#if TEST_LAUNCH == 0
#  include <cuda_runtime_api.h>
#endif // TEST_LAUNCH == 0

#include <cstddef>
#include <sstream> // IWYU pragma: keep

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "catch2_test_memory_resources.h" // IWYU pragma: keep
#include "stream_registry_factory.h" // IWYU pragma: keep
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceScan::ExclusiveSumByKey, device_scan_exclusive_sum_by_key);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceScan::ExclusiveScanByKey, device_scan_exclusive_scan_by_key);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceScan::InclusiveSumByKey, device_scan_inclusive_sum_by_key);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceScan::InclusiveScanByKey, device_scan_inclusive_scan_by_key);

DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::ExclusiveSumByKey, device_scan_exclusive_sum_by_key_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::ExclusiveScanByKey, device_scan_exclusive_scan_by_key_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::InclusiveSumByKey, device_scan_inclusive_sum_by_key_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::InclusiveScanByKey, device_scan_inclusive_scan_by_key_two_phase);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

#if TEST_LAUNCH == 0
using block_size_check_t = block_size_extracting_op<cuda::std::plus<>>;

CUB_TEST_CASE("Device scan exclusive-sum-by-key works with default environment", "[scan][by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  auto num_items    = 7;
  const auto d_keys = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in   = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out        = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);

  // Complete setup before invoking the API without a stream.
  stream.sync();

  REQUIRE(cudaSuccess == cub::DeviceScan::ExclusiveSumByKey(d_keys.data(), d_in.data(), d_out.data(), num_items));

  const auto expected = c2h::make_host_buffer<int>(stream, {0, 8, 0, 7, 12, 0, 0});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(c2h::default_stream_ref(), expected));
}

CUB_TEST_CASE("Device scan exclusive-scan-by-key works with default environment", "[scan][by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using num_items_t = int;
  using key_t       = int;
  using value_t     = int;
  using accum_t     = value_t;

  using selector_t = cub::detail::scan_by_key::policy_selector_from_types<key_t, accum_t, value_t, block_size_check_t>;

  cudaDeviceProp device_props{};
  REQUIRE(cudaSuccess == cudaGetDeviceProperties(&device_props, c2h::current_device().get()));

  const auto target_block_size =
    selector_t{}(cuda::compute_capability{device_props.major, device_props.minor}).lookback.threads_per_block;

  const num_items_t num_items = 1;
  const auto d_keys           = c2h::make_device_buffer<key_t>(stream, {0});
  auto d_block_size           = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  const block_size_check_t block_size_check{d_block_size.data()};
  auto d_in  = cuda::constant_iterator(value_t{1});
  auto d_out = c2h::make_device_buffer<value_t>(stream, 1, cuda::no_init);
  auto init  = value_t{0};

  // Complete setup before invoking the API without a stream.
  stream.sync();

  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveScanByKey(d_keys.data(), d_in, d_out.data(), block_size_check, init, num_items));

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), d_out) == init);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), d_block_size) == static_cast<unsigned int>(target_block_size));
}

CUB_TEST_CASE("Device scan inclusive-sum-by-key works with default environment", "[scan][by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  auto num_items    = 7;
  const auto d_keys = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in   = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out        = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);

  // Complete setup before invoking the API without a stream.
  stream.sync();

  REQUIRE(cudaSuccess == cub::DeviceScan::InclusiveSumByKey(d_keys.data(), d_in.data(), d_out.data(), num_items));

  const auto expected = c2h::make_host_buffer<int>(stream, {8, 14, 7, 12, 15, 0, 9});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(c2h::default_stream_ref(), expected));
}

CUB_TEST_CASE("Device scan inclusive-scan-by-key works with default environment", "[scan][by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using num_items_t = int;
  using key_t       = int;
  using value_t     = int;
  using accum_t     = value_t;

  using selector_t = cub::detail::scan_by_key::policy_selector_from_types<key_t, accum_t, value_t, block_size_check_t>;

  const auto cc                = stream.device().attribute(cuda::device_attributes::compute_capability);
  const auto target_block_size = selector_t{}(cc).lookback.threads_per_block;

  const num_items_t num_items = 1;
  auto d_keys                 = c2h::make_device_buffer<key_t>(stream, {0});
  auto d_block_size           = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  const block_size_check_t block_size_check{d_block_size.data()};
  auto d_in  = cuda::constant_iterator(value_t{1});
  auto d_out = c2h::make_device_buffer<value_t>(stream, 1, cuda::no_init);

  // Complete setup before invoking the API without a stream.
  stream.sync();

  REQUIRE(
    cudaSuccess == cub::DeviceScan::InclusiveScanByKey(d_keys.data(), d_in, d_out.data(), block_size_check, num_items));

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), d_out) == value_t{1});
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), d_block_size) == static_cast<unsigned int>(target_block_size));
}

#endif

#if TEST_LAUNCH != 1

template <int BlockThreads>
struct scan_by_key_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::ScanByKeyPolicy
  {
    return {cub::ScanByKeyAlgorithm::lookback,
            {BlockThreads,
             1,
             cub::BLOCK_LOAD_DIRECT,
             cub::LOAD_DEFAULT,
             cub::BLOCK_STORE_DIRECT,
             cub::BLOCK_SCAN_WARP_SCANS,
             {}}};
  }
};

template <int BlockThreads>
struct scan_by_key_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::ScanByKeyPolicy policy) const
    -> cub::ScanByKeyPolicy
  {
    policy.algorithm                  = cub::ScanByKeyAlgorithm::lookback;
    policy.lookback.threads_per_block = BlockThreads;
    return policy;
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;
using block_size_extracting_scan_op_t  = block_size_extracting_op<cuda::std::plus<>>;
using block_size_extracting_equality_t = block_size_extracting_op<cuda::std::equal_to<>>;

CUB_TEST("DeviceScan::ExclusiveSumByKey can be tuned", "[scan][by_key][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto d_keys                        = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in                          = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out                               = c2h::make_device_buffer<int>(stream, 7, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto equality_op = block_size_extracting_equality_t{d_block_size.data()};
  auto env = stdexec::env{cuda::execution::tune(scan_by_key_tuning<target_block_size>{}), cuda::stream_ref{stream}};

  device_scan_exclusive_sum_by_key(d_keys.begin(), d_in.begin(), d_out.begin(), 7, equality_op, env);

  const auto expected = c2h::make_host_buffer<int>(stream, {0, 8, 0, 7, 12, 0, 0});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceScan::ExclusiveScanByKey tuning can be modified", "[scan][by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  const auto d_keys                        = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in                          = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out                               = c2h::make_device_buffer<int>(stream, 7, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto scan_op = block_size_extracting_scan_op_t{d_block_size.data()};

  {
    device_scan_exclusive_scan_by_key(
      d_keys.data(),
      d_in.data(),
      d_out.data(),
      scan_op,
      0,
      7,
      cuda::std::equal_to<>{},
      stdexec::env{cuda::stream_ref{stream}});
    const unsigned int default_block_size = c2h::read_single(stream, d_block_size);
    REQUIRE(default_block_size != target_block_size);
    c2h::fill(stream, d_block_size, 0u);
  }

  auto env =
    stdexec::env{cuda::execution::tune(scan_by_key_tuning_transform<target_block_size>{}), cuda::stream_ref{stream}};

  device_scan_exclusive_scan_by_key(
    d_keys.data(), d_in.data(), d_out.data(), scan_op, 0, 7, cuda::std::equal_to<>{}, env);

  const auto expected = c2h::make_host_buffer<int>(stream, {0, 8, 0, 7, 12, 0, 0});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceScan::ExclusiveScanByKey can be tuned", "[scan][by_key][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto d_keys                        = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in                          = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out                               = c2h::make_device_buffer<int>(stream, 7, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto scan_op = block_size_extracting_scan_op_t{d_block_size.data()};
  auto env     = stdexec::env{cuda::execution::tune(scan_by_key_tuning<target_block_size>{}), cuda::stream_ref{stream}};

  device_scan_exclusive_scan_by_key(
    d_keys.data(), d_in.data(), d_out.data(), scan_op, 0, 7, cuda::std::equal_to<>{}, env);

  const auto expected = c2h::make_host_buffer<int>(stream, {0, 8, 0, 7, 12, 0, 0});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceScan::InclusiveSumByKey can be tuned", "[scan][by_key][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto d_keys                        = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in                          = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out                               = c2h::make_device_buffer<int>(stream, 7, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto equality_op = block_size_extracting_equality_t{d_block_size.data()};
  auto env = stdexec::env{cuda::execution::tune(scan_by_key_tuning<target_block_size>{}), cuda::stream_ref{stream}};

  device_scan_inclusive_sum_by_key(d_keys.data(), d_in.data(), d_out.data(), 7, equality_op, env);

  const auto expected = c2h::make_host_buffer<int>(stream, {8, 14, 7, 12, 15, 0, 9});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceScan::InclusiveScanByKey can be tuned", "[scan][by_key][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto d_keys                        = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in                          = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out                               = c2h::make_device_buffer<int>(stream, 7, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto scan_op = block_size_extracting_scan_op_t{d_block_size.data()};
  auto env     = stdexec::env{cuda::execution::tune(scan_by_key_tuning<target_block_size>{}), cuda::stream_ref{stream}};

  device_scan_inclusive_scan_by_key(d_keys.data(), d_in.data(), d_out.data(), scan_op, 7, cuda::std::equal_to<>{}, env);

  const auto expected = c2h::make_host_buffer<int>(stream, {8, 14, 7, 12, 15, 0, 9});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

#endif // TEST_LAUNCH != 1

CUB_TEST("Device scan exclusive-sum-by-key uses environment", "[scan][by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using num_items_t = int;

  const num_items_t num_items = 7;
  const auto d_keys           = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in             = c2h::make_device_buffer<float>(stream, {8.0f, 6.0f, 7.0f, 5.0f, 3.0f, 0.0f, 9.0f});
  auto d_out                  = c2h::make_device_buffer<float>(stream, num_items, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveSumByKey(
      nullptr, expected_bytes_allocated, d_keys.data(), d_in.data(), d_out.data(), num_items, cuda::std::equal_to<>{}));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated), cuda::stream_ref{stream}};

  device_scan_exclusive_sum_by_key(d_keys.data(), d_in.data(), d_out.data(), num_items, cuda::std::equal_to<>{}, env);

  const auto expected = c2h::make_host_buffer<float>(stream, {0.0f, 8.0f, 0.0f, 7.0f, 12.0f, 0.0f, 0.0f});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
}

CUB_TEST("Device scan exclusive-scan-by-key uses environment", "[scan][by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using scan_op_t   = cuda::std::plus<>;
  using num_items_t = int;

  const num_items_t num_items = 7;
  const auto d_keys           = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in             = c2h::make_device_buffer<float>(stream, {8.0f, 6.0f, 7.0f, 5.0f, 3.0f, 0.0f, 9.0f});
  auto d_out                  = c2h::make_device_buffer<float>(stream, num_items, cuda::no_init);
  auto init                   = 0.0f;

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveScanByKey(
      nullptr,
      expected_bytes_allocated,
      d_keys.data(),
      d_in.data(),
      d_out.data(),
      scan_op_t{},
      init,
      num_items,
      cuda::std::equal_to<>{}));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated), cuda::stream_ref{stream}};

  device_scan_exclusive_scan_by_key(
    d_keys.data(), d_in.data(), d_out.data(), scan_op_t{}, init, num_items, cuda::std::equal_to<>{}, env);

  const auto expected = c2h::make_host_buffer<float>(stream, {0.0f, 8.0f, 0.0f, 7.0f, 12.0f, 0.0f, 0.0f});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
}

CUB_TEST("Device scan inclusive-sum-by-key uses environment", "[scan][by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using num_items_t = int;

  const num_items_t num_items = 7;
  const auto d_keys           = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in             = c2h::make_device_buffer<float>(stream, {8.0f, 6.0f, 7.0f, 5.0f, 3.0f, 0.0f, 9.0f});
  auto d_out                  = c2h::make_device_buffer<float>(stream, num_items, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::InclusiveSumByKey(
      nullptr, expected_bytes_allocated, d_keys.data(), d_in.data(), d_out.data(), num_items, cuda::std::equal_to<>{}));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated), cuda::stream_ref{stream}};

  device_scan_inclusive_sum_by_key(d_keys.data(), d_in.data(), d_out.data(), num_items, cuda::std::equal_to<>{}, env);

  const auto expected = c2h::make_host_buffer<float>(stream, {8.0f, 14.0f, 7.0f, 12.0f, 15.0f, 0.0f, 9.0f});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
}

CUB_TEST("Device scan inclusive-scan-by-key uses environment", "[scan][by_key][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using scan_op_t   = cuda::std::plus<>;
  using num_items_t = int;

  const num_items_t num_items = 7;
  const auto d_keys           = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in             = c2h::make_device_buffer<float>(stream, {8.0f, 6.0f, 7.0f, 5.0f, 3.0f, 0.0f, 9.0f});
  auto d_out                  = c2h::make_device_buffer<float>(stream, num_items, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::InclusiveScanByKey(
      nullptr,
      expected_bytes_allocated,
      d_keys.data(),
      d_in.data(),
      d_out.data(),
      scan_op_t{},
      num_items,
      cuda::std::equal_to<>{}));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated), cuda::stream_ref{stream}};

  device_scan_inclusive_scan_by_key(
    d_keys.data(), d_in.data(), d_out.data(), scan_op_t{}, num_items, cuda::std::equal_to<>{}, env);

  const auto expected = c2h::make_host_buffer<float>(stream, {8.0f, 14.0f, 7.0f, 12.0f, 15.0f, 0.0f, 9.0f});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
}

struct key_group_equal
{
  __host__ __device__ bool operator()(cuda::std::int32_t lhs, cuda::std::int32_t rhs) const
  {
    return lhs / 2 == rhs / 2;
  }
};

#if TEST_LAUNCH == 0

// Explicit-storage calls bypass the launch wrappers, so test them only in the host-launch variant.
template <class TwoPhaseFn, class EnvT>
size_t run_two_phase(TwoPhaseFn two_phase, const EnvT& env, cuda::stream_ref stream = c2h::default_stream_ref())
{
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == two_phase(nullptr, temp_storage_bytes, env));

  auto temp_storage =
    c2h::make_device_buffer<cuda::std::uint8_t>(stream, c2h::current_device(), temp_storage_bytes, cuda::no_init);
  {
    const stream_scope scope{stream.get()};
    REQUIRE(cudaSuccess == two_phase(temp_storage.data(), temp_storage_bytes, env));
  }
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  stream.sync();
  return temp_storage_bytes;
}

template <class TwoPhaseFn>
void test_two_phase_env_kinds(const cuda::stream& stream, size_t expected_temp_storage_bytes, TwoPhaseFn two_phase)
{
  // Some sections use the default stream, so complete the owning stream's setup first.
  stream.sync();
  test_with_custom_streams(
    [&](const auto& env) {
      REQUIRE(run_two_phase(two_phase, env, stream) == expected_temp_storage_bytes);
    },
    stream);

  SECTION("default environment")
  {
    REQUIRE(run_two_phase(two_phase, stdexec::env<>{}) == expected_temp_storage_bytes);
  }

  SECTION("memory resource is ignored")
  {
    const auto mr_env = stdexec::prop{cuda::mr::get_memory_resource_t{}, throwing_memory_resource{}};
    REQUIRE(run_two_phase(two_phase, stdexec::env{mr_env}) == expected_temp_storage_bytes);
  }
}

CUB_TEST_CASE("DeviceScan::ExclusiveSumByKey works with user provided memory and environment",
              "[scan][by_key][device]",
              CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr cuda::std::int32_t num_items = 7;
  const auto d_keys                      = c2h::make_device_buffer<cuda::std::int32_t>(stream, {0, 1, 2, 3, 2, 4, 5});
  const auto d_in                        = c2h::make_device_buffer<cuda::std::int32_t>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out = c2h::make_device_buffer<cuda::std::int32_t>(stream, num_items, cuda::no_init);

  size_t expected_bytes{};
  REQUIRE(cudaSuccess
          == cub::DeviceScan::ExclusiveSumByKey(
            nullptr, expected_bytes, d_keys.data(), d_in.data(), d_out.data(), num_items));

  test_two_phase_env_kinds(stream, expected_bytes, [&](void* storage, size_t& bytes, const auto& env) {
    return cub::DeviceScan::ExclusiveSumByKey(
      storage, bytes, d_keys.data(), d_in.data(), d_out.data(), num_items, key_group_equal{}, env);
  });

  const auto expected = c2h::make_host_buffer<cuda::std::int32_t>(stream, {0, 8, 0, 7, 12, 0, 0});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
}

CUB_TEST_CASE("DeviceScan::ExclusiveScanByKey works with user provided memory and environment",
              "[scan][by_key][device]",
              CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr cuda::std::int32_t num_items = 7;
  const auto d_keys                      = c2h::make_device_buffer<cuda::std::int32_t>(stream, {0, 1, 2, 3, 2, 4, 5});
  const auto d_in                        = c2h::make_device_buffer<cuda::std::int32_t>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out = c2h::make_device_buffer<cuda::std::int32_t>(stream, num_items, cuda::no_init);

  size_t expected_bytes{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveScanByKey(
      nullptr, expected_bytes, d_keys.data(), d_in.data(), d_out.data(), cuda::std::multiplies<>{}, 2, num_items));

  test_two_phase_env_kinds(stream, expected_bytes, [&](void* storage, size_t& bytes, const auto& env) {
    return cub::DeviceScan::ExclusiveScanByKey(
      storage,
      bytes,
      d_keys.data(),
      d_in.data(),
      d_out.data(),
      cuda::std::multiplies<>{},
      2,
      num_items,
      key_group_equal{},
      env);
  });

  const auto expected = c2h::make_host_buffer<cuda::std::int32_t>(stream, {2, 16, 2, 14, 70, 2, 0});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
}

CUB_TEST_CASE("DeviceScan::InclusiveSumByKey works with user provided memory and environment",
              "[scan][by_key][device]",
              CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr cuda::std::int32_t num_items = 7;
  const auto d_keys                      = c2h::make_device_buffer<cuda::std::int32_t>(stream, {0, 1, 2, 3, 2, 4, 5});
  const auto d_in                        = c2h::make_device_buffer<cuda::std::int32_t>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out = c2h::make_device_buffer<cuda::std::int32_t>(stream, num_items, cuda::no_init);

  size_t expected_bytes{};
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveSumByKey(
            nullptr, expected_bytes, d_keys.data(), d_in.data(), d_out.data(), num_items));

  test_two_phase_env_kinds(stream, expected_bytes, [&](void* storage, size_t& bytes, const auto& env) {
    return cub::DeviceScan::InclusiveSumByKey(
      storage, bytes, d_keys.data(), d_in.data(), d_out.data(), num_items, key_group_equal{}, env);
  });

  const auto expected = c2h::make_host_buffer<cuda::std::int32_t>(stream, {8, 14, 7, 12, 15, 0, 9});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
}

CUB_TEST_CASE("DeviceScan::InclusiveScanByKey works with user provided memory and environment",
              "[scan][by_key][device]",
              CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr cuda::std::int32_t num_items = 7;
  const auto d_keys                      = c2h::make_device_buffer<cuda::std::int32_t>(stream, {0, 1, 2, 3, 2, 4, 5});
  const auto d_in                        = c2h::make_device_buffer<cuda::std::int32_t>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out = c2h::make_device_buffer<cuda::std::int32_t>(stream, num_items, cuda::no_init);

  size_t expected_bytes{};
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScanByKey(
            nullptr, expected_bytes, d_keys.data(), d_in.data(), d_out.data(), cuda::std::multiplies<>{}, num_items));

  test_two_phase_env_kinds(stream, expected_bytes, [&](void* storage, size_t& bytes, const auto& env) {
    return cub::DeviceScan::InclusiveScanByKey(
      storage,
      bytes,
      d_keys.data(),
      d_in.data(),
      d_out.data(),
      cuda::std::multiplies<>{},
      num_items,
      key_group_equal{},
      env);
  });

  const auto expected = c2h::make_host_buffer<cuda::std::int32_t>(stream, {8, 48, 7, 35, 105, 0, 0});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
}

CUB_TEST("DeviceScan::ExclusiveSumByKey can be tuned with user provided memory",
         "[scan][by_key][device]",
         CUB_SMALL,
         block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto d_keys                        = c2h::make_device_buffer<cuda::std::int32_t>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in                          = c2h::make_device_buffer<cuda::std::int32_t>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out                               = c2h::make_device_buffer<cuda::std::int32_t>(stream, 7, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  const block_size_extracting_equality_t block_size_check{d_block_size.data()};
  const auto env =
    stdexec::env{cuda::execution::tune(scan_by_key_tuning<target_block_size>{}), cuda::stream_ref{stream}};

  run_two_phase(
    [&](void* storage, size_t& bytes, const auto& run_env) {
      return cub::DeviceScan::ExclusiveSumByKey(
        storage, bytes, d_keys.data(), d_in.data(), d_out.data(), 7, block_size_check, run_env);
    },
    env,
    stream);

  const auto expected = c2h::make_host_buffer<cuda::std::int32_t>(stream, {0, 8, 0, 7, 12, 0, 0});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceScan::ExclusiveScanByKey can be tuned with user provided memory",
         "[scan][by_key][device]",
         CUB_SMALL,
         block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto d_keys                        = c2h::make_device_buffer<cuda::std::int32_t>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in                          = c2h::make_device_buffer<cuda::std::int32_t>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out                               = c2h::make_device_buffer<cuda::std::int32_t>(stream, 7, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  const block_size_extracting_scan_op_t block_size_check{d_block_size.data()};
  const auto env =
    stdexec::env{cuda::execution::tune(scan_by_key_tuning<target_block_size>{}), cuda::stream_ref{stream}};

  run_two_phase(
    [&](void* storage, size_t& bytes, const auto& run_env) {
      return cub::DeviceScan::ExclusiveScanByKey(
        storage,
        bytes,
        d_keys.data(),
        d_in.data(),
        d_out.data(),
        block_size_check,
        0,
        7,
        cuda::std::equal_to<>{},
        run_env);
    },
    env,
    stream);

  const auto expected = c2h::make_host_buffer<cuda::std::int32_t>(stream, {0, 8, 0, 7, 12, 0, 0});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceScan::InclusiveSumByKey can be tuned with user provided memory",
         "[scan][by_key][device]",
         CUB_SMALL,
         block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto d_keys                        = c2h::make_device_buffer<cuda::std::int32_t>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in                          = c2h::make_device_buffer<cuda::std::int32_t>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out                               = c2h::make_device_buffer<cuda::std::int32_t>(stream, 7, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  const block_size_extracting_equality_t block_size_check{d_block_size.data()};
  const auto env =
    stdexec::env{cuda::execution::tune(scan_by_key_tuning<target_block_size>{}), cuda::stream_ref{stream}};

  run_two_phase(
    [&](void* storage, size_t& bytes, const auto& run_env) {
      return cub::DeviceScan::InclusiveSumByKey(
        storage, bytes, d_keys.data(), d_in.data(), d_out.data(), 7, block_size_check, run_env);
    },
    env,
    stream);

  const auto expected = c2h::make_host_buffer<cuda::std::int32_t>(stream, {8, 14, 7, 12, 15, 0, 9});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceScan::InclusiveScanByKey can be tuned with user provided memory",
         "[scan][by_key][device]",
         CUB_SMALL,
         block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto d_keys                        = c2h::make_device_buffer<cuda::std::int32_t>(stream, {0, 0, 1, 1, 1, 2, 2});
  const auto d_in                          = c2h::make_device_buffer<cuda::std::int32_t>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_out                               = c2h::make_device_buffer<cuda::std::int32_t>(stream, 7, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  const block_size_extracting_scan_op_t block_size_check{d_block_size.data()};
  const auto env =
    stdexec::env{cuda::execution::tune(scan_by_key_tuning<target_block_size>{}), cuda::stream_ref{stream}};

  run_two_phase(
    [&](void* storage, size_t& bytes, const auto& run_env) {
      return cub::DeviceScan::InclusiveScanByKey(
        storage, bytes, d_keys.data(), d_in.data(), d_out.data(), block_size_check, 7, cuda::std::equal_to<>{}, run_env);
    },
    env,
    stream);

  const auto expected = c2h::make_host_buffer<cuda::std::int32_t>(stream, {8, 14, 7, 12, 15, 0, 9});
  REQUIRE_THAT_QUIET(d_out, c2h::Equals(stream, expected));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

#endif // TEST_LAUNCH == 0

// The graph launch appends its own stream argument, which cannot be combined with an environment
#if TEST_LAUNCH != 2

// Before the environment parameter, the two-phase overloads took `cudaStream_t stream = nullptr`, so callers passing
// nullptr, a literal 0 or cudaStream_t{} for the stream exist. All must keep compiling and keep running on the default
// stream.
CUB_TEST_CASE("DeviceScan ByKey two-phase overloads accept legacy null stream arguments",
              "[scan][by_key][device]",
              CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr cuda::std::int32_t num_items = 7;
  const auto d_keys                      = c2h::make_device_buffer<cuda::std::int32_t>(stream, {0, 1, 2, 3, 2, 4, 5});
  const auto d_in                        = c2h::make_device_buffer<cuda::std::int32_t>(stream, {8, 6, 7, 5, 3, 0, 9});
  auto d_exclusive_sum  = c2h::make_device_buffer<cuda::std::int32_t>(stream, num_items, cuda::no_init);
  auto d_exclusive_scan = c2h::make_device_buffer<cuda::std::int32_t>(stream, num_items, cuda::no_init);
  auto d_inclusive_sum  = c2h::make_device_buffer<cuda::std::int32_t>(stream, num_items, cuda::no_init);
  auto d_inclusive_scan = c2h::make_device_buffer<cuda::std::int32_t>(stream, num_items, cuda::no_init);
  // These overloads intentionally execute on the default stream.
  stream.sync();
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_scan_exclusive_sum_by_key_two_phase(
      d_keys.data(), d_in.data(), d_exclusive_sum.data(), num_items, key_group_equal{}, nullptr);
    device_scan_exclusive_scan_by_key_two_phase(
      d_keys.data(),
      d_in.data(),
      d_exclusive_scan.data(),
      cuda::std::multiplies<>{},
      2,
      num_items,
      key_group_equal{},
      nullptr);
    device_scan_inclusive_sum_by_key_two_phase(
      d_keys.data(), d_in.data(), d_inclusive_sum.data(), num_items, key_group_equal{}, nullptr);
    device_scan_inclusive_scan_by_key_two_phase(
      d_keys.data(),
      d_in.data(),
      d_inclusive_scan.data(),
      cuda::std::multiplies<>{},
      num_items,
      key_group_equal{},
      nullptr);
  }
  SECTION("literal 0")
  {
    device_scan_exclusive_sum_by_key_two_phase(
      d_keys.data(), d_in.data(), d_exclusive_sum.data(), num_items, key_group_equal{}, 0);
    device_scan_exclusive_scan_by_key_two_phase(
      d_keys.data(), d_in.data(), d_exclusive_scan.data(), cuda::std::multiplies<>{}, 2, num_items, key_group_equal{}, 0);
    device_scan_inclusive_sum_by_key_two_phase(
      d_keys.data(), d_in.data(), d_inclusive_sum.data(), num_items, key_group_equal{}, 0);
    device_scan_inclusive_scan_by_key_two_phase(
      d_keys.data(), d_in.data(), d_inclusive_scan.data(), cuda::std::multiplies<>{}, num_items, key_group_equal{}, 0);
  }
  SECTION("cudaStream_t{}")
  {
    device_scan_exclusive_sum_by_key_two_phase(
      d_keys.data(), d_in.data(), d_exclusive_sum.data(), num_items, key_group_equal{}, cudaStream_t{});
    device_scan_exclusive_scan_by_key_two_phase(
      d_keys.data(),
      d_in.data(),
      d_exclusive_scan.data(),
      cuda::std::multiplies<>{},
      2,
      num_items,
      key_group_equal{},
      cudaStream_t{});
    device_scan_inclusive_sum_by_key_two_phase(
      d_keys.data(), d_in.data(), d_inclusive_sum.data(), num_items, key_group_equal{}, cudaStream_t{});
    device_scan_inclusive_scan_by_key_two_phase(
      d_keys.data(),
      d_in.data(),
      d_inclusive_scan.data(),
      cuda::std::multiplies<>{},
      num_items,
      key_group_equal{},
      cudaStream_t{});
  }

  REQUIRE_THAT_QUIET(
    d_exclusive_sum,
    c2h::Equals(c2h::default_stream_ref(), c2h::make_host_buffer<cuda::std::int32_t>(stream, {0, 8, 0, 7, 12, 0, 0})));
  REQUIRE_THAT_QUIET(d_exclusive_scan,
                     c2h::Equals(c2h::default_stream_ref(),
                                 c2h::make_host_buffer<cuda::std::int32_t>(stream, {2, 16, 2, 14, 70, 2, 0})));
  REQUIRE_THAT_QUIET(d_inclusive_sum,
                     c2h::Equals(c2h::default_stream_ref(),
                                 c2h::make_host_buffer<cuda::std::int32_t>(stream, {8, 14, 7, 12, 15, 0, 9})));
  REQUIRE_THAT_QUIET(d_inclusive_scan,
                     c2h::Equals(c2h::default_stream_ref(),
                                 c2h::make_host_buffer<cuda::std::int32_t>(stream, {8, 48, 7, 35, 105, 0, 0})));
}

#endif // TEST_LAUNCH != 2

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test ScanByKeyPolicy properties", "[scan][by_key][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::ScanByKeyPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::ScanByKeyPolicy>);

  // aggregate init
  constexpr auto p1 = cub::ScanByKeyPolicy{
    cub::ScanByKeyAlgorithm::lookback,
    {256,
     11,
     cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
     cub::CacheLoadModifier::LOAD_DEFAULT,
     cub::BlockStoreAlgorithm::BLOCK_STORE_DIRECT,
     cub::BlockScanAlgorithm::BLOCK_SCAN_RAKING,
     cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::fixed_delay, 832, 1165}}};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::ScanByKeyPolicy{
    .algorithm = cub::ScanByKeyAlgorithm::lookback,
    .lookback  = cub::ScanByKeyLookbackPolicy{
      .threads_per_block = 256,
      .items_per_thread  = 11,
      .load_algorithm    = cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
      .load_modifier     = cub::CacheLoadModifier::LOAD_DEFAULT,
      .store_algorithm   = cub::BlockStoreAlgorithm::BLOCK_STORE_DIRECT,
      .scan_algorithm    = cub::BlockScanAlgorithm::BLOCK_SCAN_RAKING,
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
          == "ScanByKeyPolicy { .algorithm = ScanByKeyAlgorithm::lookback"
             ", .lookback = ScanByKeyLookbackPolicy { .threads_per_block = 256, .items_per_thread = 11"
             ", .load_algorithm = BLOCK_LOAD_DIRECT, .load_modifier = LOAD_DEFAULT"
             ", .store_algorithm = BLOCK_STORE_DIRECT, .scan_algorithm = BLOCK_SCAN_RAKING"
             ", .lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
             ", .delay = 832, .l2_write_latency = 1165 } } }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
