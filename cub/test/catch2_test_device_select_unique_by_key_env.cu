// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_load.cuh> // IWYU pragma: keep
#include <cub/block/block_scan.cuh> // IWYU pragma: keep
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_select.cuh>
#include <cub/device/dispatch/tuning/common.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/tuning/tuning_unique_by_key.cuh> // IWYU pragma: keep
#include <cub/thread/thread_load.cuh> // IWYU pragma: keep
#include <cub/util_device.cuh> // IWYU pragma: keep

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/devices> // IWYU pragma: keep
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/iterator> // IWYU pragma: keep
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/type_traits> // IWYU pragma: keep
#include <cuda/stream>

#include <algorithm> // IWYU pragma: keep
#include <cstddef>
#include <cstdint> // IWYU pragma: keep
#include <sstream> // IWYU pragma: keep

#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_device_select_common.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "catch2_test_unique_by_key.cuh"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSelect::UniqueByKey, device_select_unique_by_key);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

#if TEST_LAUNCH == 0
#  include <cuda/__functional/call_or.h>

#  include <c2h/buffer_generators.cuh>
#  include <c2h/custom_type.h>

using block_size_check_t = block_size_extracting_op<cuda::std::equal_to<>>;

template <class T>
inline T to_bound(const unsigned long long bound)
{
  return static_cast<T>(bound);
}

template <>
inline ulonglong2 to_bound(const unsigned long long bound)
{
  return {bound, bound};
}

_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG
template <>
inline ulonglong4 to_bound(const unsigned long long bound)
{
  return {bound, bound, bound, bound};
}
_CCCL_SUPPRESS_DEPRECATED_POP

#  if _CCCL_CTK_AT_LEAST(13, 0)
template <>
inline ulonglong4_16a to_bound(const unsigned long long bound)
{
  return {bound, bound, bound, bound};
}
#  endif // _CCCL_CTK_AT_LEAST(13, 0)

template <>
inline long2 to_bound(const unsigned long long bound)
{
  return {static_cast<long>(bound), static_cast<long>(bound)};
}

template <>
inline c2h::custom_type_t<c2h::equal_comparable_t> to_bound(const unsigned long long bound)
{
  c2h::custom_type_t<c2h::equal_comparable_t> val;
  val.key = bound;
  val.val = bound;
  return val;
}
template <typename T>
struct custom_equality_op
{
  T div_val;
  __host__ __device__ __forceinline__ bool operator()(const T& lhs, const T& rhs) const
  {
    return (lhs / div_val) == (rhs / div_val);
  }
};

CUB_TEST("DeviceSelect::UniqueByKey works with user provided memory and environment",
         "[device][select_unique_by_key]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type     = int;
  using val_type = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto keys_out       = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto vals_out       = c2h::make_device_buffer<val_type>(stream, num_items, cuda::no_init);
  auto keys           = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& keys_in = keys.d_items;
  auto values         = c2h::gen_buffers<val_type>(stream, C2H_SEED(1), num_items);
  const auto& vals_in = values.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceSelect::UniqueByKey(
    static_cast<void*>(nullptr),
    expected_allocation_size,
    keys_in.data(),
    vals_in.data(),
    keys_out.data(),
    vals_out.data(),
    num_selected_out.data(),
    num_items);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  auto& reference_keys        = keys.h_items;
  auto& reference_vals        = values.h_items;
  const auto num_selected_std = compute_unique_by_key_reference(reference_keys, reference_vals);

  // Capture the reference count by value to avoid a GCC 7 ICE in this generic lambda.
  auto test_unique_by_key = [&, num_selected_std](const auto& env) {
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    size_t num_bytes         = 0;
    error                    = cub::DeviceSelect::UniqueByKey(
      static_cast<void*>(nullptr),
      num_bytes,
      keys_in.data(),
      vals_in.data(),
      keys_out.data(),
      vals_out.data(),
      num_selected_out.data(),
      num_items,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(expected_allocation_size == num_bytes);

    error = cub::DeviceSelect::UniqueByKey(
      temp_storage.data(),
      num_bytes,
      keys_in.data(),
      vals_in.data(),
      keys_out.data(),
      vals_out.data(),
      num_selected_out.data(),
      num_items,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(num_selected_std == static_cast<std::size_t>(c2h::read_single(launch_stream, num_selected_out)));
    require_unique_by_key_prefix(launch_stream, keys_out, reference_keys, num_selected_std);
    require_unique_by_key_prefix(launch_stream, vals_out, reference_vals, num_selected_std);
  };

  stream.sync();
  test_with_custom_streams(test_unique_by_key);
}

CUB_TEST("DeviceSelect::UniqueByKey works with user provided operator, memory and environment",
         "[device][select_unique_by_key]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type        = int;
  using custom_op_t = custom_equality_op<type>;
  using val_type    = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto keys_out       = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto vals_out       = c2h::make_device_buffer<val_type>(stream, num_items, cuda::no_init);
  auto keys           = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& keys_in = keys.d_items;
  auto values         = c2h::gen_buffers<val_type>(stream, C2H_SEED(1), num_items);
  const auto& vals_in = values.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  custom_op_t op{static_cast<type>(8)};

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceSelect::UniqueByKey(
    static_cast<void*>(nullptr),
    expected_allocation_size,
    keys_in.data(),
    vals_in.data(),
    keys_out.data(),
    vals_out.data(),
    num_selected_out.data(),
    num_items,
    op,
    stream);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  auto& reference_keys        = keys.h_items;
  auto& reference_vals        = values.h_items;
  const auto num_selected_std = compute_unique_by_key_reference(reference_keys, reference_vals, op);

  // Capture the reference count by value to avoid a GCC 7 ICE in this generic lambda.
  auto test_unique_by_key = [&, num_selected_std](const auto& env) {
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    size_t num_bytes         = 0;
    error                    = cub::DeviceSelect::UniqueByKey(
      static_cast<void*>(nullptr),
      num_bytes,
      keys_in.data(),
      vals_in.data(),
      keys_out.data(),
      vals_out.data(),
      num_selected_out.data(),
      num_items,
      op,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(expected_allocation_size == num_bytes);

    error = cub::DeviceSelect::UniqueByKey(
      temp_storage.data(),
      num_bytes,
      keys_in.data(),
      vals_in.data(),
      keys_out.data(),
      vals_out.data(),
      num_selected_out.data(),
      num_items,
      op,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    REQUIRE(num_selected_std == static_cast<std::size_t>(c2h::read_single(launch_stream, num_selected_out)));
    require_unique_by_key_prefix(launch_stream, keys_out, reference_keys, num_selected_std);
    require_unique_by_key_prefix(launch_stream, vals_out, reference_vals, num_selected_std);
  };

  stream.sync();
  test_with_custom_streams(test_unique_by_key);
}

CUB_TEST_CASE("Device select unique_by_key works with default environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto d_keys_in        = c2h::make_device_buffer<value_t>(stream, {0, 2, 2, 9, 5, 5, 5, 8});
  const auto d_values_in      = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto d_keys_out             = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_values_out           = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_num_selected         = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);

  stream.sync();
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::UniqueByKey(
      d_keys_in.data(), d_values_in.data(), d_keys_out.data(), d_values_out.data(), d_num_selected.data(), num_items));

  const auto expected_keys   = c2h::make_host_buffer<value_t>(stream, {0, 2, 9, 5, 8});
  const auto expected_values = c2h::make_host_buffer<value_t>(stream, {1, 2, 4, 5, 8});

  REQUIRE(
    static_cast<std::size_t>(c2h::read_single(c2h::default_stream_ref(), d_num_selected)) == expected_keys.size());

  require_unique_by_key_prefix(c2h::default_stream_ref(), d_keys_out, expected_keys, expected_keys.size());
  require_unique_by_key_prefix(c2h::default_stream_ref(), d_values_out, expected_values, expected_values.size());
}

CUB_TEST_CASE("Device select unique_by_key works with default environment and explicit env",
              "[select][device]",
              CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto d_keys_in        = c2h::make_device_buffer<value_t>(stream, {0, 2, 2, 9, 5, 5, 5, 8});
  const auto d_values_in      = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto d_keys_out             = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_values_out           = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_num_selected         = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  auto env = stdexec::env{};

  stream.sync();
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::UniqueByKey(
      d_keys_in.data(),
      d_values_in.data(),
      d_keys_out.data(),
      d_values_out.data(),
      d_num_selected.data(),
      num_items,
      env));

  const auto expected_keys   = c2h::make_host_buffer<value_t>(stream, {0, 2, 9, 5, 8});
  const auto expected_values = c2h::make_host_buffer<value_t>(stream, {1, 2, 4, 5, 8});

  REQUIRE(
    static_cast<std::size_t>(c2h::read_single(c2h::default_stream_ref(), d_num_selected)) == expected_keys.size());

  require_unique_by_key_prefix(c2h::default_stream_ref(), d_keys_out, expected_keys, expected_keys.size());
  require_unique_by_key_prefix(c2h::default_stream_ref(), d_values_out, expected_values, expected_values.size());
}

CUB_TEST_CASE("Device select unique_by_key default tuning chooses target block size", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using num_items_t = int;
  using key_t       = int;
  using value_t     = int;

  using selector_t = cub::detail::unique_by_key::policy_selector_from_types<key_t, value_t>;

  cuda::compute_capability cc{};
  REQUIRE(cudaSuccess == cub::detail::ptx_compute_cap(cc));

  const auto target_block_size = selector_t{}(cc).threads_per_block;

  const num_items_t num_items = 1;
  const auto d_keys_in        = c2h::make_device_buffer<key_t>(stream, {0});
  auto d_keys_out             = c2h::make_device_buffer<key_t>(stream, 1, cuda::no_init);
  auto d_values_out           = c2h::make_device_buffer<value_t>(stream, 1, cuda::no_init);
  auto d_num_selected         = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);
  auto d_block_size           = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  const block_size_check_t equality_op{d_block_size.data()};
  const auto d_values_in = cuda::constant_iterator(value_t{1});

  stream.sync();
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::UniqueByKey(
      d_keys_in.data(),
      d_values_in,
      d_keys_out.data(),
      d_values_out.data(),
      d_num_selected.data(),
      num_items,
      equality_op));

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), d_num_selected) == 1);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), d_keys_out) == key_t{0});
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), d_values_out) == value_t{1});
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), d_block_size) == static_cast<unsigned int>(target_block_size));
}

#endif // TEST_LAUNCH == 0

CUB_TEST("Device select unique_by_key uses environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  const auto d_keys_in        = c2h::make_device_buffer<value_t>(stream, {1, 1, 2, 2, 3, 3, 4, 4, 5, 5});
  const auto d_values_in      = c2h::make_device_buffer<value_t>(stream, {10, 11, 20, 21, 30, 31, 40, 41, 50, 51});
  auto d_keys_out             = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_values_out           = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_num_selected         = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::UniqueByKey(
      nullptr,
      expected_bytes_allocated,
      d_keys_in.data(),
      d_values_in.data(),
      d_keys_out.data(),
      d_values_out.data(),
      d_num_selected.data(),
      num_items,
      stream));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_select_unique_by_key(
    d_keys_in.data(),
    d_values_in.data(),
    d_keys_out.data(),
    d_values_out.data(),
    d_num_selected.data(),
    num_items,
    ::cuda::std::equal_to<>{},
    env);

  const auto expected_keys   = c2h::make_host_buffer<value_t>(stream, {1, 2, 3, 4, 5});
  const auto expected_values = c2h::make_host_buffer<value_t>(stream, {10, 20, 30, 40, 50});

  REQUIRE(static_cast<std::size_t>(c2h::read_single(stream, d_num_selected)) == expected_keys.size());

  require_unique_by_key_prefix(stream, d_keys_out, expected_keys, expected_keys.size());
  require_unique_by_key_prefix(stream, d_values_out, expected_values, expected_values.size());
}

CUB_TEST("Device select unique_by_key uses environment without equality_op", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  const auto d_keys_in        = c2h::make_device_buffer<value_t>(stream, {1, 1, 2, 2, 3, 3, 4, 4, 5, 5});
  const auto d_values_in      = c2h::make_device_buffer<value_t>(stream, {10, 11, 20, 21, 30, 31, 40, 41, 50, 51});
  auto d_keys_out             = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_values_out           = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_num_selected         = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::UniqueByKey(
      nullptr,
      expected_bytes_allocated,
      d_keys_in.data(),
      d_values_in.data(),
      d_keys_out.data(),
      d_values_out.data(),
      d_num_selected.data(),
      num_items,
      stream));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_select_unique_by_key(
    d_keys_in.data(), d_values_in.data(), d_keys_out.data(), d_values_out.data(), d_num_selected.data(), num_items, env);

  const auto expected_keys   = c2h::make_host_buffer<value_t>(stream, {1, 2, 3, 4, 5});
  const auto expected_values = c2h::make_host_buffer<value_t>(stream, {10, 20, 30, 40, 50});

  REQUIRE(static_cast<std::size_t>(c2h::read_single(stream, d_num_selected)) == expected_keys.size());

  require_unique_by_key_prefix(stream, d_keys_out, expected_keys, expected_keys.size());
  require_unique_by_key_prefix(stream, d_values_out, expected_values, expected_values.size());
}

CUB_TEST_CASE("Device select unique_by_key uses custom stream", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto d_keys_in        = c2h::make_device_buffer<value_t>(stream, {0, 2, 2, 9, 5, 5, 5, 8});
  const auto d_values_in      = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto d_keys_out             = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_values_out           = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_num_selected         = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::UniqueByKey(
      nullptr,
      expected_bytes_allocated,
      d_keys_in.data(),
      d_values_in.data(),
      d_keys_out.data(),
      d_values_out.data(),
      d_num_selected.data(),
      num_items,
      stream));

  auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{stream}};
  auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  device_select_unique_by_key(
    d_keys_in.data(),
    d_values_in.data(),
    d_keys_out.data(),
    d_values_out.data(),
    d_num_selected.data(),
    num_items,
    ::cuda::std::equal_to<>{},
    env);

  const auto expected_keys   = c2h::make_host_buffer<value_t>(stream, {0, 2, 9, 5, 8});
  const auto expected_values = c2h::make_host_buffer<value_t>(stream, {1, 2, 4, 5, 8});

  REQUIRE(static_cast<std::size_t>(c2h::read_single(stream, d_num_selected)) == expected_keys.size());

  require_unique_by_key_prefix(stream, d_keys_out, expected_keys, expected_keys.size());
  require_unique_by_key_prefix(stream, d_values_out, expected_values, expected_values.size());
}

#if TEST_LAUNCH != 1

template <unsigned int BlockThreads>
struct unique_by_key_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::UniqueByKeyPolicy
  {
    return {static_cast<int>(BlockThreads),
            10,
            cub::BLOCK_LOAD_DIRECT,
            cub::LOAD_DEFAULT,
            cub::BLOCK_SCAN_WARP_SCANS,
            cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::fixed_delay, 350, 450}};
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

CUB_TEST("DeviceSelect::UniqueByKey can be tuned", "[select][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto d_keys_in                     = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 2, 2, 3, 3});
  const auto d_values_in                   = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto d_keys_out                          = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto d_values_out                        = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto d_num_selected                      = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  using eq_op_t = block_size_extracting_op<cuda::std::equal_to<>>;
  const eq_op_t equality_op{d_block_size.data()};

  auto env = stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(unique_by_key_tuning<target_block_size>{})};

  device_select_unique_by_key(
    d_keys_in.data(),
    d_values_in.data(),
    d_keys_out.data(),
    d_values_out.data(),
    d_num_selected.data(),
    8,
    equality_op,
    env);
  REQUIRE(c2h::read_single(stream, d_num_selected) == 4);
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

template <unsigned int BlockThreads>
struct unique_by_key_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::UniqueByKeyPolicy policy) const
    -> cub::UniqueByKeyPolicy
  {
    policy.threads_per_block = static_cast<int>(BlockThreads);
    return policy;
  }
};

CUB_TEST("DeviceSelect::UniqueByKey tuning can be modified", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = 96; // must be different from any value we use in production
  const auto d_keys_in                     = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 2, 2, 3, 3});
  const auto d_values_in                   = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto d_keys_out                          = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto d_values_out                        = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto d_num_selected                      = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  using eq_op_t = block_size_extracting_op<cuda::std::equal_to<>>;
  const eq_op_t equality_op{d_block_size.data()};

  {
    device_select_unique_by_key(
      d_keys_in.data(),
      d_values_in.data(),
      d_keys_out.data(),
      d_values_out.data(),
      d_num_selected.data(),
      8,
      equality_op,
      stdexec::env{cuda::stream_ref{stream}});
    const unsigned int default_block_size = c2h::read_single(stream, d_block_size);
    REQUIRE(default_block_size != target_block_size);
    c2h::fill(stream, d_block_size, 0u);
  }

  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(unique_by_key_tuning_transform<target_block_size>{})};

  device_select_unique_by_key(
    d_keys_in.data(),
    d_values_in.data(),
    d_keys_out.data(),
    d_values_out.data(),
    d_num_selected.data(),
    8,
    equality_op,
    env);
  REQUIRE(c2h::read_single(stream, d_num_selected) == 4);
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

#  if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test UniqueByKeyPolicy properties", "[select_unique_by_key][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::UniqueByKeyPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::UniqueByKeyPolicy>);

  // aggregate init
  constexpr auto p1 = cub::UniqueByKeyPolicy{
    256,
    11,
    cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
    cub::CacheLoadModifier::LOAD_DEFAULT,
    cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS,
    cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::fixed_delay, 350, 450}};

#    if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::UniqueByKeyPolicy{
    .threads_per_block = 256,
    .items_per_thread  = 11,
    .load_algorithm    = cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
    .load_modifier     = cub::CacheLoadModifier::LOAD_DEFAULT,
    .scan_algorithm    = cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS,
    .lookback_delay    = cub::LookbackDelayPolicy{
      .kind = cub::LookbackDelayAlgorithm::fixed_delay, .delay = 350, .l2_write_latency = 450}};
#    else // _CCCL_STD_VER >= 2020
  constexpr auto p2 = p1;
#    endif // _CCCL_STD_VER >= 2020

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
          == "UniqueByKeyPolicy { .threads_per_block = 256, .items_per_thread = 11"
             ", .load_algorithm = BLOCK_LOAD_DIRECT, .load_modifier = LOAD_DEFAULT"
             ", .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
             ", .lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
             ", .delay = 350, .l2_write_latency = 450 } }");
}
#  endif // _CCCL_COMPILER(GCC, >=, 8)

#endif // TEST_LAUNCH != 1
