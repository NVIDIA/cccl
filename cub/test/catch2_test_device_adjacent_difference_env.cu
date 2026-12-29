// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_load.cuh> // IWYU pragma: keep
#include <cub/block/block_store.cuh> // IWYU pragma: keep
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_adjacent_difference.cuh>
#include <cub/device/dispatch/tuning/tuning_adjacent_difference.cuh> // IWYU pragma: keep
#include <cub/thread/thread_load.cuh> // IWYU pragma: keep

#include <thrust/device_vector.h>
#include <thrust/memory.h> // IWYU pragma: keep

#include <cuda/__cccl_config>
#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/type_traits>

#include <cstddef>
#include <sstream> // IWYU pragma: keep

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include <c2h/catch2_test_helper.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceAdjacentDifference::SubtractLeftCopy,
                           device_adjacent_difference_subtract_left_copy);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceAdjacentDifference::SubtractLeft, device_adjacent_difference_subtract_left);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceAdjacentDifference::SubtractRightCopy,
                           device_adjacent_difference_subtract_right_copy);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceAdjacentDifference::SubtractRight, device_adjacent_difference_subtract_right);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

#if TEST_LAUNCH == 0

CUB_TEST_CASE("Device adjacent difference subtract left copy works with default environment",
              "[adjacent_difference][device]",
              CUB_SMALL)
{
  auto input  = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};
  auto output = c2h::device_vector<int>(8);

  REQUIRE(cudaSuccess
          == cub::DeviceAdjacentDifference::SubtractLeftCopy(
            input.begin(), output.begin(), input.size(), cuda::std::minus{}));

  const c2h::device_vector<int> expected{1, 1, -1, 1, -1, 1, -1, 1};
  REQUIRE(output == expected);
}

CUB_TEST_CASE("Device adjacent difference subtract left works with default environment",
              "[adjacent_difference][device]",
              CUB_SMALL)
{
  auto data = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};

  REQUIRE(cudaSuccess == cub::DeviceAdjacentDifference::SubtractLeft(data.begin(), data.size(), cuda::std::minus{}));

  const c2h::device_vector<int> expected{1, 1, -1, 1, -1, 1, -1, 1};
  REQUIRE(data == expected);
}

CUB_TEST_CASE("Device adjacent difference subtract right copy works with default environment",
              "[adjacent_difference][device]",
              CUB_SMALL)
{
  auto input  = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};
  auto output = c2h::device_vector<int>(8);

  REQUIRE(cudaSuccess
          == cub::DeviceAdjacentDifference::SubtractRightCopy(
            input.begin(), output.begin(), input.size(), cuda::std::minus{}));

  const c2h::device_vector<int> expected{-1, 1, -1, 1, -1, 1, -1, 2};
  REQUIRE(output == expected);
}

CUB_TEST_CASE("Device adjacent difference subtract right works with default environment",
              "[adjacent_difference][device]",
              CUB_SMALL)
{
  auto data = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};

  REQUIRE(cudaSuccess == cub::DeviceAdjacentDifference::SubtractRight(data.begin(), data.size(), cuda::std::minus{}));

  const c2h::device_vector<int> expected{-1, 1, -1, 1, -1, 1, -1, 2};
  REQUIRE(data == expected);
}

#endif

CUB_TEST("Device adjacent difference subtract left copy uses environment", "[adjacent_difference][device]", CUB_SMALL)
{
  auto input  = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};
  auto output = c2h::device_vector<int>(8);

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceAdjacentDifference::SubtractLeftCopy(
            nullptr, expected_bytes_allocated, input.begin(), output.begin(), input.size(), cuda::std::minus{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_adjacent_difference_subtract_left_copy(input.begin(), output.begin(), input.size(), cuda::std::minus{}, env);

  const c2h::device_vector<int> expected{1, 1, -1, 1, -1, 1, -1, 1};
  REQUIRE(output == expected);
}

CUB_TEST("Device adjacent difference subtract left uses environment", "[adjacent_difference][device]", CUB_SMALL)
{
  auto data = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceAdjacentDifference::SubtractLeft(
            nullptr, expected_bytes_allocated, data.begin(), data.size(), cuda::std::minus{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_adjacent_difference_subtract_left(data.begin(), data.size(), cuda::std::minus{}, env);

  const c2h::device_vector<int> expected{1, 1, -1, 1, -1, 1, -1, 1};
  REQUIRE(data == expected);
}

CUB_TEST("Device adjacent difference subtract right copy uses environment", "[adjacent_difference][device]", CUB_SMALL)
{
  auto input  = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};
  auto output = c2h::device_vector<int>(8);

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceAdjacentDifference::SubtractRightCopy(
            nullptr, expected_bytes_allocated, input.begin(), output.begin(), input.size(), cuda::std::minus{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_adjacent_difference_subtract_right_copy(input.begin(), output.begin(), input.size(), cuda::std::minus{}, env);

  const c2h::device_vector<int> expected{-1, 1, -1, 1, -1, 1, -1, 2};
  REQUIRE(output == expected);
}

CUB_TEST("Device adjacent difference subtract right uses environment", "[adjacent_difference][device]", CUB_SMALL)
{
  auto data = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceAdjacentDifference::SubtractRight(
            nullptr, expected_bytes_allocated, data.begin(), data.size(), cuda::std::minus{}));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_adjacent_difference_subtract_right(data.begin(), data.size(), cuda::std::minus{}, env);

  const c2h::device_vector<int> expected{-1, 1, -1, 1, -1, 1, -1, 2};
  REQUIRE(data == expected);
}

#if TEST_LAUNCH != 1

using block_size_extracting_minus_t = block_size_extracting_op<cuda::std::minus<>>;

template <int ThreadsPerBlock>
struct adj_diff_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::AdjacentDifferencePolicy
  {
    return {ThreadsPerBlock, 1, cub::BLOCK_LOAD_DIRECT, cub::LOAD_DEFAULT, cub::BLOCK_STORE_DIRECT};
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

CUB_TEST(
  "DeviceAdjacentDifference::SubtractLeftCopy can be tuned", "[adjacent_difference][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto input                               = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};
  auto output                              = c2h::device_vector<int>(8);
  auto d_block_size                        = c2h::device_vector<unsigned int>{0};
  const auto op  = block_size_extracting_minus_t{thrust::raw_pointer_cast(d_block_size.data())};
  const auto env = cuda::execution::tune(adj_diff_tuning<target_block_size>{});

  device_adjacent_difference_subtract_left_copy(input.begin(), output.begin(), input.size(), op, env);

  const c2h::device_vector<int> expected{1, 1, -1, 1, -1, 1, -1, 1};
  REQUIRE(output == expected);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceAdjacentDifference::SubtractLeft can be tuned", "[adjacent_difference][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto data                                = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};
  auto d_block_size                        = c2h::device_vector<unsigned int>{0};
  const auto op  = block_size_extracting_minus_t{thrust::raw_pointer_cast(d_block_size.data())};
  const auto env = cuda::execution::tune(adj_diff_tuning<target_block_size>{});

  device_adjacent_difference_subtract_left(data.begin(), data.size(), op, env);

  const c2h::device_vector<int> expected{1, 1, -1, 1, -1, 1, -1, 1};
  REQUIRE(data == expected);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST(
  "DeviceAdjacentDifference::SubtractRightCopy can be tuned", "[adjacent_difference][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto input                               = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};
  auto output                              = c2h::device_vector<int>(8);
  auto d_block_size                        = c2h::device_vector<unsigned int>{0};
  const auto op  = block_size_extracting_minus_t{thrust::raw_pointer_cast(d_block_size.data())};
  const auto env = cuda::execution::tune(adj_diff_tuning<target_block_size>{});

  device_adjacent_difference_subtract_right_copy(input.begin(), output.begin(), input.size(), op, env);

  const c2h::device_vector<int> expected{-1, 1, -1, 1, -1, 1, -1, 2};
  REQUIRE(output == expected);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceAdjacentDifference::SubtractRight can be tuned", "[adjacent_difference][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto data                                = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};
  auto d_block_size                        = c2h::device_vector<unsigned int>{0};
  const auto op  = block_size_extracting_minus_t{thrust::raw_pointer_cast(d_block_size.data())};
  const auto env = cuda::execution::tune(adj_diff_tuning<target_block_size>{});

  device_adjacent_difference_subtract_right(data.begin(), data.size(), op, env);

  const c2h::device_vector<int> expected{-1, 1, -1, 1, -1, 1, -1, 2};
  REQUIRE(data == expected);
  REQUIRE(d_block_size[0] == target_block_size);
}

template <int ThreadsPerBlock>
struct adj_diff_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::AdjacentDifferencePolicy policy) const
    -> cub::AdjacentDifferencePolicy
  {
    policy.threads_per_block = ThreadsPerBlock;
    return policy;
  }
};

CUB_TEST("DeviceAdjacentDifference::SubtractRight tuning can be modified", "[adjacent_difference][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  auto data                                = c2h::device_vector<int>{1, 2, 1, 2, 1, 2, 1, 2};
  auto d_block_size                        = c2h::device_vector<unsigned int>{0};
  const auto op = block_size_extracting_minus_t{thrust::raw_pointer_cast(d_block_size.data())};
  {
    auto data_default = data;
    device_adjacent_difference_subtract_right(data_default.begin(), data_default.size(), op, stdexec::env{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  const auto env = cuda::execution::tune(adj_diff_tuning_transform<target_block_size>{});

  device_adjacent_difference_subtract_right(data.begin(), data.size(), op, env);

  const c2h::device_vector<int> expected{-1, 1, -1, 1, -1, 1, -1, 2};
  REQUIRE(data == expected);
  REQUIRE(d_block_size[0] == target_block_size);
}

#endif // TEST_LAUNCH != 1

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test AdjacentDifferencePolicy properties", "[adjacent_difference][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::AdjacentDifferencePolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::AdjacentDifferencePolicy>);

  // aggregate init
  constexpr auto p1 = cub::AdjacentDifferencePolicy{
    128,
    7,
    cub::BlockLoadAlgorithm::BLOCK_LOAD_WARP_TRANSPOSE,
    cub::CacheLoadModifier::LOAD_LDG,
    cub::BlockStoreAlgorithm::BLOCK_STORE_WARP_TRANSPOSE};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::AdjacentDifferencePolicy{
    .threads_per_block = 128,
    .items_per_thread  = 7,
    .load_algorithm    = cub::BlockLoadAlgorithm::BLOCK_LOAD_WARP_TRANSPOSE,
    .load_modifier     = cub::CacheLoadModifier::LOAD_LDG,
    .store_algorithm   = cub::BlockStoreAlgorithm::BLOCK_STORE_WARP_TRANSPOSE};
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
          == "AdjacentDifferencePolicy { .threads_per_block = 128, .items_per_thread = 7"
             ", .load_algorithm = BLOCK_LOAD_WARP_TRANSPOSE, .load_modifier = LOAD_LDG"
             ", .store_algorithm = BLOCK_STORE_WARP_TRANSPOSE }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
