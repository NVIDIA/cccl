// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_topk.cuh>
#include <cub/device/dispatch/tuning/tuning_topk.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>
#include <thrust/sort.h> // IWYU pragma: keep

#include <cuda/devices>
#include <cuda/execution.determinism.h>
#include <cuda/execution.output_ordering.h>
#include <cuda/execution.require.h>
#include <cuda/execution.tune.h>
#include <cuda/iterator>
#include <cuda/std/concepts>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/type_traits>

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <sstream> // IWYU pragma: keep

#include "block_size_extracting_helpers.h"
#include "catch2_test_launch_helper.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/vector_generators.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceTopK::MaxKeys, device_topk_max_keys);

// %PARAM% TEST_LAUNCH lid 0:2

#include "cub_test_macros.h"

// TODO(bgruber): the tests below should be refactored to call an env-overload that uses a memory resource to allocate
// temporary storage

namespace stdexec = cuda::std::execution;

auto topk_requirements()
{
  return cuda::execution::require(
    cuda::execution::determinism::not_guaranteed, cuda::execution::output_ordering::unsorted);
}

template <unsigned int ThreadsPerBlock>
struct topk_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability /*cc*/) const
    -> cub::detail::topk::topk_policy
  {
    return {ThreadsPerBlock, 1, cub::BLOCK_LOAD_DIRECT, cub::BLOCK_SCAN_WARP_SCANS, 8};
  }
};

template <unsigned int ThreadsPerBlock>
struct topk_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto
  operator()(cuda::compute_capability /*cc*/, cub::detail::topk::topk_policy policy) const
    -> cub::detail::topk::topk_policy
  {
    policy.threads_per_block = ThreadsPerBlock;
    return policy;
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

#if TEST_LAUNCH != 1

CUB_TEST("DeviceTopK::MaxKeys can be tuned", "[topk][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size{0};

  const block_size_extracting_constant_iterator input(42, thrust::raw_pointer_cast(d_block_size.data()));
  c2h::device_vector<int> d_keys_out(3);

  const auto env = stdexec::env{topk_requirements(), cuda::execution::tune(topk_tuning<target_block_size>{})};

  size_t temp_size{};
  REQUIRE(cudaSuccess
          == cub::DeviceTopK::MaxKeys(
            nullptr, temp_size, input, d_keys_out.begin(), /* elements */ 1024, d_keys_out.size(), env));

  c2h::device_vector<char> temp(temp_size, thrust::no_init);
  REQUIRE(
    cudaSuccess
    == cub::DeviceTopK::MaxKeys(
      thrust::raw_pointer_cast(temp.data()),
      temp_size,
      input,
      d_keys_out.begin(),
      /* elements */ 1024,
      d_keys_out.size(),
      env));
  REQUIRE(d_block_size[0] == target_block_size);
}

template <typename Env>
void max_keys_observing_block_size(Env env, c2h::device_vector<unsigned int>& d_block_size)
{
  const block_size_extracting_constant_iterator input(42, thrust::raw_pointer_cast(d_block_size.data()));
  c2h::device_vector<int> d_keys_out(3, thrust::no_init);

  device_topk_max_keys(input, d_keys_out.begin(), /* elements */ 1024, d_keys_out.size(), env);
}

CUB_TEST("DeviceTopK::MaxKeys tuning can be modified", "[topk][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  c2h::device_vector<unsigned int> d_block_size{0};

  // the default tuning must not already use the target block size, otherwise the test passes vacuously
  {
    max_keys_observing_block_size(stdexec::env{topk_requirements()}, d_block_size);
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  max_keys_observing_block_size(
    stdexec::env{topk_requirements(), cuda::execution::tune(topk_tuning_transform<target_block_size>{})}, d_block_size);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceTopK::MinKeys can be tuned", "[topk][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size{0};

  const block_size_extracting_constant_iterator input(42, thrust::raw_pointer_cast(d_block_size.data()));
  c2h::device_vector<int> d_keys_out(3);

  const auto env = stdexec::env{topk_requirements(), cuda::execution::tune(topk_tuning<target_block_size>{})};

  size_t temp_size{};
  REQUIRE(cudaSuccess
          == cub::DeviceTopK::MinKeys(
            nullptr, temp_size, input, d_keys_out.begin(), /* elements */ 1024, d_keys_out.size(), env));

  c2h::device_vector<char> temp(temp_size, thrust::no_init);
  REQUIRE(
    cudaSuccess
    == cub::DeviceTopK::MinKeys(
      thrust::raw_pointer_cast(temp.data()),
      temp_size,
      input,
      d_keys_out.begin(),
      /* elements */ 1024,
      d_keys_out.size(),
      env));
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceTopK::MaxPairs can be tuned", "[topk][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size{0};

  const block_size_extracting_constant_iterator input(42, thrust::raw_pointer_cast(d_block_size.data()));
  const auto values_in = cuda::make_counting_iterator<int>(0);
  c2h::device_vector<int> d_keys_out(3);
  c2h::device_vector<int> d_values_out(3);

  const auto env = stdexec::env{topk_requirements(), cuda::execution::tune(topk_tuning<target_block_size>{})};

  size_t temp_size{};
  REQUIRE(cudaSuccess
          == cub::DeviceTopK::MaxPairs(
            nullptr, temp_size, input, d_keys_out.begin(), values_in, d_values_out.begin(), 1024, 3, env));

  c2h::device_vector<char> temp(temp_size, thrust::no_init);
  REQUIRE(
    cudaSuccess
    == cub::DeviceTopK::MaxPairs(
      thrust::raw_pointer_cast(temp.data()),
      temp_size,
      input,
      d_keys_out.begin(),
      values_in,
      d_values_out.begin(),
      1024,
      3,
      env));
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceTopK::MinPairs can be tuned", "[topk][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size{0};

  const block_size_extracting_constant_iterator input(42, thrust::raw_pointer_cast(d_block_size.data()));
  const auto values_in = cuda::make_counting_iterator<int>(0);
  c2h::device_vector<int> d_keys_out(3);
  c2h::device_vector<int> d_values_out(3);

  const auto env = stdexec::env{topk_requirements(), cuda::execution::tune(topk_tuning<target_block_size>{})};

  size_t temp_size{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceTopK::MinPairs(
      nullptr,
      temp_size,
      input,
      d_keys_out.begin(),
      values_in,
      d_values_out.begin(),
      /* elements */ 1024,
      d_keys_out.size(),
      env));

  c2h::device_vector<char> temp(temp_size, thrust::no_init);
  REQUIRE(
    cudaSuccess
    == cub::DeviceTopK::MinPairs(
      thrust::raw_pointer_cast(temp.data()),
      temp_size,
      input,
      d_keys_out.begin(),
      values_in,
      d_values_out.begin(),
      1024,
      3,
      env));
  REQUIRE(d_block_size[0] == target_block_size);
}

namespace
{
c2h::host_vector<int> sorted_top_k(const c2h::host_vector<int>& h_in, int k, bool largest)
{
  auto sorted = h_in;
  if (largest)
  {
    std::partial_sort(sorted.begin(), sorted.begin() + k, sorted.end(), cuda::std::greater<int>{});
  }
  else
  {
    std::partial_sort(sorted.begin(), sorted.begin() + k, sorted.end());
  }
  sorted.resize(static_cast<size_t>(k));
  return sorted;
}
} // namespace

CUB_TEST("DeviceTopK::MaxKeys env-alloc returns correct top K", "[topk][env]", CUB_SMALL)
{
  const int num_items = 256;
  c2h::device_vector<int> d_in(num_items);
  c2h::gen(C2H_SEED(1), d_in);
  const c2h::host_vector<int> h_in = d_in;
  c2h::device_vector<int> d_out_k  = c2h::device_vector<int>(8);

  const auto env = topk_requirements();
  REQUIRE(cudaSuccess == cub::DeviceTopK::MaxKeys(d_in.begin(), d_out_k.begin(), num_items, 8, env));

  c2h::host_vector<int> h_out = d_out_k;
  std::sort(h_out.begin(), h_out.end(), cuda::std::greater<int>{});

  const auto expected = sorted_top_k(h_in, 8, /*largest*/ true);
  REQUIRE(h_out == expected);
}

CUB_TEST("DeviceTopK::MinKeys env-alloc returns correct bottom K", "[topk][env]", CUB_SMALL)
{
  const int num_items = 256;
  c2h::device_vector<int> d_in(num_items);
  c2h::gen(C2H_SEED(1), d_in);
  const c2h::host_vector<int> h_in = d_in;
  c2h::device_vector<int> d_out_k  = c2h::device_vector<int>(8);

  const auto env = topk_requirements();
  REQUIRE(cudaSuccess == cub::DeviceTopK::MinKeys(d_in.begin(), d_out_k.begin(), num_items, 8, env));

  c2h::host_vector<int> h_out = d_out_k;
  std::sort(h_out.begin(), h_out.end());

  const auto expected = sorted_top_k(h_in, 8, /*largest*/ false);
  REQUIRE(h_out == expected);
}

CUB_TEST("DeviceTopK::MaxPairs env-alloc returns correct top K", "[topk][env]", CUB_SMALL)
{
  const int num_items = 256;
  c2h::device_vector<int> d_keys_in(num_items);
  c2h::gen(C2H_SEED(1), d_keys_in);
  c2h::host_vector<int> h_keys_in = d_keys_in;
  c2h::host_vector<int> h_values_in(num_items);
  std::iota(h_values_in.begin(), h_values_in.end(), 0);
  c2h::device_vector<int> d_values_in  = h_values_in;
  c2h::device_vector<int> d_keys_out   = c2h::device_vector<int>(8);
  c2h::device_vector<int> d_values_out = c2h::device_vector<int>(8);

  const auto env = topk_requirements();
  REQUIRE(cudaSuccess
          == cub::DeviceTopK::MaxPairs(
            d_keys_in.begin(), d_keys_out.begin(), d_values_in.begin(), d_values_out.begin(), num_items, 8, env));

  c2h::host_vector<int> h_keys_out   = d_keys_out;
  c2h::host_vector<int> h_values_out = d_values_out;

  // Verify pair association: each returned value indexes back to the corresponding key
  // (recall h_values_in[i] = i, so value-out is the original input position of the key-out)
  for (size_t i = 0; i < h_keys_out.size(); ++i)
  {
    REQUIRE(h_values_out[i] >= 0);
    REQUIRE(h_values_out[i] < num_items);
    REQUIRE(h_keys_out[i] == h_keys_in[h_values_out[i]]);
  }

  std::sort(h_keys_out.begin(), h_keys_out.end(), cuda::std::greater<int>{});

  const auto expected = sorted_top_k(h_keys_in, 8, /*largest*/ true);
  REQUIRE(h_keys_out == expected);
}

CUB_TEST("DeviceTopK::MinPairs env-alloc returns correct bottom K", "[topk][env]", CUB_SMALL)
{
  const int num_items = 256;
  c2h::device_vector<int> d_keys_in(num_items);
  c2h::gen(C2H_SEED(1), d_keys_in);
  c2h::host_vector<int> h_keys_in = d_keys_in;
  c2h::host_vector<int> h_values_in(num_items);
  std::iota(h_values_in.begin(), h_values_in.end(), 0);
  c2h::device_vector<int> d_values_in  = h_values_in;
  c2h::device_vector<int> d_keys_out   = c2h::device_vector<int>(8);
  c2h::device_vector<int> d_values_out = c2h::device_vector<int>(8);

  const auto env = topk_requirements();
  REQUIRE(cudaSuccess
          == cub::DeviceTopK::MinPairs(
            d_keys_in.begin(), d_keys_out.begin(), d_values_in.begin(), d_values_out.begin(), num_items, 8, env));

  c2h::host_vector<int> h_keys_out   = d_keys_out;
  c2h::host_vector<int> h_values_out = d_values_out;

  // Verify pair association: each returned value indexes back to the corresponding key
  // (recall h_values_in[i] = i, so value-out is the original input position of the key-out)
  for (size_t i = 0; i < h_keys_out.size(); ++i)
  {
    REQUIRE(h_values_out[i] >= 0);
    REQUIRE(h_values_out[i] < num_items);
    REQUIRE(h_keys_out[i] == h_keys_in[h_values_out[i]]);
  }

  std::sort(h_keys_out.begin(), h_keys_out.end());

  const auto expected = sorted_top_k(h_keys_in, 8, /*largest*/ false);
  REQUIRE(h_keys_out == expected);
}

CUB_TEST("DeviceTopK::MaxKeys env-alloc handles K equal to num_items", "[topk][env]", CUB_SMALL)
{
  c2h::device_vector<int> d_in{5, 2, 9, 1, 7};
  c2h::device_vector<int> d_out(d_in.size());

  const auto env = topk_requirements();
  REQUIRE(cudaSuccess == cub::DeviceTopK::MaxKeys(d_in.begin(), d_out.begin(), 5, 5, env));

  c2h::host_vector<int> h_out = d_out;
  std::sort(h_out.begin(), h_out.end(), cuda::std::greater<int>{});
  const c2h::host_vector<int> expected{9, 7, 5, 2, 1};
  REQUIRE(h_out == expected);
}

#endif // TEST_LAUNCH != 1

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test topk_policy properties", "[topk][device]", CUB_SMALL)
{
  using cub::detail::topk::topk_policy;

  STATIC_REQUIRE(::cuda::std::semiregular<topk_policy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<topk_policy>);

  // aggregate init
  constexpr auto p1 = topk_policy{
    256, 4, cub::BlockLoadAlgorithm::BLOCK_LOAD_WARP_TRANSPOSE, cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS, 8};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = topk_policy{
    .threads_per_block = 256,
    .items_per_thread  = 4,
    .load_algorithm    = cub::BlockLoadAlgorithm::BLOCK_LOAD_WARP_TRANSPOSE,
    .scan_algorithm    = cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS,
    .bits_per_pass     = 8};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2 = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  auto to_string = [](const auto& p) {
    std::ostringstream os;
    os << p;
    return os.str();
  };
  REQUIRE(
    to_string(p1)
    == "topk_policy { .threads_per_block = 256, .items_per_thread = 4, .load_algorithm = BLOCK_LOAD_WARP_TRANSPOSE"
       ", .scan_algorithm = BLOCK_SCAN_WARP_SCANS, .bits_per_pass = 8 }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
