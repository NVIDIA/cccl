// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/detail/null_type.cuh>
#include <cub/util_arch.cuh>
#include <cub/warp/warp_bitonic_topk.cuh>

#include <thrust/iterator/zip_iterator.h>
#include <thrust/memory.h>

#include <cuda/cmath>
#include <cuda/std/algorithm>
#include <cuda/std/span>
#include <cuda/std/type_traits>

#include <algorithm>
#include <cstdint>

#include <cuda_runtime_api.h>

#include "catch2_test_warp_bitonic_common.cuh"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/custom_type.h>
#include <c2h/vector.h>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

// %PARAM% LWT lwt 1:4:32

using cub::detail::warp_threads;

// Kernel to dispatch to the appropriate array-based WarpBitonicTopK member function.
// valid_items_per_warp is for testing different valid_items per logical warp. If it's nullptr, every logical warp uses
// num_items valid items. A logical warp with fewer than k valid items selects all of them.
template <int MaxK, int LogicalWarpThreads, int ItemsPerThread, int TotalWarps, typename KeyT, typename ValueT, typename ActionT>
__global__ void array_kernel(
  KeyT* keys_in,
  KeyT* keys_out,
  ValueT* values_in,
  ValueT* values_out,
  int k,
  int num_items,
  const int* valid_items_per_warp,
  ActionT action)
{
  using warp_topk_t        = cub::detail::WarpBitonicTopK<KeyT, MaxK, LogicalWarpThreads, ValueT>;
  constexpr bool keys_only = cuda::std::is_same_v<ValueT, cub::NullType>;

  // Get linear thread and warp index
  const int tid     = static_cast<int>(threadIdx.x);
  const int warp_id = tid / LogicalWarpThreads;
  const int lane    = tid % LogicalWarpThreads;

  // Test case of skipping some logical warps within an architectural warp
  if (warp_id >= TotalWarps)
  {
    return;
  }

  const int valid_items = valid_items_per_warp ? valid_items_per_warp[warp_id] : num_items;
  const int warp_k      = cuda::std::min(k, valid_items);

  // Thread-local storage
  KeyT keys[ItemsPerThread];
  [[maybe_unused]] ValueT values[ItemsPerThread]; // NOLINT(misc-const-correctness)

  // Instantiate warp-scope algorithm
  __shared__ typename warp_topk_t::TempStorage temp_storage[TotalWarps];
  warp_topk_t warp_topk{temp_storage[warp_id]};

  // Load data
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    const int idx = (i * LogicalWarpThreads) + lane;
    if (idx < valid_items)
    {
      keys[i] = keys_in[(warp_id * num_items) + idx];
      if constexpr (!keys_only)
      {
        values[i] = values_in[(warp_id * num_items) + idx];
      }
    }
  }

  // Run bitonic top-k
  if constexpr (keys_only)
  {
    action(warp_topk, keys, warp_k, valid_items);
  }
  else
  {
    action(warp_topk, keys, values, warp_k, valid_items);
  }

  // Store data
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    const int idx = (i * LogicalWarpThreads) + lane;
    if (idx < warp_k)
    {
      keys_out[(k * warp_id) + idx] = keys[i];
      if constexpr (!keys_only)
      {
        values_out[(k * warp_id) + idx] = values[i];
      }
    }
  }
}

// -----------------------------------------------------------
// Dimensions being instantiated:
// {full,partial-oob,partial} x {keys, kv-pairs}
// extra tests for kv-pairs: custom type, different valid_items for logical warps
// -----------------------------------------------------------

/**
 * @brief Delegate wrapper for WarpBitonicTopK::TopK on keys-only
 */
struct topk_keys_full_t
{
  template <typename WarpTopKT, typename KeyT, int ItemsPerThread>
  __device__ void operator()(WarpTopKT& warp_topk, KeyT (&thread_data)[ItemsPerThread], int k, int /*valid_items*/) const
  {
    warp_topk.TopK(thread_data, CustomLess{}, k);
  }
};

/**
 * @brief Delegate wrapper for partial WarpBitonicTopK::TopK on keys-only with oob_default
 */
struct topk_keys_partial_oob_t
{
  template <typename WarpTopKT, typename KeyT, int ItemsPerThread>
  __device__ void operator()(WarpTopKT& warp_topk, KeyT (&thread_data)[ItemsPerThread], int k, int valid_items) const
  {
    warp_topk.TopK(thread_data, CustomLess{}, k, valid_items, CustomLess::get_oob_default<KeyT>());
  }
};

/**
 * @brief Delegate wrapper for partial WarpBitonicTopK::TopK on keys-only
 */
struct topk_keys_partial_t
{
  template <typename WarpTopKT, typename KeyT, int ItemsPerThread>
  __device__ void operator()(WarpTopKT& warp_topk, KeyT (&thread_data)[ItemsPerThread], int k, int valid_items) const
  {
    warp_topk.TopK(thread_data, CustomLess{}, k, valid_items);
  }
};

/**
 * @brief Delegate wrapper for WarpBitonicTopK::TopK on key-value pairs
 */
struct topk_pairs_full_t
{
  template <typename WarpTopKT, typename KeyT, typename ValueT, int ItemsPerThread>
  __device__ void operator()(
    WarpTopKT& warp_topk, KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int k, int /*valid_items*/)
    const
  {
    warp_topk.TopK(keys, values, CustomLess{}, k);
  }
};

/**
 * @brief Delegate wrapper for partial WarpBitonicTopK::TopK on key-value pairs with oob_default
 */
struct topk_pairs_partial_oob_t
{
  template <typename WarpTopKT, typename KeyT, typename ValueT, int ItemsPerThread>
  __device__ void operator()(
    WarpTopKT& warp_topk, KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int k, int valid_items) const
  {
    warp_topk.TopK(keys, values, CustomLess{}, k, valid_items, CustomLess::get_oob_default<KeyT>());
  }
};

/**
 * @brief Delegate wrapper for partial WarpBitonicTopK::TopK on key-value pairs
 */
struct topk_pairs_partial_t
{
  template <typename WarpTopKT, typename KeyT, typename ValueT, int ItemsPerThread>
  __device__ void operator()(
    WarpTopKT& warp_topk, KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int k, int valid_items) const
  {
    warp_topk.TopK(keys, values, CustomLess{}, k, valid_items);
  }
};

/**
 * @brief Dispatch helper function for keys
 */
template <int MaxK, int LogicalWarpThreads, int ItemsPerThread, int TotalWarps, typename KeyT, typename ActionT>
void warp_bitonic_topk(c2h::device_vector<KeyT>& in, c2h::device_vector<KeyT>& out, int k, int num_items, ActionT action)
{
  const auto kernel = array_kernel<MaxK, LogicalWarpThreads, ItemsPerThread, TotalWarps, KeyT, cub::NullType, ActionT>;

  // deliberately round up block dim to architectural warp size
  kernel<<<1, ::cuda::round_up(LogicalWarpThreads * TotalWarps, warp_threads)>>>(
    thrust::raw_pointer_cast(in.data()),
    thrust::raw_pointer_cast(out.data()),
    nullptr,
    nullptr,
    k,
    num_items,
    nullptr,
    action);

  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

/**
 * @brief Dispatch helper function for key-value pairs
 */
template <int MaxK, int LogicalWarpThreads, int ItemsPerThread, int TotalWarps, typename KeyT, typename ValueT, typename ActionT>
void warp_bitonic_topk(
  c2h::device_vector<KeyT>& keys_in,
  c2h::device_vector<KeyT>& keys_out,
  c2h::device_vector<ValueT>& values_in,
  c2h::device_vector<ValueT>& values_out,
  int k,
  int num_items,
  ActionT action,
  const int* valid_items_per_warp = nullptr)
{
  const auto kernel = array_kernel<MaxK, LogicalWarpThreads, ItemsPerThread, TotalWarps, KeyT, ValueT, ActionT>;

  // deliberately round up block dim to architectural warp size
  kernel<<<1, ::cuda::round_up(LogicalWarpThreads * TotalWarps, warp_threads)>>>(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    thrust::raw_pointer_cast(values_in.data()),
    thrust::raw_pointer_cast(values_out.data()),
    k,
    num_items,
    valid_items_per_warp,
    action);

  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

template <typename KeyT>
void verify_topk_result(
  const c2h::device_vector<KeyT>& d_keys_in, const c2h::device_vector<KeyT>& d_keys_out, int total_warps)
{
  c2h::host_vector<KeyT> keys_in        = d_keys_in;
  const c2h::host_vector<KeyT> keys_out = d_keys_out;

  const auto num_items = static_cast<int>(keys_in.size() / total_warps);
  const auto k         = static_cast<int>(keys_out.size() / total_warps);

  for (int warp_id = 0; warp_id < total_warps; ++warp_id)
  {
    const int in_offset  = warp_id * num_items;
    const int out_offset = warp_id * k;

    // The keys of the WarpBitonicTopK result are sorted, so check them using std::sort.
    std::sort(keys_in.begin() + in_offset, keys_in.begin() + in_offset + num_items);

    const cuda::std::span<const KeyT> expected(thrust::raw_pointer_cast(keys_in.data()) + in_offset, k);
    const cuda::std::span<const KeyT> actual(thrust::raw_pointer_cast(keys_out.data()) + out_offset, k);
    REQUIRE_THAT(actual, Catch::Matchers::RangeEquals(expected));
  }
}

template <typename KeyT, typename ValueT>
void verify_topk_result(
  const c2h::device_vector<KeyT>& d_keys_in,
  const c2h::device_vector<ValueT>& d_values_in,
  const c2h::device_vector<KeyT>& d_keys_out,
  const c2h::device_vector<ValueT>& d_values_out,
  int total_warps,
  const int* valid_items_per_warp = nullptr)
{
  c2h::host_vector<KeyT> keys_in      = d_keys_in;
  c2h::host_vector<ValueT> values_in  = d_values_in;
  c2h::host_vector<KeyT> keys_out     = d_keys_out;
  c2h::host_vector<ValueT> values_out = d_values_out;

  const auto num_items = static_cast<int>(keys_in.size() / total_warps);
  const auto k         = static_cast<int>(keys_out.size() / total_warps);

  for (int warp_id = 0; warp_id < total_warps; ++warp_id)
  {
    const int valid_items = valid_items_per_warp ? valid_items_per_warp[warp_id] : num_items;
    const int warp_k      = std::min(k, valid_items);
    const int in_offset   = warp_id * num_items;
    const int out_offset  = warp_id * k;

    const auto pair_in_begin = thrust::make_zip_iterator(keys_in.begin() + in_offset, values_in.begin() + in_offset);
    const auto pair_in_end   = pair_in_begin + valid_items;
    const auto pair_out_begin =
      thrust::make_zip_iterator(keys_out.begin() + out_offset, values_out.begin() + out_offset);
    const auto pair_out_end = pair_out_begin + warp_k;

    std::sort(pair_in_begin, pair_in_end);

    // The keys of the WarpBitonicTopK result are sorted, so check them are sorted before sorting the output pairs
    const cuda::std::span<const KeyT> expected(thrust::raw_pointer_cast(keys_in.data()) + in_offset, warp_k);
    const cuda::std::span<const KeyT> actual(thrust::raw_pointer_cast(keys_out.data()) + out_offset, warp_k);
    REQUIRE_THAT(actual, Catch::Matchers::RangeEquals(expected));

    // Top-k results are not unique when ties exist at the k-th key, so further check that each output (key, value) pair
    // appears in the input
    std::sort(pair_out_begin, pair_out_end);
    REQUIRE(std::includes(pair_in_begin, pair_in_end, pair_out_begin, pair_out_end));
  }
}

// List of key types to test, limited to representative types to avoid excessive recursion during tests instantiation
using key_types = c2h::type_list<std::uint8_t, float>;

// List of value types
using value_types = c2h::type_list<std::int32_t>;

using logical_warp_threads_list   = c2h::enum_type_list<int, LWT>;
using max_k_per_thread_list       = c2h::enum_type_list<int, 1, 2, 3>;
using extra_items_per_thread_list = c2h::enum_type_list<int, 0, 1, 2, 3, 4>;

template <typename TestType>
struct params_t
{
  using key_type = typename c2h::get<0, TestType>;

  static constexpr int logical_warp_threads = c2h::get<1, TestType>::value;
  static constexpr int max_k_per_thread     = c2h::get<2, TestType>::value;
  static constexpr int max_k                = logical_warp_threads * max_k_per_thread;
  static constexpr int items_per_thread     = max_k_per_thread + c2h::get<3, TestType>::value;
  // When the logical warp is smaller than the architectural warp, deliberately leaves the last architectural warp
  // partially occupied
  static constexpr int total_warps =
    (logical_warp_threads == warp_threads) ? 2 : ((2 * warp_threads / logical_warp_threads) - 1);
};

template <typename TestType, typename ActionT>
void test_topk_keys(int k, int num_items)
{
  using params                       = params_t<TestType>;
  using key_type                     = typename params::key_type;
  constexpr int logical_warp_threads = params::logical_warp_threads;
  constexpr int max_k                = params::max_k;
  constexpr int items_per_thread     = params::items_per_thread;
  constexpr int total_warps          = params::total_warps;

  // Prepare test data
  c2h::device_vector<key_type> d_keys_in(total_warps * num_items);
  c2h::device_vector<key_type> d_keys_out(total_warps * k);
  c2h::gen(C2H_SEED(1), d_keys_in);
  if constexpr (cuda::std::is_same_v<ActionT, topk_keys_partial_oob_t>)
  {
    clamp_keys_below(d_keys_in, CustomLess::get_oob_default<key_type>());
  }

  // Run test
  warp_bitonic_topk<max_k, logical_warp_threads, items_per_thread, total_warps>(
    d_keys_in, d_keys_out, k, num_items, ActionT{});

  // Verify results
  verify_topk_result(d_keys_in, d_keys_out, total_warps);
}

template <typename TestType, typename ActionT>
void test_topk_pairs(int k, int num_items)
{
  using params                       = params_t<TestType>;
  using key_type                     = typename params::key_type;
  using value_type                   = typename c2h::get<4, TestType>;
  constexpr int logical_warp_threads = params::logical_warp_threads;
  constexpr int max_k                = params::max_k;
  constexpr int items_per_thread     = params::items_per_thread;
  constexpr int total_warps          = params::total_warps;

  // Prepare test data
  c2h::device_vector<key_type> d_keys_in(total_warps * num_items);
  c2h::device_vector<value_type> d_values_in(total_warps * num_items);
  c2h::device_vector<key_type> d_keys_out(total_warps * k);
  c2h::device_vector<value_type> d_values_out(total_warps * k);
  c2h::gen(C2H_SEED(1), d_keys_in);
  c2h::gen(C2H_SEED(1), d_values_in);
  if constexpr (cuda::std::is_same_v<ActionT, topk_pairs_partial_oob_t>)
  {
    clamp_keys_below(d_keys_in, CustomLess::get_oob_default<key_type>());
  }

  // Run test
  warp_bitonic_topk<max_k, logical_warp_threads, items_per_thread, total_warps>(
    d_keys_in, d_keys_out, d_values_in, d_values_out, k, num_items, ActionT{});

  // Verify results
  verify_topk_result(d_keys_in, d_values_in, d_keys_out, d_values_out, total_warps);
}

CUB_TEST("Warp top-k on keys works",
         "[topk][warp]",
         CUB_SMALL,
         key_types,
         logical_warp_threads_list,
         max_k_per_thread_list,
         extra_items_per_thread_list)
{
  using params        = params_t<TestType>;
  constexpr int max_k = params::max_k;

  const int k         = GENERATE_COPY(1, max_k, (max_k + 1) / 2, take(1, random(1, max_k)));
  const int num_items = params::items_per_thread * params::logical_warp_threads;

  test_topk_keys<TestType, topk_keys_full_t>(k, num_items);
}

CUB_TEST("Warp top-k on keys of a partial warp-tile with an OOB default works",
         "[topk][warp]",
         CUB_SMALL,
         key_types,
         logical_warp_threads_list,
         max_k_per_thread_list,
         extra_items_per_thread_list)
{
  using params        = params_t<TestType>;
  constexpr int max_k = params::max_k;

  const int k         = GENERATE_COPY(1, max_k, (max_k + 1) / 2, take(1, random(1, max_k)));
  const int max_items = params::items_per_thread * params::logical_warp_threads;
  // Same counts as in the test without oob_default below. This overload only checks valid_items per lane.
  const int num_items =
    GENERATE_COPY(range(k, max_items + 1, params::logical_warp_threads), take(1, random(k, max_items)));

  test_topk_keys<TestType, topk_keys_partial_oob_t>(k, num_items);
}

CUB_TEST("Warp top-k on keys of a partial warp-tile works",
         "[topk][warp]",
         CUB_SMALL,
         key_types,
         logical_warp_threads_list,
         max_k_per_thread_list,
         extra_items_per_thread_list)
{
  using params        = params_t<TestType>;
  constexpr int max_k = params::max_k;

  const int k         = GENERATE_COPY(1, max_k, (max_k + 1) / 2, take(1, random(1, max_k)));
  const int max_items = params::items_per_thread * params::logical_warp_threads;
  // k, k + logical_warp_threads, ...: apart from per-lane validity checks, the overload selects its code path by
  // comparing valid_items with multiples of logical_warp_threads. The counts generated for k == 1 and k == max_k
  // together reach every one of these paths.
  const int num_items =
    GENERATE_COPY(range(k, max_items + 1, params::logical_warp_threads), take(1, random(k, max_items)));

  test_topk_keys<TestType, topk_keys_partial_t>(k, num_items);
}

// Exercise more num_items cases in key-value tests. Keep keys-only coverage smaller to reduce test time,
// because keys-only overloads delegate to key-value overloads with ValueT=NullType.
CUB_TEST("Warp top-k on key-value pairs works",
         "[topk][warp]",
         CUB_SMALL,
         key_types,
         logical_warp_threads_list,
         max_k_per_thread_list,
         extra_items_per_thread_list,
         value_types)
{
  using params        = params_t<TestType>;
  constexpr int max_k = params::max_k;

  const int k         = GENERATE_COPY(1, max_k, (max_k + 1) / 2, take(1, random(1, max_k)));
  const int num_items = params::items_per_thread * params::logical_warp_threads;

  test_topk_pairs<TestType, topk_pairs_full_t>(k, num_items);
}

CUB_TEST("Warp top-k on key-value pairs of a partial warp-tile with an OOB default works",
         "[topk][warp]",
         CUB_SMALL,
         key_types,
         logical_warp_threads_list,
         max_k_per_thread_list,
         extra_items_per_thread_list,
         value_types)
{
  using params                       = params_t<TestType>;
  constexpr int max_k                = params::max_k;
  constexpr int logical_warp_threads = params::logical_warp_threads;
  constexpr int max_items            = params::items_per_thread * logical_warp_threads;

  const int k         = GENERATE_COPY(1, max_k, (max_k + 1) / 2, take(1, random(1, max_k)));
  const int num_items = GENERATE_COPY(
    range(k, max_items + 1, logical_warp_threads),
    std::clamp(logical_warp_threads - 1, k, max_items),
    std::clamp(logical_warp_threads, k, max_items),
    std::clamp(logical_warp_threads + 1, k, max_items),
    std::clamp(max_k - 1, k, max_items),
    max_k,
    std::clamp(max_k + 1, k, max_items),
    std::clamp((2 * max_k) - 1, k, max_items),
    std::clamp(2 * max_k, k, max_items),
    std::clamp((2 * max_k) + 1, k, max_items),
    std::clamp(max_items - 1, k, max_items),
    max_items,
    take(1, random(k, max_items)));

  test_topk_pairs<TestType, topk_pairs_partial_oob_t>(k, num_items);
}

CUB_TEST("Warp top-k on key-value pairs of a partial warp-tile works",
         "[topk][warp]",
         CUB_SMALL,
         key_types,
         logical_warp_threads_list,
         max_k_per_thread_list,
         extra_items_per_thread_list,
         value_types)
{
  using params                       = params_t<TestType>;
  constexpr int max_k                = params::max_k;
  constexpr int logical_warp_threads = params::logical_warp_threads;
  constexpr int max_items            = params::items_per_thread * logical_warp_threads;

  const int k         = GENERATE_COPY(1, max_k, (max_k + 1) / 2, take(1, random(1, max_k)));
  const int num_items = GENERATE_COPY(
    range(k, max_items + 1, logical_warp_threads),
    std::clamp(logical_warp_threads - 1, k, max_items),
    std::clamp(logical_warp_threads, k, max_items),
    std::clamp(logical_warp_threads + 1, k, max_items),
    std::clamp(max_k - 1, k, max_items),
    max_k,
    std::clamp(max_k + 1, k, max_items),
    std::clamp((2 * max_k) - 1, k, max_items),
    std::clamp(2 * max_k, k, max_items),
    std::clamp((2 * max_k) + 1, k, max_items),
    std::clamp(max_items - 1, k, max_items),
    max_items,
    take(1, random(k, max_items)));

  test_topk_pairs<TestType, topk_pairs_partial_t>(k, num_items);
}

// For a non-power-of-two MaxK, a full tile of MaxK < num_items < next_power_of_two(MaxK) items is sorted directly.
// The lists above only reach that path with num_items == next_power_of_two(MaxK), so cover it with a narrow list.
CUB_TEST("Warp top-k on key-value pairs works when the tile fits into the padded MaxK network",
         "[topk][warp]",
         CUB_SMALL,
         c2h::type_list<std::uint8_t>, // key_types
         logical_warp_threads_list,
         c2h::enum_type_list<int, 5>, // max_k_per_thread
         c2h::enum_type_list<int, 1, 2>, // extra_items_per_thread
         value_types)
{
  using params        = params_t<TestType>;
  constexpr int max_k = params::max_k;

  const int k         = GENERATE_COPY(1, max_k, (max_k + 1) / 2, take(1, random(1, max_k)));
  const int num_items = params::items_per_thread * params::logical_warp_threads;

  test_topk_pairs<TestType, topk_pairs_full_t>(k, num_items);
}

// Keep custom_t coverage narrow because it is expensive to instantiate.
using custom_t = c2h::custom_type_t<c2h::equal_comparable_t, c2h::lexicographical_less_comparable_t>;

CUB_TEST("Warp top-k on custom key-value pairs works",
         "[topk][warp]",
         CUB_SMALL,
         c2h::type_list<custom_t>, // key_types,
         logical_warp_threads_list,
         c2h::enum_type_list<int, 2>, // max_k_per_thread
         c2h::enum_type_list<int, 1>, // extra_items_per_thread
         c2h::type_list<custom_t>, // value_types,
         c2h::type_list<topk_pairs_full_t, topk_pairs_partial_t>)
{
  using params                       = params_t<TestType>;
  using action_t                     = typename c2h::get<5, TestType>;
  constexpr int max_k                = params::max_k;
  constexpr int logical_warp_threads = params::logical_warp_threads;
  constexpr int max_items            = params::items_per_thread * logical_warp_threads;

  const int k = GENERATE_COPY(1, max_k, (max_k + 1) / 2, take(1, random(1, max_k)));
  [[maybe_unused]] int num_items;
  if constexpr (cuda::std::is_same_v<action_t, topk_pairs_full_t>)
  {
    num_items = max_items;
  }
  else
  {
    num_items = GENERATE_COPY(
      range(k, max_items + 1, logical_warp_threads),
      std::clamp(logical_warp_threads - 1, k, max_items),
      std::clamp(logical_warp_threads, k, max_items),
      std::clamp(logical_warp_threads + 1, k, max_items),
      std::clamp(max_k - 1, k, max_items),
      max_k,
      std::clamp(max_k + 1, k, max_items),
      std::clamp(max_items - 1, k, max_items),
      max_items,
      take(1, random(k, max_items)));
  }

  test_topk_pairs<TestType, action_t>(k, num_items);
}

CUB_TEST("Warp top-k on key-value pairs with different valid counts per logical warp works",
         "[topk][warp]",
         CUB_SMALL,
         key_types,
         logical_warp_threads_list,
         c2h::enum_type_list<int, 2, 3>, // max_k_per_thread
         c2h::enum_type_list<int, 4>, // extra_items_per_thread
         value_types,
         c2h::type_list<topk_pairs_partial_t, topk_pairs_partial_oob_t>)
{
  using params                       = params_t<TestType>;
  using key_type                     = typename params::key_type;
  using value_type                   = typename c2h::get<4, TestType>;
  using action_t                     = typename c2h::get<5, TestType>;
  constexpr int logical_warp_threads = params::logical_warp_threads;
  constexpr int max_k                = params::max_k;
  constexpr int items_per_thread     = params::items_per_thread;
  constexpr int max_items            = items_per_thread * logical_warp_threads;
  constexpr int total_warps          = 8; // For LWT=4, 8 logical warps share one architectural warp

  // Every logical warp selects min(max_k, valid_items) items, so all ranks it returns are verified
  constexpr int k = max_k;

  // Set different valid_items for different logical warps
  static_assert(max_items >= (2 * max_k) + 1);
  const c2h::host_vector<int> valid_items_per_warp{
    logical_warp_threads + 1,
    max_k - 1,
    max_k,
    max_k + 1,
    (2 * max_k) - 1,
    2 * max_k,
    (2 * max_k) + 1,
    max_items,
  };
  REQUIRE(valid_items_per_warp.size() == total_warps);
  c2h::device_vector<int> d_valid_items_per_warp = valid_items_per_warp;

  // Allocate the same number of input items per logical warp, even when only a prefix is valid.
  c2h::device_vector<key_type> d_keys_in(total_warps * max_items);
  c2h::device_vector<value_type> d_values_in(total_warps * max_items);
  c2h::device_vector<key_type> d_keys_out(total_warps * k);
  c2h::device_vector<value_type> d_values_out(total_warps * k);
  c2h::gen(C2H_SEED(5), d_keys_in);
  c2h::gen(C2H_SEED(1), d_values_in);
  if constexpr (cuda::std::is_same_v<action_t, topk_pairs_partial_oob_t>)
  {
    clamp_keys_below(d_keys_in, CustomLess::get_oob_default<key_type>());
  }

  warp_bitonic_topk<max_k, logical_warp_threads, items_per_thread, total_warps>(
    d_keys_in,
    d_keys_out,
    d_values_in,
    d_values_out,
    k,
    max_items,
    action_t{},
    thrust::raw_pointer_cast(d_valid_items_per_warp.data()));

  verify_topk_result(
    d_keys_in,
    d_values_in,
    d_keys_out,
    d_values_out,
    total_warps,
    thrust::raw_pointer_cast(valid_items_per_warp.data()));
}
