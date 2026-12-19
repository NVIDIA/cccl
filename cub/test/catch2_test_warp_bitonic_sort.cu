// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/util_arch.cuh>
#include <cub/warp/warp_bitonic_sort.cuh>

#include <thrust/iterator/zip_iterator.h>
#include <thrust/memory.h>

#include <cuda/std/functional>
#include <cuda/std/type_traits>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include <cuda_runtime_api.h>

#include "catch2_test_warp_bitonic_common.cuh"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/custom_type.h>
#include <c2h/vector.h>

using cub::detail::warp_threads;

// Every launch uses two architectural warps, independently of the logical warp size.
inline constexpr int block_threads = 2 * warp_threads;

// Number of logical warps taking part in the sort. When the logical warp is smaller than the
// architectural warp, this deliberately leaves the last architectural warp partially occupied, so
// that the collective has to restrict itself to the lanes of its own logical warp.
template <int LogicalWarpThreads>
constexpr int num_logical_warps()
{
  constexpr int logical_warps_per_warp = warp_threads / LogicalWarpThreads;
  // The kernels below map threads to logical warps by plain division, which only tiles the
  // architectural warp when the logical warp size divides it evenly.
  static_assert(logical_warps_per_warp * LogicalWarpThreads == warp_threads,
                "the logical warp size must evenly divide the architectural warp size");
  return (logical_warps_per_warp == 1) ? 2 : ((2 * logical_warps_per_warp) - 1);
}

/**
 * @brief Kernel to dispatch to the appropriate WarpBitonicSort member function, sorting keys-only.
 */
template <int ItemsPerThread, int LogicalWarpThreads, int TotalWarps, typename KeyT, typename ActionT>
__global__ void warp_bitonic_sort_kernel(KeyT* in, KeyT* out, int valid_items, ActionT action)
{
  using warp_bitonic_sort_t = cub::detail::WarpBitonicSort<KeyT, ItemsPerThread, LogicalWarpThreads>;
  using storage_t           = typename warp_bitonic_sort_t::TempStorage;

  // Get linear thread and logical warp index
  const auto tid    = static_cast<int>(threadIdx.x + (blockDim.x * (threadIdx.y + (blockDim.y * threadIdx.z))));
  const int warp_id = tid / LogicalWarpThreads;
  const int lane    = tid % LogicalWarpThreads;

  // Test case of partially finished CTA
  if (warp_id >= TotalWarps)
  {
    return;
  }

  // Thread-local storage & warp-scope temporary storage allocation
  KeyT thread_data[ItemsPerThread];
  __shared__ storage_t storage[TotalWarps];

  // Instantiate warp-scope algorithm
  warp_bitonic_sort_t warp_sort{storage[warp_id]}; // NOLINT(misc-const-correctness)

  const int warp_offset = valid_items * warp_id;

  // Load data
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    const int idx = (i * LogicalWarpThreads) + lane;
    if (idx < valid_items)
    {
      thread_data[i] = in[warp_offset + idx];
    }
  }

  // Run bitonic sort test
  action(warp_sort, thread_data, valid_items);

  // Store data
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    const int idx = (i * LogicalWarpThreads) + lane;
    if (idx < valid_items)
    {
      out[warp_offset + idx] = thread_data[i];
    }
  }
}

/**
 * @brief Kernel to dispatch to the appropriate WarpBitonicSort member function, sorting key-value
 * pairs.
 */
template <int ItemsPerThread, int LogicalWarpThreads, int TotalWarps, typename KeyT, typename ValueT, typename ActionT>
__global__ void warp_bitonic_sort_kernel(
  KeyT* keys_in, KeyT* keys_out, ValueT* values_in, ValueT* values_out, int valid_items, ActionT action)
{
  using warp_bitonic_sort_t = cub::detail::WarpBitonicSort<KeyT, ItemsPerThread, LogicalWarpThreads, ValueT>;
  using storage_t           = typename warp_bitonic_sort_t::TempStorage;

  // Get linear thread and logical warp index
  const auto tid    = static_cast<int>(threadIdx.x + (blockDim.x * (threadIdx.y + (blockDim.y * threadIdx.z))));
  const int warp_id = tid / LogicalWarpThreads;
  const int lane    = tid % LogicalWarpThreads;

  // Test case of partially finished CTA
  if (warp_id >= TotalWarps)
  {
    return;
  }

  // Thread-local storage & warp-scope temporary storage allocation
  KeyT keys[ItemsPerThread];
  ValueT values[ItemsPerThread];
  __shared__ storage_t storage[TotalWarps];

  // Instantiate warp-scope algorithm
  warp_bitonic_sort_t warp_sort{storage[warp_id]}; // NOLINT(misc-const-correctness)

  const int warp_offset = valid_items * warp_id;

  // Load data
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    const int idx = (i * LogicalWarpThreads) + lane;
    if (idx < valid_items)
    {
      keys[i]   = keys_in[warp_offset + idx];
      values[i] = values_in[warp_offset + idx];
    }
  }

  // Run bitonic sort test
  action(warp_sort, keys, values, valid_items);

  // Store data
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    const int idx = (i * LogicalWarpThreads) + lane;
    if (idx < valid_items)
    {
      keys_out[warp_offset + idx]   = keys[i];
      values_out[warp_offset + idx] = values[i];
    }
  }
}

// -----------------------------------------------------------
// Dimensions being instantiated:
// {full,partial_oob,partial} x {keys, kv-pairs}
// -----------------------------------------------------------

/**
 * @brief Delegate wrapper for WarpBitonicSort::Sort on keys-only
 */
struct sort_keys_full_t
{
  template <int ItemsPerThread, typename KeyT, typename WarpSortT>
  __device__ void operator()(const WarpSortT& warp_sort, KeyT (&thread_data)[ItemsPerThread], int /*valid_items*/) const
  {
    warp_sort.Sort(thread_data, CustomLess{});
  }
};

/**
 * @brief Delegate wrapper for partial WarpBitonicSort::Sort on keys-only with oob_default
 */
struct sort_keys_partial_oob_t
{
  template <int ItemsPerThread, typename KeyT, typename WarpSortT>
  __device__ void operator()(const WarpSortT& warp_sort, KeyT (&thread_data)[ItemsPerThread], int valid_items) const
  {
    warp_sort.Sort(thread_data, CustomLess{}, valid_items, CustomLess::get_oob_default<KeyT>());
  }
};

/**
 * @brief Delegate wrapper for partial WarpBitonicSort::Sort on keys-only
 */
struct sort_keys_partial_t
{
  template <int ItemsPerThread, typename KeyT, typename WarpSortT>
  __device__ void operator()(const WarpSortT& warp_sort, KeyT (&thread_data)[ItemsPerThread], int valid_items) const
  {
    warp_sort.Sort(thread_data, CustomLess{}, valid_items);
  }
};

/**
 * @brief Delegate wrapper for WarpBitonicSort::Sort on key-value pairs
 */
struct sort_pairs_full_t
{
  template <int ItemsPerThread, typename KeyT, typename ValueT, typename WarpSortT>
  __device__ void operator()(
    const WarpSortT& warp_sort, KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int /*valid_items*/
  ) const
  {
    warp_sort.Sort(keys, values, CustomLess{});
  }
};

/**
 * @brief Delegate wrapper for partial WarpBitonicSort::Sort on key-value pairs with oob_default
 */
struct sort_pairs_partial_oob_t
{
  template <int ItemsPerThread, typename KeyT, typename ValueT, typename WarpSortT>
  __device__ void operator()(
    const WarpSortT& warp_sort, KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int valid_items) const
  {
    warp_sort.Sort(keys, values, CustomLess{}, valid_items, CustomLess::get_oob_default<KeyT>());
  }
};

/**
 * @brief Delegate wrapper for partial WarpBitonicSort::Sort on key-value pairs
 */
struct sort_pairs_partial_t
{
  template <int ItemsPerThread, typename KeyT, typename ValueT, typename WarpSortT>
  __device__ void operator()(
    const WarpSortT& warp_sort, KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int valid_items) const
  {
    warp_sort.Sort(keys, values, CustomLess{}, valid_items);
  }
};

/**
 * @brief Dispatch helper function for sorting keys
 */
template <int ItemsPerThread, int LogicalWarpThreads, int TotalWarps, typename KeyT, typename ActionT>
void warp_bitonic_sort(
  c2h::device_vector<KeyT>& in, c2h::device_vector<KeyT>& out, int valid_items, ActionT action, int num_block_dims)
{
  // only support num_block_dims is 1 or 2
  REQUIRE((num_block_dims == 1 || num_block_dims == 2));
  dim3 block_dims{block_threads};
  if (num_block_dims == 2)
  {
    // test the case when blockDim.x < warp_threads
    block_dims = dim3{warp_threads / 2, block_threads / (warp_threads / 2)};
  }

  warp_bitonic_sort_kernel<ItemsPerThread, LogicalWarpThreads, TotalWarps>
    <<<1, block_dims>>>(thrust::raw_pointer_cast(in.data()), thrust::raw_pointer_cast(out.data()), valid_items, action);

  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

/**
 * @brief Dispatch helper function for sorting key-value pairs
 */
template <int ItemsPerThread, int LogicalWarpThreads, int TotalWarps, typename KeyT, typename ValueT, typename ActionT>
void warp_bitonic_sort(
  c2h::device_vector<KeyT>& keys_in,
  c2h::device_vector<KeyT>& keys_out,
  c2h::device_vector<ValueT>& values_in,
  c2h::device_vector<ValueT>& values_out,
  int valid_items,
  ActionT action,
  int num_block_dims)
{
  // only support num_block_dims is 1 or 2
  REQUIRE((num_block_dims == 1 || num_block_dims == 2));
  dim3 block_dims{block_threads};
  if (num_block_dims == 2)
  {
    // test the case when blockDim.x < warp_threads
    block_dims = dim3{warp_threads / 2, block_threads / (warp_threads / 2)};
  }

  warp_bitonic_sort_kernel<ItemsPerThread, LogicalWarpThreads, TotalWarps><<<1, block_dims>>>(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    thrust::raw_pointer_cast(values_in.data()),
    thrust::raw_pointer_cast(values_out.data()),
    valid_items,
    action);

  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

/**
 * @brief Performs a sort on per-warp segments of data
 */
template <typename RandomItT>
void compute_host_reference(RandomItT h_data, int valid_items, int total_warps)
{
  for (int i = 0; i < total_warps; i++)
  {
    std::sort(h_data, h_data + valid_items);
    h_data += valid_items;
  }
}

/**
 * @brief Sorts values within each run of equal keys. Useful for comparing unstable sort results
 */
template <typename KeyItT, typename ValueItT>
void sort_values_for_equal_keys(KeyItT keys_begin, KeyItT keys_end, ValueItT values_begin)
{
  auto i = keys_begin;
  while (i < keys_end)
  {
    auto j = i + 1;
    while (j < keys_end && *i == *j)
    {
      ++j;
    }
    std::sort(values_begin + (i - keys_begin), values_begin + (j - keys_begin));
    i = j;
  }
}

template <typename KeyItT, typename ValueItT>
void sort_values_for_equal_keys(KeyItT keys, ValueItT values, int valid_items, int total_warps)
{
  for (int i = 0; i < total_warps; i++)
  {
    sort_values_for_equal_keys(keys, keys + valid_items, values);
    keys += valid_items;
    values += valid_items;
  }
}

// List of key types to test
using key_types = c2h::type_list<std::uint8_t, std::int32_t, std::int64_t, float>;

// List of value types
using value_types = c2h::type_list<std::int32_t>;

// Logical warp sizes to test, split over two translation units: the sub-warp widths are cheap to
// compile and share one, while the full architectural warp dominates compile time and gets its own.
// The two build concurrently, so the critical path is the full-warp variant alone.
// %PARAM% LWT_GROUP lwt_group 0:1
using logical_warp_threads_lists = c2h::type_list<c2h::enum_type_list<int, 1, 4>, c2h::enum_type_list<int, 32>>;
using logical_warp_threads_list  = c2h::get<LWT_GROUP, logical_warp_threads_lists>;

// Number of items per thread to test
using items_per_thread_list = c2h::enum_type_list<int, 1, 4, 7>;

// number of block dimensions to launch
using num_block_dims_list = c2h::enum_type_list<int, 1, 2>;

template <typename TestType>
struct params_t
{
  using type = typename c2h::get<0, TestType>;

  static constexpr int logical_warp_threads = c2h::get<1, TestType>::value;
  static constexpr int items_per_thread     = c2h::get<2, TestType>::value;
  static constexpr int num_block_dims       = c2h::get<3, TestType>::value;
  static constexpr int total_warps          = num_logical_warps<logical_warp_threads>();
  static constexpr int max_valid_items      = items_per_thread * logical_warp_threads;
};

CUB_TEST("Warp sort on keys-only works",
         "[sort][warp]",
         CUB_SMALL,
         key_types,
         logical_warp_threads_list,
         items_per_thread_list,
         num_block_dims_list)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  // Prepare test data
  constexpr int valid_items = params::max_valid_items;
  constexpr int total_items = params::total_warps * valid_items;
  c2h::device_vector<type> d_in(total_items);
  c2h::device_vector<type> d_out(total_items);
  c2h::gen(C2H_SEED(10), d_in);

  // Run test
  warp_bitonic_sort<params::items_per_thread, params::logical_warp_threads, params::total_warps>(
    d_in, d_out, valid_items, sort_keys_full_t{}, params::num_block_dims);

  // Prepare verification data
  c2h::host_vector<type> h_in_out = d_in;
  compute_host_reference(h_in_out.begin(), valid_items, params::total_warps);

  // Verify results
  const c2h::host_vector<type> h_out(d_out);
  REQUIRE(h_in_out == h_out);
}

CUB_TEST("Warp sort keys-only on partial warp-tile works",
         "[sort][warp]",
         CUB_SMALL,
         key_types,
         logical_warp_threads_list,
         items_per_thread_list,
         num_block_dims_list,
         c2h::type_list<sort_keys_partial_oob_t, sort_keys_partial_t>)
{
  using params   = params_t<TestType>;
  using type     = typename params::type;
  using action_t = typename c2h::get<4, TestType>;

  // Prepare test data
  const int valid_items =
    GENERATE(0, 1, params::max_valid_items - 1, params::max_valid_items, take(5, random(1, params::max_valid_items)));
  const int total_items = params::total_warps * valid_items;
  c2h::device_vector<type> d_in(total_items);
  c2h::device_vector<type> d_out(total_items);
  c2h::gen(C2H_SEED(5), d_in);
  if constexpr (cuda::std::is_same_v<action_t, sort_keys_partial_oob_t>)
  {
    clamp_keys_below(d_in, CustomLess::get_oob_default<type>());
  }

  // Run test
  warp_bitonic_sort<params::items_per_thread, params::logical_warp_threads, params::total_warps>(
    d_in, d_out, valid_items, action_t{}, params::num_block_dims);

  // Prepare verification data
  c2h::host_vector<type> h_in_out(d_in);
  compute_host_reference(h_in_out.begin(), valid_items, params::total_warps);

  // Verify results
  const c2h::host_vector<type> h_out(d_out);
  REQUIRE(h_in_out == h_out);
}

CUB_TEST("Warp sort on keys-value pairs works",
         "[sort][warp]",
         CUB_SMALL,
         key_types,
         logical_warp_threads_list,
         items_per_thread_list,
         num_block_dims_list,
         value_types)
{
  using params     = params_t<TestType>;
  using key_type   = typename params::type;
  using value_type = typename c2h::get<4, TestType>;

  // Prepare test data
  constexpr int valid_items = params::max_valid_items;
  constexpr int total_items = params::total_warps * valid_items;
  c2h::device_vector<key_type> d_keys_in(total_items);
  c2h::device_vector<key_type> d_keys_out(total_items);
  c2h::device_vector<value_type> d_values_in(total_items);
  c2h::device_vector<value_type> d_values_out(total_items);
  c2h::gen(C2H_SEED(10), d_keys_in);
  c2h::gen(C2H_SEED(1), d_values_in);

  // Run test
  warp_bitonic_sort<params::items_per_thread, params::logical_warp_threads, params::total_warps>(
    d_keys_in, d_keys_out, d_values_in, d_values_out, valid_items, sort_pairs_full_t{}, params::num_block_dims);

  // Prepare verification data
  c2h::host_vector<key_type> h_keys_in_out     = d_keys_in;
  c2h::host_vector<value_type> h_values_in_out = d_values_in;
  auto cpu_kv_pairs = thrust::make_zip_iterator(h_keys_in_out.begin(), h_values_in_out.begin());
  compute_host_reference(cpu_kv_pairs, valid_items, params::total_warps);

  // Verify results
  const c2h::host_vector<key_type> h_keys_out(d_keys_out);
  c2h::host_vector<value_type> h_values_out(d_values_out);

  REQUIRE(h_keys_in_out == h_keys_out);

  sort_values_for_equal_keys(h_keys_in_out.begin(), h_values_in_out.begin(), valid_items, params::total_warps);
  sort_values_for_equal_keys(h_keys_out.begin(), h_values_out.begin(), valid_items, params::total_warps);
  REQUIRE(h_values_in_out == h_values_out);
}

CUB_TEST("Warp sort on key-value pairs of a partial warp-tile works",
         "[sort][warp]",
         CUB_SMALL,
         key_types,
         logical_warp_threads_list,
         items_per_thread_list,
         num_block_dims_list,
         value_types,
         c2h::type_list<sort_pairs_partial_oob_t, sort_pairs_partial_t>)
{
  using params     = params_t<TestType>;
  using key_type   = typename params::type;
  using value_type = typename c2h::get<4, TestType>;
  using action_t   = typename c2h::get<5, TestType>;

  // Prepare test data
  const int valid_items =
    GENERATE(0, 1, params::max_valid_items - 1, params::max_valid_items, take(5, random(1, params::max_valid_items)));
  const int total_items = params::total_warps * valid_items;
  c2h::device_vector<key_type> d_keys_in(total_items);
  c2h::device_vector<key_type> d_keys_out(total_items);
  c2h::device_vector<value_type> d_values_in(total_items);
  c2h::device_vector<value_type> d_values_out(total_items);
  c2h::gen(C2H_SEED(5), d_keys_in);
  c2h::gen(C2H_SEED(1), d_values_in);
  if constexpr (cuda::std::is_same_v<action_t, sort_pairs_partial_oob_t>)
  {
    clamp_keys_below(d_keys_in, CustomLess::get_oob_default<key_type>());
  }

  // Run test
  warp_bitonic_sort<params::items_per_thread, params::logical_warp_threads, params::total_warps>(
    d_keys_in, d_keys_out, d_values_in, d_values_out, valid_items, action_t{}, params::num_block_dims);

  // Prepare verification data
  c2h::host_vector<key_type> h_keys_in_out     = d_keys_in;
  c2h::host_vector<value_type> h_values_in_out = d_values_in;
  auto cpu_kv_pairs = thrust::make_zip_iterator(h_keys_in_out.begin(), h_values_in_out.begin());
  compute_host_reference(cpu_kv_pairs, valid_items, params::total_warps);

  // Verify results
  const c2h::host_vector<key_type> h_keys_out(d_keys_out);
  c2h::host_vector<value_type> h_values_out(d_values_out);

  REQUIRE(h_keys_in_out == h_keys_out);

  sort_values_for_equal_keys(h_keys_in_out.begin(), h_values_in_out.begin(), valid_items, params::total_warps);
  sort_values_for_equal_keys(h_keys_out.begin(), h_values_out.begin(), valid_items, params::total_warps);
  REQUIRE(h_values_in_out == h_values_out);
}

// Keep custom_t coverage narrow because it is expensive to instantiate.
using custom_t           = c2h::custom_type_t<c2h::equal_comparable_t, c2h::lexicographical_less_comparable_t>;
using custom_key_types   = c2h::type_list<custom_t>;
using custom_value_types = c2h::type_list<custom_t>;
using custom_items_per_thread_list = c2h::enum_type_list<int, 3>;

CUB_TEST("Warp sort on custom key-value pairs works",
         "[sort][warp]",
         CUB_SMALL,
         custom_key_types,
         logical_warp_threads_list,
         custom_items_per_thread_list,
         num_block_dims_list,
         custom_value_types,
         c2h::type_list<sort_pairs_partial_oob_t, sort_pairs_partial_t>)
{
  using params     = params_t<TestType>;
  using key_type   = typename params::type;
  using value_type = typename c2h::get<4, TestType>;
  using action_t   = typename c2h::get<5, TestType>;

  // Prepare test data
  const int valid_items =
    GENERATE(0, 1, params::max_valid_items - 1, params::max_valid_items, take(5, random(1, params::max_valid_items)));
  const int total_items = params::total_warps * valid_items;
  c2h::device_vector<key_type> d_keys_in(total_items);
  c2h::device_vector<key_type> d_keys_out(total_items);
  c2h::device_vector<value_type> d_values_in(total_items);
  c2h::device_vector<value_type> d_values_out(total_items);
  c2h::gen(C2H_SEED(5), d_keys_in);
  c2h::gen(C2H_SEED(1), d_values_in);
  if constexpr (cuda::std::is_same_v<action_t, sort_pairs_partial_oob_t>)
  {
    clamp_keys_below(d_keys_in, CustomLess::get_oob_default<key_type>());
  }

  // Run test
  warp_bitonic_sort<params::items_per_thread, params::logical_warp_threads, params::total_warps>(
    d_keys_in, d_keys_out, d_values_in, d_values_out, valid_items, action_t{}, params::num_block_dims);

  // Prepare verification data
  c2h::host_vector<key_type> h_keys_in_out     = d_keys_in;
  c2h::host_vector<value_type> h_values_in_out = d_values_in;
  auto cpu_kv_pairs = thrust::make_zip_iterator(h_keys_in_out.begin(), h_values_in_out.begin());
  compute_host_reference(cpu_kv_pairs, valid_items, params::total_warps);

  // Verify results
  const c2h::host_vector<key_type> h_keys_out(d_keys_out);
  c2h::host_vector<value_type> h_values_out(d_values_out);

  REQUIRE(h_keys_in_out == h_keys_out);

  sort_values_for_equal_keys(h_keys_in_out.begin(), h_values_in_out.begin(), valid_items, params::total_warps);
  sort_values_for_equal_keys(h_keys_out.begin(), h_values_out.begin(), valid_items, params::total_warps);
  REQUIRE(h_values_in_out == h_values_out);
}

template <typename KeyT>
auto sorted_representations(const KeyT* keys, int size)
{
  using representation = std::array<unsigned char, sizeof(KeyT)>;
  std::vector<representation> result(size);
  for (int i = 0; i < size; ++i)
  {
    std::memcpy(result[i].data(), keys + i, sizeof(KeyT));
  }
  std::sort(result.begin(), result.end());
  return result;
}

template <typename CompareOp>
struct sort_keys_full_with_op_t
{
  CompareOp compare_op;

  template <int ItemsPerThread, typename KeyT, typename WarpSortT>
  __device__ void operator()(const WarpSortT& warp_sort, KeyT (&thread_data)[ItemsPerThread], int /*valid_items*/) const
  {
    warp_sort.Sort(thread_data, compare_op);
  }
};

template <typename CompareOp>
struct sort_keys_partial_with_op_t
{
  CompareOp compare_op;

  template <int ItemsPerThread, typename KeyT, typename WarpSortT>
  __device__ void operator()(const WarpSortT& warp_sort, KeyT (&thread_data)[ItemsPerThread], int valid_items) const
  {
    warp_sort.Sort(thread_data, compare_op, valid_items);
  }
};

template <typename CompareOp>
struct sort_pairs_full_with_op_t
{
  CompareOp compare_op;

  template <int ItemsPerThread, typename KeyT, typename ValueT, typename WarpSortT>
  __device__ void operator()(const WarpSortT& warp_sort,
                             KeyT (&keys)[ItemsPerThread],
                             ValueT (&values)[ItemsPerThread],
                             int /*valid_items*/) const
  {
    warp_sort.Sort(keys, values, compare_op);
  }
};

template <typename CompareOp>
struct sort_pairs_partial_with_op_t
{
  CompareOp compare_op;

  template <int ItemsPerThread, typename KeyT, typename ValueT, typename WarpSortT>
  __device__ void operator()(
    const WarpSortT& warp_sort, KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int valid_items) const
  {
    warp_sort.Sort(keys, values, compare_op, valid_items);
  }
};

struct low_byte_less_t
{
  __host__ __device__ bool operator()(std::uint32_t lhs, std::uint32_t rhs) const
  {
    return (lhs & 0xFFu) < (rhs & 0xFFu);
  }
};

template <int ItemsPerThread, int LogicalWarpThreads, int TotalWarps, typename KeyT, typename CompareOp>
void check_bitonic_keys_with_op(c2h::device_vector<KeyT>& d_in, int valid_items, CompareOp compare_op, bool partial)
{
  c2h::device_vector<KeyT> d_out(d_in.size());
  if (partial)
  {
    warp_bitonic_sort<ItemsPerThread, LogicalWarpThreads, TotalWarps>(
      d_in, d_out, valid_items, sort_keys_partial_with_op_t<CompareOp>{compare_op}, 1);
  }
  else
  {
    warp_bitonic_sort<ItemsPerThread, LogicalWarpThreads, TotalWarps>(
      d_in, d_out, valid_items, sort_keys_full_with_op_t<CompareOp>{compare_op}, 1);
  }

  const c2h::host_vector<KeyT> h_in(d_in);
  const c2h::host_vector<KeyT> h_out(d_out);
  for (int w = 0; w < TotalWarps; ++w)
  {
    const auto* actual   = thrust::raw_pointer_cast(h_out.data()) + (w * valid_items);
    const auto* expected = thrust::raw_pointer_cast(h_in.data()) + (w * valid_items);
    REQUIRE(std::is_sorted(actual, actual + valid_items, compare_op));
    REQUIRE(sorted_representations(actual, valid_items) == sorted_representations(expected, valid_items));
  }
}

using std_comp_key_types        = c2h::type_list<bool, std::int16_t, std::int32_t, std::uint32_t, std::uint64_t, float>;
using std_comp_items_per_thread = c2h::enum_type_list<int, 1, 4>;

CUB_TEST("Warp sort keys-only works with standard comparators",
         "[sort][warp]",
         CUB_SMALL,
         std_comp_key_types,
         logical_warp_threads_list,
         std_comp_items_per_thread)
{
  using key_type                     = c2h::get<0, TestType>;
  constexpr int logical_warp_threads = c2h::get<1, TestType>::value;
  constexpr int items_per_thread     = c2h::get<2, TestType>::value;
  constexpr int total_warps          = num_logical_warps<logical_warp_threads>();
  constexpr int max_valid_items      = items_per_thread * logical_warp_threads;
  const int valid_items              = GENERATE_COPY(0, 1, max_valid_items / 2, max_valid_items - 1, max_valid_items);
  const bool partial                 = (valid_items != max_valid_items) || GENERATE(false, true);
  const int total_items              = total_warps * valid_items;
  CAPTURE(logical_warp_threads, items_per_thread, valid_items, partial);

  c2h::device_vector<key_type> d_in(total_items);
  if constexpr (cuda::std::is_same_v<key_type, bool>)
  {
    c2h::host_vector<bool> h_in(total_items);
    for (int i = 0; i < total_items; ++i)
    {
      h_in[i] = ((i * 7 + 3) % 3) != 0;
    }
    d_in = h_in;
  }
  else
  {
    c2h::gen(C2H_SEED(1), d_in);
  }

  check_bitonic_keys_with_op<items_per_thread, logical_warp_threads, total_warps>(
    d_in, valid_items, cuda::std::less<>{}, partial);
  check_bitonic_keys_with_op<items_per_thread, logical_warp_threads, total_warps>(
    d_in, valid_items, cuda::std::greater<>{}, partial);

  if constexpr (cuda::std::is_same_v<key_type, std::int32_t> || cuda::std::is_same_v<key_type, std::uint32_t>)
  {
    check_bitonic_keys_with_op<items_per_thread, logical_warp_threads, total_warps>(
      d_in, valid_items, cuda::std::less<key_type>{}, partial);
    check_bitonic_keys_with_op<items_per_thread, logical_warp_threads, total_warps>(
      d_in, valid_items, cuda::std::greater<key_type>{}, partial);
  }

  if constexpr (cuda::std::is_same_v<key_type, float>)
  {
    // Verify bit-exact preservation of +0.0f and -0.0f under standard comparators.
    c2h::host_vector<float> h_zeros(total_items);
    for (int i = 0; i < total_items; ++i)
    {
      h_zeros[i] = (i % 2 == 0) ? 0.0f : -0.0f;
    }
    c2h::device_vector<float> d_zeros(h_zeros);
    check_bitonic_keys_with_op<items_per_thread, logical_warp_threads, total_warps>(
      d_zeros, valid_items, cuda::std::less<>{}, partial);
    check_bitonic_keys_with_op<items_per_thread, logical_warp_threads, total_warps>(
      d_zeros, valid_items, cuda::std::greater<>{}, partial);
  }
}

CUB_TEST("Warp sort key-value pairs preserves duplicate-key values with standard comparators",
         "[sort][warp]",
         CUB_SMALL,
         c2h::type_list<std::int32_t, std::uint32_t>,
         logical_warp_threads_list,
         std_comp_items_per_thread)
{
  using key_type                     = c2h::get<0, TestType>;
  constexpr int logical_warp_threads = c2h::get<1, TestType>::value;
  constexpr int items_per_thread     = c2h::get<2, TestType>::value;
  constexpr int total_warps          = num_logical_warps<logical_warp_threads>();
  constexpr int max_valid_items      = items_per_thread * logical_warp_threads;
  const int valid_items              = GENERATE_COPY(max_valid_items, max_valid_items / 2);
  const bool partial                 = valid_items != max_valid_items;
  const int total_items              = total_warps * valid_items;

  c2h::host_vector<key_type> h_keys_in(total_items);
  c2h::host_vector<std::int32_t> h_values_in(total_items);
  for (int i = 0; i < total_items; ++i)
  {
    h_keys_in[i]   = static_cast<key_type>(i % 3);
    h_values_in[i] = i;
  }

  c2h::device_vector<key_type> d_keys_in(h_keys_in);
  c2h::device_vector<std::int32_t> d_values_in(h_values_in);
  c2h::device_vector<key_type> d_keys_out(total_items);
  c2h::device_vector<std::int32_t> d_values_out(total_items);

  auto check_pairs = [&](auto compare_op) {
    if (partial)
    {
      warp_bitonic_sort<items_per_thread, logical_warp_threads, total_warps>(
        d_keys_in,
        d_keys_out,
        d_values_in,
        d_values_out,
        valid_items,
        sort_pairs_partial_with_op_t<decltype(compare_op)>{compare_op},
        1);
    }
    else
    {
      warp_bitonic_sort<items_per_thread, logical_warp_threads, total_warps>(
        d_keys_in,
        d_keys_out,
        d_values_in,
        d_values_out,
        valid_items,
        sort_pairs_full_with_op_t<decltype(compare_op)>{compare_op},
        1);
    }

    auto ref_keys   = h_keys_in;
    auto ref_values = h_values_in;
    for (int w = 0; w < total_warps; ++w)
    {
      auto begin =
        thrust::make_zip_iterator(ref_keys.begin() + (w * valid_items), ref_values.begin() + (w * valid_items));
      std::sort(begin, begin + valid_items, [&](const auto& a, const auto& b) {
        return compare_op(cuda::std::get<0>(a), cuda::std::get<0>(b));
      });
    }

    const c2h::host_vector<key_type> h_keys_out(d_keys_out);
    c2h::host_vector<std::int32_t> h_values_out(d_values_out);
    REQUIRE(ref_keys == h_keys_out);
    sort_values_for_equal_keys(ref_keys.begin(), ref_values.begin(), valid_items, total_warps);
    sort_values_for_equal_keys(h_keys_out.begin(), h_values_out.begin(), valid_items, total_warps);
    REQUIRE(ref_values == h_values_out);
  };

  check_pairs(cuda::std::less<>{});
  check_pairs(cuda::std::greater<>{});
}

CUB_TEST("Warp sort preserves equivalence classes for custom and mismatched comparators",
         "[sort][warp]",
         CUB_SMALL,
         logical_warp_threads_list,
         std_comp_items_per_thread)
{
  constexpr int logical_warp_threads = c2h::get<0, TestType>::value;
  constexpr int items_per_thread     = c2h::get<1, TestType>::value;
  constexpr int total_warps          = num_logical_warps<logical_warp_threads>();
  constexpr int max_valid_items      = items_per_thread * logical_warp_threads;
  const int valid_items              = GENERATE_COPY(max_valid_items, max_valid_items / 2);
  const bool partial                 = valid_items != max_valid_items;
  const int total_items              = total_warps * valid_items;

  c2h::host_vector<std::uint32_t> h_in(total_items);
  for (int i = 0; i < total_items; ++i)
  {
    const std::uint32_t rank    = static_cast<std::uint32_t>(i % (valid_items > 0 ? valid_items : 1));
    const std::uint32_t sign    = (rank & 1u) ? 0x80000000u : 0x00000000u;
    const std::uint32_t payload = (rank & 0x7FFFFFu) << 8;
    const std::uint32_t low     = (static_cast<std::uint32_t>(valid_items) - 1u - rank) % 4u;
    h_in[i]                     = sign | payload | low;
  }
  c2h::device_vector<std::uint32_t> d_in(h_in);

  check_bitonic_keys_with_op<items_per_thread, logical_warp_threads, total_warps>(
    d_in, valid_items, low_byte_less_t{}, partial);
  check_bitonic_keys_with_op<items_per_thread, logical_warp_threads, total_warps>(
    d_in, valid_items, cuda::std::less<std::int32_t>{}, partial);
  check_bitonic_keys_with_op<items_per_thread, logical_warp_threads, total_warps>(
    d_in, valid_items, cuda::std::greater<std::int32_t>{}, partial);
  check_bitonic_keys_with_op<items_per_thread, logical_warp_threads, total_warps>(
    d_in, valid_items, cuda::std::less<std::uint8_t>{}, partial);
}

template <int ItemsPerThread, int LogicalWarpThreads, int TotalWarps, typename KeyT, typename CompareOp>
__global__ void reverse_partial_network_kernel(const KeyT* in, KeyT* out, int valid_items, CompareOp compare_op)
{
  const int tid     = static_cast<int>(threadIdx.x);
  const int warp_id = tid / LogicalWarpThreads;
  const int lane    = tid % LogicalWarpThreads;
  if (warp_id >= TotalWarps)
  {
    return;
  }

  KeyT keys[ItemsPerThread];
  const int warp_offset = valid_items * warp_id;
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    const int idx = (i * LogicalWarpThreads) + lane;
    keys[i]       = (idx < valid_items) ? in[warp_offset + idx] : KeyT{};
  }

  cub::detail::WarpBitonicSortNetwork<KeyT, ItemsPerThread, LogicalWarpThreads>{}.template Sort<CompareOp, true>(
    keys, nullptr, compare_op, valid_items);

  for (int i = 0; i < ItemsPerThread; ++i)
  {
    const int idx = (i * LogicalWarpThreads) + lane;
    if (idx < valid_items)
    {
      out[warp_offset + idx] = keys[i];
    }
  }
}

CUB_TEST("Warp bitonic sort network reverse partial sort works",
         "[sort][warp]",
         CUB_SMALL,
         logical_warp_threads_list,
         std_comp_items_per_thread)
{
  constexpr int logical_warp_threads = c2h::get<0, TestType>::value;
  constexpr int items_per_thread     = c2h::get<1, TestType>::value;
  constexpr int total_warps          = num_logical_warps<logical_warp_threads>();
  constexpr int max_valid_items      = items_per_thread * logical_warp_threads;
  const int valid_items              = GENERATE_COPY(0, 1, max_valid_items / 2, max_valid_items - 1, max_valid_items);
  const int total_items              = total_warps * valid_items;

  c2h::device_vector<std::uint32_t> d_in(total_items);
  c2h::device_vector<std::uint32_t> d_out(total_items);
  c2h::gen(C2H_SEED(1), d_in);

  auto check_reverse = [&](auto compare_op) {
    reverse_partial_network_kernel<items_per_thread, logical_warp_threads, total_warps><<<1, block_threads>>>(
      thrust::raw_pointer_cast(d_in.data()), thrust::raw_pointer_cast(d_out.data()), valid_items, compare_op);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    c2h::host_vector<std::uint32_t> h_ref(d_in);
    const c2h::host_vector<std::uint32_t> h_out(d_out);
    for (int w = 0; w < total_warps; ++w)
    {
      auto begin = h_ref.begin() + (w * valid_items);
      std::sort(begin, begin + valid_items, std::greater<std::uint32_t>{});
    }
    REQUIRE(h_ref == h_out);
  };

  check_reverse(cuda::std::less<>{});
  check_reverse(CustomLess{});
}
