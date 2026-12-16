// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/iterator/cache_modified_output_iterator.cuh>
#include <cub/thread/thread_store.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_ptx.cuh>
#include <cub/warp/warp_store.cuh>

#include <cstdint>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/fill_striped.h>
#include <c2h/generator_common.h>

template <cub::WarpStoreAlgorithm StoreAlgorithm,
          int LogicalWarpThreads,
          int ItemsPerThread,
          int TotalWarps,
          typename T,
          typename OutputIteratorT,
          typename ActionT>
__global__ void warp_store_kernel(OutputIteratorT output_iterator, ActionT action)
{
  using warp_store_t = cub::WarpStore<T, ItemsPerThread, StoreAlgorithm, LogicalWarpThreads>;
  using storage_t    = typename warp_store_t::TempStorage;

  constexpr int tile_size = ItemsPerThread * LogicalWarpThreads;
  __shared__ storage_t storage[TotalWarps];

  const int tid =
    cub::RowMajorTid(static_cast<int>(blockDim.x), static_cast<int>(blockDim.y), static_cast<int>(blockDim.z));
  T reg[ItemsPerThread];

  for (int item = 0; item < ItemsPerThread; item++)
  {
    reg[item] = static_cast<T>((tid * ItemsPerThread) + item); // NOLINT(bugprone-misplaced-widening-cast)
  }

  const int warp_id = tid / LogicalWarpThreads;
  warp_store_t store(storage[warp_id]); // NOLINT(misc-const-correctness)

  action(store, output_iterator + (warp_id * tile_size), reg);
}

template <cub::WarpStoreAlgorithm StoreAlgorithm,
          int LogicalWarpThreads,
          int ItemsPerThread,
          int TotalWarps,
          typename T,
          typename OutputIteratorT,
          typename ActionT>
void warp_store(OutputIteratorT output_iterator, ActionT action)
{
  warp_store_kernel<StoreAlgorithm, LogicalWarpThreads, ItemsPerThread, TotalWarps, T, OutputIteratorT, ActionT>
    <<<1, TotalWarps * LogicalWarpThreads>>>(output_iterator, action);
}

struct guarded_store_t
{
  int valid_items;
  template <cub::WarpStoreAlgorithm StoreAlgorithm,
            int LogicalWarpThreads,
            int ItemsPerThread,
            typename T,
            typename OutputIteratorT>
  __device__ void operator()(cub::WarpStore<T, ItemsPerThread, StoreAlgorithm, LogicalWarpThreads> store,
                             OutputIteratorT output,
                             T (&reg)[ItemsPerThread])
  {
    store.Store(output, reg, valid_items);
  }
};

struct unguarded_store_t
{
  template <cub::WarpStoreAlgorithm StoreAlgorithm,
            int LogicalWarpThreads,
            int ItemsPerThread,
            typename T,
            typename OutputIteratorT>
  __device__ void operator()(cub::WarpStore<T, ItemsPerThread, StoreAlgorithm, LogicalWarpThreads> store,
                             OutputIteratorT output,
                             T (&reg)[ItemsPerThread])
  {
    store.Store(output, reg);
  }
};

template <cub::WarpStoreAlgorithm StoreAlgorithm, int LogicalWarpThreads, int ItemsPerThread, int TotalWarps, typename T>
c2h::device_vector<T> compute_reference(int valid_items)
{
  constexpr int tile_size        = LogicalWarpThreads * ItemsPerThread;
  constexpr int total_item_count = TotalWarps * tile_size;
  c2h::device_vector<T> d_input(total_item_count);

  if constexpr (StoreAlgorithm == cub::WarpStoreAlgorithm::WARP_STORE_STRIPED)
  {
    c2h::host_vector<T> input(total_item_count);
    fill_striped<ItemsPerThread, LogicalWarpThreads, ItemsPerThread * TotalWarps>(input.begin());
    d_input = input;
  }
  else
  {
    c2h::gen(c2h::modulo_t{d_input.size()}, d_input);
  }
  if (valid_items != total_item_count)
  {
    for (int warp_id = 0; warp_id < TotalWarps; warp_id++)
    {
      thrust::fill(c2h::device_policy,
                   d_input.begin() + warp_id * tile_size + valid_items, // NOLINT(bugprone-misplaced-widening-cast)
                   d_input.begin() + (warp_id + 1) * tile_size, // NOLINT(bugprone-misplaced-widening-cast)
                   T{});
    }
  }
  return d_input;
}

// %PARAM% LWT lwt 4:16:32
// %PARAM% ALGO_TYPE alg 0:1:2:3

using types                = c2h::type_list<std::uint8_t, std::uint16_t, std::int32_t, std::int64_t>;
using items_per_thread     = c2h::enum_type_list<int, 1, 4, 7>;
using logical_warp_threads = c2h::enum_type_list<int, LWT>;
using algorithms =
  c2h::enum_type_list<cub::WarpStoreAlgorithm,
                      cub::WarpStoreAlgorithm::WARP_STORE_DIRECT,
                      cub::WarpStoreAlgorithm::WARP_STORE_STRIPED,
                      cub::WarpStoreAlgorithm::WARP_STORE_TRANSPOSE,
                      cub::WarpStoreAlgorithm::WARP_STORE_VECTORIZE>;
using algorithm = c2h::enum_type_list<cub::WarpStoreAlgorithm, c2h::get<ALGO_TYPE, algorithms>::value>;

using cache_store_modifier =
  c2h::enum_type_list<cub::CacheStoreModifier,
                      cub::CacheStoreModifier::STORE_DEFAULT,
                      cub::CacheStoreModifier::STORE_WB,
                      cub::CacheStoreModifier::STORE_CG,
                      cub::CacheStoreModifier::STORE_CS,
                      cub::CacheStoreModifier::STORE_WT,
                      cub::CacheStoreModifier::STORE_VOLATILE>;

constexpr int guarded_store_tests_count = 30;

template <int LogicalWarpThreads>
struct total_warps_t
{
private:
  static constexpr int max_warps      = 2;
  static constexpr bool is_arch_warp  = (LogicalWarpThreads == cub::detail::warp_threads);
  static constexpr bool is_pow_of_two = ((LogicalWarpThreads & (LogicalWarpThreads - 1)) == 0);
  static constexpr int total_warps    = (is_arch_warp || is_pow_of_two) ? max_warps : 1;

public:
  static constexpr int value()
  {
    return total_warps;
  }
};

template <class TestType>
struct params_t
{
  using type = typename c2h::get<0, TestType>;

  static constexpr int logical_warp_threads          = c2h::get<1, TestType>::value;
  static constexpr int items_per_thread              = c2h::get<2, TestType>::value;
  static constexpr cub::WarpStoreAlgorithm algorithm = c2h::get<3, TestType>::value;
  static constexpr int total_warps                   = total_warps_t<logical_warp_threads>::value();
  static constexpr int tile_size                     = logical_warp_threads * items_per_thread;
  static constexpr int total_item_count              = total_warps * tile_size;
};

CUB_TEST("Warp store guarded range works with pointer",
         "[store][warp]",
         CUB_SMALL,
         types,
         logical_warp_threads,
         items_per_thread,
         algorithm)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> d_out(params::total_item_count, type{});
  const int valid_items = GENERATE_COPY(take(guarded_store_tests_count, random(0, params::tile_size - 1)));
  auto out              = thrust::raw_pointer_cast(d_out.data());
  warp_store<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
    out, guarded_store_t{valid_items});
  const auto d_expected_output =
    compute_reference<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
      valid_items);
  REQUIRE(d_expected_output == d_out);
}

CUB_TEST("Warp store guarded range works with cache modified iterator",
         "[store][warp]",
         CUB_SMALL,
         types,
         logical_warp_threads,
         items_per_thread,
         algorithm,
         cache_store_modifier)
{
  using params                                     = params_t<TestType>;
  using type                                       = typename params::type;
  constexpr cub::CacheStoreModifier store_modifier = c2h::get<4, TestType>::value;

  c2h::device_vector<type> d_out(params::total_item_count, type{});
  const int valid_items = GENERATE_COPY(take(guarded_store_tests_count, random(0, params::tile_size - 1)));
  const auto out =
    cub::detail::CacheModifiedOutputIterator<store_modifier, type>(thrust::raw_pointer_cast(d_out.data()));
  warp_store<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
    out, guarded_store_t{valid_items});
  const auto d_expected_output =
    compute_reference<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
      valid_items);
  REQUIRE(d_expected_output == d_out);
}

CUB_TEST("Warp store unguarded range works with pointer",
         "[store][warp]",
         CUB_SMALL,
         types,
         logical_warp_threads,
         items_per_thread,
         algorithm)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> d_out(params::total_item_count, type{});
  constexpr int valid_items = params::tile_size;
  auto out                  = thrust::raw_pointer_cast(d_out.data());
  warp_store<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
    out, unguarded_store_t{});
  const auto d_expected_output =
    compute_reference<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
      valid_items);
  REQUIRE(d_expected_output == d_out);
}

CUB_TEST("Warp store unguarded range works with cache modified iterator",
         "[store][warp]",
         CUB_SMALL,
         types,
         logical_warp_threads,
         items_per_thread,
         algorithm,
         cache_store_modifier)
{
  using params                                     = params_t<TestType>;
  using type                                       = typename params::type;
  constexpr cub::CacheStoreModifier store_modifier = c2h::get<4, TestType>::value;

  c2h::device_vector<type> d_out(params::total_item_count, type{});
  constexpr int valid_items = params::tile_size;
  const auto out =
    cub::detail::CacheModifiedOutputIterator<store_modifier, type>(thrust::raw_pointer_cast(d_out.data()));
  warp_store<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
    out, unguarded_store_t{});
  const auto d_expected_output =
    compute_reference<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
      valid_items);
  REQUIRE(d_expected_output == d_out);
}

#if ALGO_TYPE == 3 // cub::WarpStoreAlgorithm::WARP_STORE_VECTORIZE
CUB_TEST("Vectorized warp store with different alignment cases",
         "[store][warp]",
         CUB_SMALL,
         c2h::type_list<std::int32_t>,
         logical_warp_threads,
         items_per_thread,
         algorithm)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> d_out_ref(params::total_item_count, type{});
  constexpr int valid_items = params::tile_size;

  const int offset_for_elements = GENERATE_COPY(0, 1, 2, 3, 4);
  c2h::device_vector<type> d_out(params::total_item_count + offset_for_elements, type{});
  auto out = thrust::raw_pointer_cast(d_out.data());

  warp_store<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
    out + offset_for_elements, unguarded_store_t{});
  thrust::copy_n(d_out.begin() + offset_for_elements, params::total_item_count, d_out_ref.begin());

  const auto d_expected_output =
    compute_reference<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
      valid_items);

  REQUIRE(d_expected_output == d_out_ref);
}

#endif
