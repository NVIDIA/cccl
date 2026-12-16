// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/iterator/cache_modified_input_iterator.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_ptx.cuh>
#include <cub/warp/warp_load.cuh>

#include <thrust/memory.h>

#include <cstdint>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/fill_striped.h>

template <cub::WarpLoadAlgorithm LoadAlgorithm,
          int LogicalWarpThreads,
          int ItemsPerThread,
          int TotalWarps,
          typename T,
          typename InputIteratorT,
          typename ActionT>
__global__ void warp_load_kernel(InputIteratorT input_iterator, ActionT action, int* error_counter)
{
  using warp_load_t = cub::WarpLoad<T, ItemsPerThread, LoadAlgorithm, LogicalWarpThreads>;
  using storage_t   = typename warp_load_t::TempStorage;

  constexpr int tile_size = ItemsPerThread * LogicalWarpThreads;

  __shared__ storage_t storage[TotalWarps];

  const int linear_tid = static_cast<int>(threadIdx.x);

  const int warp_id = linear_tid / LogicalWarpThreads;
  warp_load_t load(storage[warp_id]); // NOLINT(misc-const-correctness)

  // Test WarpLoad specialization
  T reg[ItemsPerThread];
  action.load(load, input_iterator + (warp_id * tile_size), reg);

  // Verify data was loaded as expected
  action.verify(reg, error_counter);
}

template <cub::WarpLoadAlgorithm LoadAlgorithm,
          int LogicalWarpThreads,
          int ItemsPerThread,
          int TotalWarps,
          typename T,
          typename InputIteratorT,
          typename ActionT>
void warp_load(InputIteratorT input_iterator, ActionT action, int* error_counter)
{
  warp_load_kernel<LoadAlgorithm, LogicalWarpThreads, ItemsPerThread, TotalWarps, T, InputIteratorT, ActionT>
    <<<1, TotalWarps * LogicalWarpThreads>>>(input_iterator, action, error_counter);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

/**
 * @brief WarpLoad test specialisation for guarded loads
 */
template <cub::WarpLoadAlgorithm LoadAlgorithm, int LogicalWarpThreads, typename T>
struct guarded_load_t
{
  int valid_items;
  T oob_default;

  template <int ItemsPerThread, typename InputIteratorT>
  __device__ void load(cub::WarpLoad<T, ItemsPerThread, LoadAlgorithm, LogicalWarpThreads> load,
                       InputIteratorT input,
                       T (&reg)[ItemsPerThread])
  {
    load.Load(input, reg, valid_items, oob_default);
  }

  template <int ItemsPerThread>
  __device__ void verify(T (&reg)[ItemsPerThread], int* error_counter)
  {
    const auto linear_tid =
      cub::RowMajorTid(static_cast<int>(blockDim.x), static_cast<int>(blockDim.y), static_cast<int>(blockDim.z));
    const auto lane_id = linear_tid % LogicalWarpThreads;
    for (int item = 0; item < ItemsPerThread; item++)
    {
      const auto expected_value =
        static_cast<T>((linear_tid * ItemsPerThread) + item); // NOLINT(bugprone-misplaced-widening-cast)

      const bool is_oob = LoadAlgorithm == cub::WarpLoadAlgorithm::WARP_LOAD_STRIPED
                          ? (item * LogicalWarpThreads) + lane_id >= valid_items
                          : (lane_id * ItemsPerThread) + item >= valid_items;

      if (is_oob)
      {
        if (reg[item] != oob_default)
        {
          atomicAdd(error_counter, 1);
        }
      }
      else if (reg[item] != expected_value)
      {
        atomicAdd(error_counter, 1);
      }
    }
  }
};

/**
 * @brief WarpLoad test specialisation for unguarded loads
 */
struct unguarded_load_t
{
  template <cub::WarpLoadAlgorithm LoadAlgorithm,
            int LogicalWarpThreads,
            int ItemsPerThread,
            typename T,
            typename InputIteratorT>
  __device__ void load(cub::WarpLoad<T, ItemsPerThread, LoadAlgorithm, LogicalWarpThreads> load,
                       InputIteratorT input,
                       T (&reg)[ItemsPerThread])
  {
    load.Load(input, reg);
  }

  template <typename T, int ItemsPerThread>
  __device__ void verify(T (&reg)[ItemsPerThread], int* error_counter)
  {
    for (int item = 0; item < ItemsPerThread; item++)
    {
      const auto expected_value =
        static_cast<T>((threadIdx.x * ItemsPerThread) + item); // NOLINT(bugprone-misplaced-widening-cast)

      if (reg[item] != expected_value)
      {
        atomicAdd(error_counter, 1);
      }
    }
  }
};

template <cub::WarpLoadAlgorithm LoadAlgorithm, int LogicalWarpThreads, int ItemsPerThread, int TotalWarps, typename T>
c2h::device_vector<T> generate_input()
{
  constexpr int tile_size = LogicalWarpThreads * ItemsPerThread;
  constexpr int num_items = TotalWarps * tile_size;

  c2h::device_vector<T> d_input(num_items);

  if constexpr (LoadAlgorithm == cub::WarpLoadAlgorithm::WARP_LOAD_STRIPED)
  {
    c2h::host_vector<T> h_input(num_items);

    // In this case we need different stripe pattern, so the
    // items/threads parameters are swapped

    constexpr int FAKE_BLOCK_SIZE = ItemsPerThread * TotalWarps;

    fill_striped<ItemsPerThread, LogicalWarpThreads, FAKE_BLOCK_SIZE>(h_input.begin());
    d_input = h_input;
  }
  else
  {
    c2h::gen(c2h::modulo_t{num_items}, d_input);
  }

  return d_input;
}

// %PARAM% LWT lwt 4:16:32
// %PARAM% ALGO_TYPE alg 0:1:2:3

using types                = c2h::type_list<std::uint8_t, std::uint16_t, std::int32_t, std::int64_t>;
using items_per_thread     = c2h::enum_type_list<int, 1, 4, 7>;
using logical_warp_threads = c2h::enum_type_list<int, LWT>;
using algorithms =
  c2h::enum_type_list<cub::WarpLoadAlgorithm,
                      cub::WarpLoadAlgorithm::WARP_LOAD_DIRECT,
                      cub::WarpLoadAlgorithm::WARP_LOAD_STRIPED,
                      cub::WarpLoadAlgorithm::WARP_LOAD_TRANSPOSE,
                      cub::WarpLoadAlgorithm::WARP_LOAD_VECTORIZE>;
using algorithm = c2h::enum_type_list<cub::WarpLoadAlgorithm, c2h::get<ALGO_TYPE, algorithms>::value>;

using cache_load_modifier =
  c2h::enum_type_list<cub::CacheLoadModifier,
                      cub::CacheLoadModifier::LOAD_DEFAULT,
                      cub::CacheLoadModifier::LOAD_CA,
                      cub::CacheLoadModifier::LOAD_CG,
                      cub::CacheLoadModifier::LOAD_CS,
                      cub::CacheLoadModifier::LOAD_CV,
                      cub::CacheLoadModifier::LOAD_LDG,
                      cub::CacheLoadModifier::LOAD_VOLATILE>;

constexpr int guarded_load_tests_count = 30;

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

  static constexpr int logical_warp_threads         = c2h::get<1, TestType>::value;
  static constexpr int items_per_thread             = c2h::get<2, TestType>::value;
  static constexpr cub::WarpLoadAlgorithm algorithm = c2h::get<3, TestType>::value;
  static constexpr int total_warps                  = total_warps_t<logical_warp_threads>::value();
  static constexpr int tile_size                    = logical_warp_threads * items_per_thread;
  static constexpr int total_item_count             = total_warps * tile_size;
};

CUB_TEST("Warp load guarded range works with pointer",
         "[load][warp]",
         CUB_SMALL,
         types,
         logical_warp_threads,
         items_per_thread,
         algorithm)
{
  using params     = params_t<TestType>;
  using type       = typename params::type;
  using delegate_t = guarded_load_t<params::algorithm, params::logical_warp_threads, type>;

  const int valid_items  = GENERATE_COPY(take(guarded_load_tests_count, random(0, params::tile_size - 1)));
  const auto oob_default = static_cast<type>(valid_items);

  auto d_in =
    generate_input<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>();
  c2h::device_vector<int> d_error_counter(1, 0);

  warp_load<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
    thrust::raw_pointer_cast(d_in.data()),
    delegate_t{valid_items, oob_default},
    thrust::raw_pointer_cast(d_error_counter.data()));

  const int num_errors               = d_error_counter[0];
  constexpr int expected_error_count = 0;
  REQUIRE(num_errors == expected_error_count);
}

CUB_TEST("Warp load guarded range works with cache modified iterator",
         "[load][warp]",
         CUB_SMALL,
         types,
         logical_warp_threads,
         items_per_thread,
         algorithm,
         cache_load_modifier)
{
  using params     = params_t<TestType>;
  using type       = typename params::type;
  using delegate_t = guarded_load_t<params::algorithm, params::logical_warp_threads, type>;
  constexpr cub::CacheLoadModifier load_modifier = c2h::get<4, TestType>::value;

  const int valid_items  = GENERATE_COPY(take(guarded_load_tests_count, random(0, params::tile_size - 1)));
  const auto oob_default = static_cast<type>(valid_items);

  auto d_in =
    generate_input<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>();
  const auto in_it =
    cub::detail::CacheModifiedInputIterator<load_modifier, type>(thrust::raw_pointer_cast(d_in.data()));
  c2h::device_vector<int> d_error_counter(1, 0);

  warp_load<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
    in_it, delegate_t{valid_items, oob_default}, thrust::raw_pointer_cast(d_error_counter.data()));

  const auto num_errors              = d_error_counter[0];
  constexpr int expected_error_count = 0;
  REQUIRE(num_errors == expected_error_count);
}

CUB_TEST("Warp load unguarded range works with pointer",
         "[load][warp]",
         CUB_SMALL,
         types,
         logical_warp_threads,
         items_per_thread,
         algorithm)
{
  using params     = params_t<TestType>;
  using type       = typename params::type;
  using delegate_t = unguarded_load_t;

  auto d_in =
    generate_input<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>();
  c2h::device_vector<int> d_error_counter(1, 0);

  warp_load<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
    thrust::raw_pointer_cast(d_in.data()), delegate_t{}, thrust::raw_pointer_cast(d_error_counter.data()));

  const auto num_errors              = d_error_counter[0];
  constexpr int expected_error_count = 0;
  REQUIRE(num_errors == expected_error_count);
}

CUB_TEST("Warp load unguarded range works with cache modified iterator",
         "[load][warp]",
         CUB_SMALL,
         types,
         logical_warp_threads,
         items_per_thread,
         algorithm,
         cache_load_modifier)
{
  using params                                   = params_t<TestType>;
  using type                                     = typename params::type;
  using delegate_t                               = unguarded_load_t;
  constexpr cub::CacheLoadModifier load_modifier = c2h::get<4, TestType>::value;

  auto d_in =
    generate_input<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>();
  const auto in_it =
    cub::detail::CacheModifiedInputIterator<load_modifier, type>(thrust::raw_pointer_cast(d_in.data()));
  c2h::device_vector<int> d_error_counter(1, 0);

  warp_load<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>(
    in_it, delegate_t{}, thrust::raw_pointer_cast(d_error_counter.data()));

  const auto num_errors              = d_error_counter[0];
  constexpr int expected_error_count = 0;
  REQUIRE(num_errors == expected_error_count);
}

#if ALGO_TYPE == 3 // Test for cub::WarpLoadAlgorithm::WARP_LOAD_VECTORIZE;
CUB_TEST("Vectorized warp load with const and non-const datatype and different alignment cases",
         "[store][warp]",
         CUB_SMALL,
         c2h::type_list<const int*, int*>,
         logical_warp_threads,
         items_per_thread,
         algorithm)
{
  using params         = params_t<TestType>;
  using type           = int;
  using input_ptr_type = typename params::type;

  using delegate_t              = unguarded_load_t;
  const int offset_for_elements = GENERATE_COPY(0, 1, 2, 3, 4);

  auto d_in_ref =
    generate_input<params::algorithm, params::logical_warp_threads, params::items_per_thread, params::total_warps, type>();
  c2h::device_vector<int> d_error_counter(1, 0);

  c2h::device_vector<type> d_in(params::total_item_count + offset_for_elements);
  thrust::copy_n(d_in_ref.begin(), params::total_item_count, d_in.begin() + offset_for_elements);

  warp_load<params::algorithm,
            params::logical_warp_threads,
            params::items_per_thread,
            params::total_warps,
            type,
            input_ptr_type>(thrust::raw_pointer_cast(d_in.data()) + offset_for_elements,
                            delegate_t{},
                            thrust::raw_pointer_cast(d_error_counter.data()));

  const auto num_errors              = d_error_counter[0];
  constexpr int expected_error_count = 0;
  REQUIRE(num_errors == expected_error_count);
}
#endif
