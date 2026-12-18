// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/block/block_exchange.cuh>
#include <cub/util_arch.cuh>

#include <thrust/memory.h>

#include <cstdint>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

enum class block_exchange_op
{
  striped_to_blocked,
  blocked_to_striped,
  warp_striped_to_blocked,
  blocked_to_warp_striped,
  scatter_to_blocked,
  scatter_to_striped,
  scatter_to_striped_guarded,
  scatter_to_striped_flagged
};

template <typename T, int ItemsPerThread>
__device__ void copy_items(const T (&src)[ItemsPerThread], T (&dst)[ItemsPerThread])
{
  for (int item = 0; item < ItemsPerThread; ++item)
  {
    dst[item] = src[item];
  }
}

template <block_exchange_op Op, int BlockThreads, int ItemsPerThread, bool WarpTimeSlicing, bool InPlace, typename T>
__global__ void block_exchange_kernel(T* data)
{
  using block_exchange_t = cub::BlockExchange<T, BlockThreads, ItemsPerThread, WarpTimeSlicing>;
  using temp_storage_t   = typename block_exchange_t::TempStorage;

  __shared__ temp_storage_t temp_storage;

  const int tid           = static_cast<int>(threadIdx.x);
  const int thread_offset = tid * ItemsPerThread;

  T items[ItemsPerThread];
  for (int item = 0; item < ItemsPerThread; ++item)
  {
    items[item] = data[thread_offset + item];
  }

  block_exchange_t exchange(temp_storage);

  if constexpr (Op == block_exchange_op::striped_to_blocked)
  {
    if constexpr (InPlace)
    {
      exchange.StripedToBlocked(items);
    }
    else
    {
      T output[ItemsPerThread];
      exchange.StripedToBlocked(items, output);
      copy_items(output, items);
    }
  }
  else if constexpr (Op == block_exchange_op::blocked_to_striped)
  {
    if constexpr (InPlace)
    {
      exchange.BlockedToStriped(items);
    }
    else
    {
      T output[ItemsPerThread];
      exchange.BlockedToStriped(items, output);
      copy_items(output, items);
    }
  }
  else if constexpr (Op == block_exchange_op::warp_striped_to_blocked)
  {
    if constexpr (InPlace)
    {
      exchange.WarpStripedToBlocked(items);
    }
    else
    {
      T output[ItemsPerThread];
      exchange.WarpStripedToBlocked(items, output);
      copy_items(output, items);
    }
  }
  else if constexpr (Op == block_exchange_op::blocked_to_warp_striped)
  {
    if constexpr (InPlace)
    {
      exchange.BlockedToWarpStriped(items);
    }
    else
    {
      T output[ItemsPerThread];
      exchange.BlockedToWarpStriped(items, output);
      copy_items(output, items);
    }
  }
  else
  {
    constexpr int tile_size = BlockThreads * ItemsPerThread;

    int ranks[ItemsPerThread];
    for (int item = 0; item < ItemsPerThread; ++item)
    {
      const int item_offset = thread_offset + item;
      ranks[item]           = tile_size - 1 - item_offset;
    }

    if constexpr (Op == block_exchange_op::scatter_to_blocked)
    {
      exchange.ScatterToBlocked(items, ranks);
    }
    else if constexpr (Op == block_exchange_op::scatter_to_striped)
    {
      exchange.ScatterToStriped(items, ranks);
    }
    else if constexpr (Op == block_exchange_op::scatter_to_striped_guarded)
    {
      for (int item = 0; item < ItemsPerThread; ++item)
      {
        if ((thread_offset + item) % 2 != 0)
        {
          ranks[item] = -1;
        }
      }
      exchange.ScatterToStripedGuarded(items, ranks);
    }
    else
    {
      bool is_valid[ItemsPerThread];
      for (int item = 0; item < ItemsPerThread; ++item)
      {
        is_valid[item] = (thread_offset + item) % 2 == 0;
      }
      exchange.ScatterToStripedFlagged(items, ranks, is_valid);
    }
  }

  for (int item = 0; item < ItemsPerThread; ++item)
  {
    data[thread_offset + item] = items[item];
  }
}

template <block_exchange_op Op, int BlockThreads, int ItemsPerThread, bool WarpTimeSlicing, bool InPlace = true, typename T>
void invoke_block_exchange(c2h::device_vector<T>& data)
{
  block_exchange_kernel<Op, BlockThreads, ItemsPerThread, WarpTimeSlicing, InPlace>
    <<<1, BlockThreads>>>(thrust::raw_pointer_cast(data.data()));

  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

template <typename T>
c2h::host_vector<T>
blocked_to_striped_reference(const c2h::host_vector<T>& input, int block_threads, int items_per_thread)
{
  c2h::host_vector<T> output(input.size());
  for (int tid = 0; tid < block_threads; ++tid)
  {
    for (int item = 0; item < items_per_thread; ++item)
    {
      output[(tid * items_per_thread) + item] = input[(item * block_threads) + tid];
    }
  }
  return output;
}

template <typename T>
c2h::host_vector<T>
striped_to_blocked_reference(const c2h::host_vector<T>& input, int block_threads, int items_per_thread)
{
  c2h::host_vector<T> output(input.size());
  for (int tid = 0; tid < block_threads; ++tid)
  {
    for (int item = 0; item < items_per_thread; ++item)
    {
      const int output_offset = (tid * items_per_thread) + item;
      const int input_tid     = output_offset % block_threads;
      const int input_item    = output_offset / block_threads;
      output[output_offset]   = input[(input_tid * items_per_thread) + input_item];
    }
  }
  return output;
}

template <typename T>
c2h::host_vector<T>
blocked_to_warp_striped_reference(const c2h::host_vector<T>& input, int block_threads, int items_per_thread)
{
  constexpr int warp_threads = cub::detail::warp_threads;

  c2h::host_vector<T> output(input.size());
  for (int tid = 0; tid < block_threads; ++tid)
  {
    const int warp_offset = (tid / warp_threads) * warp_threads * items_per_thread;
    const int lane_id     = tid % warp_threads;
    for (int item = 0; item < items_per_thread; ++item)
    {
      output[(tid * items_per_thread) + item] = input[warp_offset + (item * warp_threads) + lane_id];
    }
  }
  return output;
}

template <typename T>
c2h::host_vector<T>
warp_striped_to_blocked_reference(const c2h::host_vector<T>& input, int block_threads, int items_per_thread)
{
  constexpr int warp_threads = cub::detail::warp_threads;

  c2h::host_vector<T> output(input.size());
  for (int tid = 0; tid < block_threads; ++tid)
  {
    const int warp_offset   = (tid / warp_threads) * warp_threads * items_per_thread;
    const int lane_id       = tid % warp_threads;
    const int output_offset = lane_id * items_per_thread;
    for (int item = 0; item < items_per_thread; ++item)
    {
      const int input_tid                     = (output_offset + item) % warp_threads;
      const int input_item                    = (output_offset + item) / warp_threads;
      output[(tid * items_per_thread) + item] = input[warp_offset + (input_tid * items_per_thread) + input_item];
    }
  }
  return output;
}

template <typename T>
c2h::host_vector<T> scatter_to_blocked_reference(const c2h::host_vector<T>& input)
{
  return c2h::host_vector<T>(input.rbegin(), input.rend());
}

template <typename T>
c2h::host_vector<T>
scatter_to_striped_reference(const c2h::host_vector<T>& input, int block_threads, int items_per_thread)
{
  c2h::host_vector<T> output(input.size());
  const int tile_size = block_threads * items_per_thread;
  for (int tid = 0; tid < block_threads; ++tid)
  {
    for (int item = 0; item < items_per_thread; ++item)
    {
      const int output_offset = (tid * items_per_thread) + item;
      const int rank          = (item * block_threads) + tid;
      output[output_offset]   = input[tile_size - 1 - rank];
    }
  }
  return output;
}

template <typename T>
void require_valid_scatter_outputs(
  const c2h::device_vector<T>& output, const c2h::host_vector<T>& input, int block_threads, int items_per_thread)
{
  const c2h::host_vector<T> host_output = output;
  const int tile_size                   = block_threads * items_per_thread;

  for (int tid = 0; tid < block_threads; ++tid)
  {
    for (int item = 0; item < items_per_thread; ++item)
    {
      const int output_offset = (tid * items_per_thread) + item;
      const int rank          = (item * block_threads) + tid;
      const int input_offset  = tile_size - 1 - rank;
      if (input_offset % 2 == 0)
      {
        REQUIRE(host_output[output_offset] == input[input_offset]);
      }
    }
  }
}

// %PARAM% TEST_TYPES types 0:1

#if TEST_TYPES == 0
using types = c2h::type_list<std::int32_t>;
#elif TEST_TYPES == 1
using types = c2h::type_list<std::int64_t>;
#endif

using block_threads     = c2h::enum_type_list<int, 32, 128>;
using items_per_thread  = c2h::enum_type_list<int, 1, 4, 5, 8>;
using warp_time_slicing = c2h::enum_type_list<bool, false, true>;
using in_place          = c2h::enum_type_list<bool, true, false>;

// Warp time-slicing is unsupported for guarded and flagged scatter exchanges:
// https://github.com/NVIDIA/cccl/issues/870
using no_warp_time_slicing = c2h::enum_type_list<bool, false>;

template <typename TestType>
struct params_t
{
  using type = typename c2h::get<0, TestType>;

  static constexpr int block_threads      = c2h::get<1, TestType>::value;
  static constexpr int items_per_thread   = c2h::get<2, TestType>::value;
  static constexpr bool warp_time_slicing = c2h::get<3, TestType>::value;
  static constexpr int tile_size          = block_threads * items_per_thread;
};

CUB_TEST("Block exchange striped to blocked works",
         "[exchange][block]",
         CUB_SMALL,
         types,
         block_threads,
         items_per_thread,
         warp_time_slicing,
         in_place)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> data(params::tile_size);
  c2h::gen(C2H_SEED(1), data);

  const c2h::host_vector<type> input = data;
  const c2h::host_vector<type> expected =
    striped_to_blocked_reference(input, params::block_threads, params::items_per_thread);

  invoke_block_exchange<block_exchange_op::striped_to_blocked,
                        params::block_threads,
                        params::items_per_thread,
                        params::warp_time_slicing,
                        c2h::get<4, TestType>::value>(data);

  REQUIRE(expected == data);
}

CUB_TEST("Block exchange blocked to striped works",
         "[exchange][block]",
         CUB_SMALL,
         types,
         block_threads,
         items_per_thread,
         warp_time_slicing,
         in_place)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> data(params::tile_size);
  c2h::gen(C2H_SEED(1), data);

  const c2h::host_vector<type> input = data;
  const c2h::host_vector<type> expected =
    blocked_to_striped_reference(input, params::block_threads, params::items_per_thread);

  invoke_block_exchange<block_exchange_op::blocked_to_striped,
                        params::block_threads,
                        params::items_per_thread,
                        params::warp_time_slicing,
                        c2h::get<4, TestType>::value>(data);

  REQUIRE(expected == data);
}

CUB_TEST("Block exchange warp-striped to blocked works",
         "[exchange][block]",
         CUB_SMALL,
         types,
         block_threads,
         items_per_thread,
         warp_time_slicing,
         in_place)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> data(params::tile_size);
  c2h::gen(C2H_SEED(1), data);

  const c2h::host_vector<type> input = data;
  const c2h::host_vector<type> expected =
    warp_striped_to_blocked_reference(input, params::block_threads, params::items_per_thread);

  invoke_block_exchange<block_exchange_op::warp_striped_to_blocked,
                        params::block_threads,
                        params::items_per_thread,
                        params::warp_time_slicing,
                        c2h::get<4, TestType>::value>(data);

  REQUIRE(expected == data);
}

CUB_TEST("Block exchange blocked to warp-striped works",
         "[exchange][block]",
         CUB_SMALL,
         types,
         block_threads,
         items_per_thread,
         warp_time_slicing,
         in_place)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> data(params::tile_size);
  c2h::gen(C2H_SEED(1), data);

  const c2h::host_vector<type> input = data;
  const c2h::host_vector<type> expected =
    blocked_to_warp_striped_reference(input, params::block_threads, params::items_per_thread);

  invoke_block_exchange<block_exchange_op::blocked_to_warp_striped,
                        params::block_threads,
                        params::items_per_thread,
                        params::warp_time_slicing,
                        c2h::get<4, TestType>::value>(data);

  REQUIRE(expected == data);
}

CUB_TEST("Block exchange scatter to blocked works in-place",
         "[exchange][block]",
         CUB_SMALL,
         types,
         block_threads,
         items_per_thread,
         warp_time_slicing)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> data(params::tile_size);
  c2h::gen(C2H_SEED(1), data);

  const c2h::host_vector<type> input    = data;
  const c2h::host_vector<type> expected = scatter_to_blocked_reference(input);

  invoke_block_exchange<block_exchange_op::scatter_to_blocked,
                        params::block_threads,
                        params::items_per_thread,
                        params::warp_time_slicing>(data);

  REQUIRE(expected == data);
}

CUB_TEST("Block exchange scatter to striped works in-place",
         "[exchange][block]",
         CUB_SMALL,
         types,
         block_threads,
         items_per_thread,
         warp_time_slicing)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> data(params::tile_size);
  c2h::gen(C2H_SEED(1), data);

  const c2h::host_vector<type> input = data;
  const c2h::host_vector<type> expected =
    scatter_to_striped_reference(input, params::block_threads, params::items_per_thread);

  invoke_block_exchange<block_exchange_op::scatter_to_striped,
                        params::block_threads,
                        params::items_per_thread,
                        params::warp_time_slicing>(data);

  REQUIRE(expected == data);
}

CUB_TEST("Block exchange guarded scatter to striped works in-place",
         "[exchange][block]",
         CUB_SMALL,
         types,
         block_threads,
         items_per_thread,
         no_warp_time_slicing)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> data(params::tile_size);
  c2h::gen(C2H_SEED(1), data);

  const c2h::host_vector<type> input = data;

  invoke_block_exchange<block_exchange_op::scatter_to_striped_guarded,
                        params::block_threads,
                        params::items_per_thread,
                        params::warp_time_slicing>(data);

  require_valid_scatter_outputs(data, input, params::block_threads, params::items_per_thread);
}

CUB_TEST("Block exchange flagged scatter to striped works in-place",
         "[exchange][block]",
         CUB_SMALL,
         types,
         block_threads,
         items_per_thread,
         no_warp_time_slicing)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  c2h::device_vector<type> data(params::tile_size);
  c2h::gen(C2H_SEED(1), data);

  const c2h::host_vector<type> input = data;

  invoke_block_exchange<block_exchange_op::scatter_to_striped_flagged,
                        params::block_threads,
                        params::items_per_thread,
                        params::warp_time_slicing>(data);

  require_valid_scatter_outputs(data, input, params::block_threads, params::items_per_thread);
}

CUB_TEST_CASE("BlockExchange::TempStorage can be the value type of a device vector", "[exchange][block]", CUB_SMALL)
{
  // constructing the vector launches kernels templated on TempStorage, and nvcc rejects private types as template
  // arguments of kernels, so TempStorage must only name public types
  c2h::device_vector<cub::BlockExchange<int, 64, 2>::TempStorage> storage_0(1);
  c2h::device_vector<cub::BlockExchange<int, 64, 2, true>::TempStorage> storage_1(1);
  SUCCEED();
}
