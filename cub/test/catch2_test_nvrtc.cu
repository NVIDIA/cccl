// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/util_device.cuh>

#include <cstddef>
#include <memory>
#include <string>

#include <cuda.h>
#include <nvrtc.h>
#include <nvrtc_args.h>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

CUB_TEST_CASE("Test nvrtc", "[test][nvrtc]", CUB_SMALL)
{
  nvrtcProgram prog{};

  const char* src  = R"asdf(
    #include <cub/agent/agent_adjacent_difference.cuh>
    #include <cub/agent/agent_batch_memcpy.cuh>
    #include <cub/agent/agent_for.cuh>
    #include <cub/agent/agent_histogram.cuh>
    #include <cub/agent/agent_merge.cuh>
    #include <cub/agent/agent_merge_sort.cuh>
    #include <cub/agent/agent_radix_sort_downsweep.cuh>
    #include <cub/agent/agent_radix_sort_histogram.cuh>
    #include <cub/agent/agent_radix_sort_onesweep.cuh>
    #include <cub/agent/agent_radix_sort_upsweep.cuh>
    #include <cub/agent/agent_reduce_by_key.cuh>
    #include <cub/agent/agent_reduce.cuh>
    #include <cub/agent/agent_rle.cuh>
    #include <cub/agent/agent_scan_by_key.cuh>
    #include <cub/agent/agent_scan.cuh>
    #include <cub/agent/agent_segmented_radix_sort.cuh>
    #include <cub/agent/agent_select_if.cuh>
    #include <cub/agent/agent_sub_warp_merge_sort.cuh>
    #include <cub/agent/agent_three_way_partition.cuh>
    #include <cub/agent/agent_unique_by_key.cuh>
    #include <cub/agent/single_pass_scan_operators.cuh>
    #include <cub/block/block_adjacent_difference.cuh>
    #include <cub/block/block_discontinuity.cuh>
    #include <cub/block/block_exchange.cuh>
    #include <cub/block/block_histogram.cuh>
    #include <cub/block/block_load.cuh>
    #include <cub/block/block_store.cuh>
    #include <cub/block/block_merge.cuh>
    #include <cub/block/block_merge_sort.cuh>
    #include <cub/block/block_radix_rank.cuh>
    #include <cub/block/block_radix_sort.cuh>
    #include <cub/block/block_raking_layout.cuh>
    #include <cub/block/block_reduce.cuh>
    #include <cub/block/block_run_length_decode.cuh>
    #include <cub/block/block_scan.cuh>
    #include <cub/block/block_shuffle.cuh>
    #include <cub/block/block_store.cuh>
    #include <cub/block/radix_rank_sort_operations.cuh>
    #include <cub/detail/align_bytes.cuh>
    #include <cub/device/dispatch/kernels/kernel_reduce.cuh>
    #include <cub/device/dispatch/kernels/kernel_for_each.cuh>
    #include <cub/device/dispatch/kernels/kernel_scan.cuh>
    #include <cub/device/dispatch/kernels/kernel_merge_sort.cuh>
    #include <cub/device/dispatch/kernels/kernel_segmented_reduce.cuh>
    #include <cub/device/dispatch/kernels/kernel_radix_sort.cuh>
    #include <cub/device/dispatch/kernels/kernel_unique_by_key.cuh>
    #include <cub/device/dispatch/kernels/kernel_transform.cuh>
    #include <cub/device/dispatch/kernels/kernel_histogram.cuh>
    #include <cub/device/dispatch/kernels/kernel_segmented_sort.cuh>
    #include <cub/iterator/arg_index_input_iterator.cuh>
    #include <cub/iterator/cache_modified_input_iterator.cuh>
    #include <cub/iterator/cache_modified_output_iterator.cuh>
    #include <cub/iterator/tex_obj_input_iterator.cuh>
    #include <cub/thread/thread_load.cuh>
    #include <cub/thread/thread_operators.cuh>
    #include <cub/thread/thread_reduce.cuh>
    #include <cub/thread/thread_scan.cuh>
    #include <cub/thread/thread_sort.cuh>
    #include <cub/thread/thread_store.cuh>
    #include <cub/warp/warp_bitonic_topk.cuh>
    #include <cub/warp/warp_reduce.cuh>
    #include <cub/warp/warp_scan.cuh>
    #include <cub/warp/warp_exchange.cuh>
    #include <cub/warp/warp_load.cuh>
    #include <cub/warp/warp_store.cuh>
    #include <cub/warp/warp_merge_sort.cuh>
    #include <cub/warp/warp_bitonic_sort.cuh>
    #include <cub/warp/warp_reduce_batched.cuh>
    #include <cub/warp/warp_shuffle_sort.cuh>
    #include <cub/util_arch.cuh>
    #include <cub/util_cpp_dialect.cuh>
    #include <cub/util_debug.cuh>
    #include <cub/util_device.cuh>
    #include <cub/util_macro.cuh>
    #include <cub/util_math.cuh>
    #include <cub/util_namespace.cuh>
    #include <cub/util_policy_wrapper_t.cuh>
    #include <cub/util_ptx.cuh>
    #include <cub/util_temporary_storage.cuh>
    #include <cub/util_type.cuh>
    #include <cub/util_vsmem.cuh>

    #include <cuda/memory>

    #include <thrust/detail/raw_reference_cast.h>
    #include <thrust/iterator/constant_iterator.h>
    #include <thrust/iterator/counting_iterator.h>
    #include <thrust/iterator/discard_iterator.h>
    #include <thrust/iterator/permutation_iterator.h>
    #include <thrust/iterator/reverse_iterator.h>
    #include <thrust/iterator/tabulate_output_iterator.h>
    #include <thrust/iterator/transform_input_output_iterator.h>
    #include <thrust/iterator/transform_iterator.h>
    #include <thrust/iterator/transform_output_iterator.h>
    #include <thrust/iterator/zip_iterator.h>

    // Windows NVRTC defines only _WIN64 and uses 32-bit long.
    static_assert(cub::detail::AlignBytes<long2>::ALIGN_BYTES == alignof(long2));
    static_assert(cub::detail::AlignBytes<ulong2>::ALIGN_BYTES == alignof(ulong2));
    static_assert(alignof(cub::detail::AlignBytes<long2>::Type) == alignof(long2));
    static_assert(alignof(cub::detail::AlignBytes<ulong2>::Type) == alignof(ulong2));

    __device__ void initialize_merge_keys(int* keys, int threads)
    {
      const int tid = static_cast<int>(threadIdx.x);
      keys[tid] = tid * 2;
      keys[threads + tid] = (tid * 2) + 1;
      if (tid == 0)
      {
        keys[threads * 2] = 0;
      }
      ::__syncthreads();
    }

    __device__ void check_merge_output(const int* result, bool shared_output, int items_per_thread, int* errors)
    {
      const int tid = static_cast<int>(threadIdx.x);
      if (shared_output && !cuda::device::is_address_from(result, cuda::device::address_space::shared))
      {
        ::atomicAdd(errors, 1);
      }
      for (int item = 0; item < items_per_thread; ++item)
      {
        const int rank = (tid * items_per_thread) + item;
        if (result[shared_output ? rank : item] != rank)
        {
          ::atomicAdd(errors, 1);
        }
      }
    }

    template <cub::BlockMergeAlgorithm Algorithm>
    __device__ void test_block_merge(int* input, int* errors)
    {
      constexpr int threads = 128;
      constexpr int items_per_thread = 2;
      constexpr int tile_size = threads * items_per_thread;
      constexpr int num_runs = 2;
      using block_merge_t = cub::BlockMerge<int, threads, items_per_thread, num_runs, Algorithm>;
      __shared__ typename block_merge_t::TempStorage storage;
      __shared__ int keys[tile_size + 1];
      __shared__ int offsets[num_runs + 1];
      const int tid = static_cast<int>(threadIdx.x);
      if (tid <= num_runs)
      {
        offsets[tid] = tid * threads;
      }

      // Mutable shared input uses the caller's keys directly and returns blocked register output.
      ::initialize_merge_keys(keys, threads);
      int items[items_per_thread];
      block_merge_t{storage}.Merge(keys, offsets, num_runs, items);
      ::check_merge_output(items, false, items_per_thread, errors);
      ::__syncthreads(); // Finish reading before reusing the input or temporary storage.

      // Const shared input is staged into private storage and remains unchanged.
      ::initialize_merge_keys(keys, threads);
      const int* merged = block_merge_t{}.MergeToShared(static_cast<const int*>(keys), offsets, num_runs);
      ::check_merge_output(merged, true, items_per_thread, errors);
      if (keys[tid] != tid * 2 || keys[threads + tid] != (tid * 2) + 1)
      {
        ::atomicAdd(errors, 1);
      }
      ::__syncthreads(); // Finish reading before reusing the input or temporary storage.

      // Const global input is staged into caller-provided storage.
      block_merge_t{storage}.Merge(static_cast<const int*>(input), offsets, num_runs, items);
      ::check_merge_output(items, false, items_per_thread, errors);
      ::__syncthreads(); // Finish reading before reusing the input or temporary storage.

      // Mutable global input is also preserved, and shared output resides in private storage.
      merged = block_merge_t{}.MergeToShared(input, offsets, num_runs);
      ::check_merge_output(merged, true, items_per_thread, errors);
      for (int item = 0; item < items_per_thread; ++item)
      {
        const int rank = (tid * items_per_thread) + item;
        if (input[rank] != rank)
        {
          ::atomicAdd(errors, 1);
        }
      }
      if (tid <= num_runs && offsets[tid] != tid * threads)
      {
        ::atomicAdd(errors, 1);
      }
      ::__syncthreads(); // Finish reading before reusing the input or temporary storage.
    }

    extern "C" __global__ void kernel(int *ptr, int *errors)
    {
      constexpr int items_per_thread = 4;
      constexpr int threads_per_block = 128;
      using warp_load_t = cub::WarpLoad<int, items_per_thread>;
      using warp_load_storage_t = warp_load_t::TempStorage;

      using warp_exchange_t = cub::WarpExchange<int, items_per_thread>;
      using warp_exchange_storage_t = warp_exchange_t::TempStorage;

      using warp_reduce_t = cub::WarpReduce<int>;
      using warp_reduce_storage_t = warp_reduce_t::TempStorage;

      using warp_merge_sort_t = cub::WarpMergeSort<int, items_per_thread>;
      using warp_merge_sort_storage_t = warp_merge_sort_t::TempStorage;

      using warp_scan_t = cub::WarpScan<int>;
      using warp_scan_storage_t = warp_scan_t::TempStorage;

      constexpr int non_pow2_warp_threads = 9;
      using warp_scan_non_pow2_t = cub::WarpScan<int, non_pow2_warp_threads>;
      using warp_scan_non_pow2_storage_t = warp_scan_non_pow2_t::TempStorage;

      constexpr int num_batches = 4;
      using warp_reduce_batched_t = cub::WarpReduceBatched<int, num_batches>;
      using warp_reduce_batched_storage_t = warp_reduce_batched_t::TempStorage;

      using warp_store_t = cub::WarpStore<int, items_per_thread>;
      using warp_store_storage_t = warp_store_t::TempStorage;

      using warp_bitonic_sort_t = cub::detail::WarpBitonicSort<int, items_per_thread>;
      using warp_bitonic_sort_storage_t = warp_bitonic_sort_t::TempStorage;

      __shared__ warp_load_storage_t warp_load_storage;
      __shared__ warp_exchange_storage_t warp_exchange_storage;
      __shared__ warp_reduce_storage_t warp_reduce_storage;
      __shared__ warp_merge_sort_storage_t warp_merge_sort_storage;
      __shared__ warp_scan_storage_t warp_scan_storage;
      __shared__ warp_scan_non_pow2_storage_t warp_scan_non_pow2_storage;
      __shared__ warp_reduce_batched_storage_t warp_reduce_batched_storage;
      __shared__ warp_store_storage_t warp_store_storage;
      __shared__ warp_bitonic_sort_storage_t warp_bitonic_sort_storage;

      int items[items_per_thread];
      if (threadIdx.x < 32)
      {
        // Test warp load
        warp_load_t(warp_load_storage).Load(ptr, items);

        for (int i = 0; i < items_per_thread; i++)
        {
          if (items[i] != (i + threadIdx.x * items_per_thread))
          {
            atomicAdd(errors, 1);
          }
        }

        // Test warp exchange
        warp_exchange_t(warp_exchange_storage).BlockedToStriped(items, items);

        for (int i = 0; i < items_per_thread; i++)
        {
          if (items[i] != (i * 32 + threadIdx.x))
          {
            atomicAdd(errors, 1);
          }
        }

        // Test warp bitonic top-k: every overload selects the 64 smallest of the reversed keys (striped arrangement)
        // in ascending order. The overloads that take valid_items only see the first 100 keys, 127 down to 28.
        // Two items per thread are retained, so both the one-item and the multi-item sorting network are compiled.
        constexpr int max_k = 64;
        constexpr int topk_valid_items = 100;
        constexpr int topk_oob_default = 0x7fffffff;
        using warp_bitonic_topk_t = cub::detail::WarpBitonicTopK<int, max_k>;
        using warp_bitonic_topk_pairs_t = cub::detail::WarpBitonicTopK<int, max_k, 32, int>;
        __shared__ warp_bitonic_topk_t::TempStorage warp_bitonic_topk_storage;
        __shared__ warp_bitonic_topk_pairs_t::TempStorage warp_bitonic_topk_pairs_storage;
        const warp_bitonic_topk_t topk(warp_bitonic_topk_storage);
        const warp_bitonic_topk_pairs_t topk_pairs(warp_bitonic_topk_pairs_storage);
        for (int overload = 0; overload < 6; overload++)
        {
          int topk_keys[items_per_thread];
          int topk_values[items_per_thread];
          for (int i = 0; i < items_per_thread; i++)
          {
            topk_keys[i] = (32 * items_per_thread - 1) - (i * 32 + threadIdx.x);
            topk_values[i] = -topk_keys[i];
          }
          switch (overload)
          {
            case 0:
              topk.TopK(topk_keys, ::cuda::std::less<>{}, max_k);
              break;
            case 1:
              topk.TopK(topk_keys, ::cuda::std::less<>{}, max_k, topk_valid_items);
              break;
            case 2:
              topk.TopK(topk_keys, ::cuda::std::less<>{}, max_k, topk_valid_items, topk_oob_default);
              break;
            case 3:
              topk_pairs.TopK(topk_keys, topk_values, ::cuda::std::less<>{}, max_k);
              break;
            case 4:
              topk_pairs.TopK(topk_keys, topk_values, ::cuda::std::less<>{}, max_k, topk_valid_items);
              break;
            default:
              topk_pairs.TopK(
                topk_keys, topk_values, ::cuda::std::less<>{}, max_k, topk_valid_items, topk_oob_default);
          }
          const int smallest_key = overload % 3 == 0 ? 0 : 32 * items_per_thread - topk_valid_items;
          for (int i = 0; i < max_k / 32; i++)
          {
            const int expected_key = smallest_key + i * 32 + threadIdx.x;
            if (topk_keys[i] != expected_key || (overload >= 3 && topk_values[i] != -expected_key))
            {
              atomicAdd(errors, 1);
            }
          }
        }

        // Test warp reduce
        const int sum = warp_reduce_t(warp_reduce_storage).Sum(items[0]);
        if (threadIdx.x == 0)
        {
          if (sum != (32 * (32 - 1) / 2))
          {
            atomicAdd(errors, 1);
          }
        }

        // Test a partial warp reduction with a 16-bit accumulator.
        constexpr int logical_warp_threads = 16;
        constexpr int valid_items = logical_warp_threads - 1;
        using short_warp_reduce_t = cub::WarpReduce<short, logical_warp_threads>;
        __shared__ short_warp_reduce_t::TempStorage short_warp_reduce_storage[32 / logical_warp_threads];
        const short partial_sum =
          short_warp_reduce_t(short_warp_reduce_storage[threadIdx.x / logical_warp_threads])
            .Sum(static_cast<short>(items[0]), valid_items);
        if (threadIdx.x == 0 && partial_sum != valid_items * (valid_items - 1) / 2)
        {
          atomicAdd(errors, 1);
        }

        // Test warp scan
        int prefix_sum{};
        warp_scan_t(warp_scan_storage).InclusiveSum(items[0], prefix_sum);
        if (prefix_sum != (threadIdx.x * (threadIdx.x + 1) / 2))
        {
          atomicAdd(errors, 1);
        }

        // Test partial warp scan of a non-power-of-two logical warp, which only spans the leading lanes
        if (threadIdx.x < non_pow2_warp_threads)
        {
          constexpr int scan_valid_items = 5;
          int partial_prefix_sum = -1;
          warp_scan_non_pow2_t(warp_scan_non_pow2_storage).InclusiveScanPartial(
            items[0], partial_prefix_sum, [](int a, int b) { return a + b; }, scan_valid_items);
          const int expected_prefix_sum =
            threadIdx.x < scan_valid_items ? static_cast<int>(threadIdx.x * (threadIdx.x + 1) / 2) : -1;
          if (partial_prefix_sum != expected_prefix_sum)
          {
            atomicAdd(errors, 1);
          }
        }

        // Test batched warp reduce
        const int batch_inputs[num_batches] = {1, 2, 3, 4};
        int batch_sums[1]{};
        warp_reduce_batched_t(warp_reduce_batched_storage).SumToStriped(batch_inputs, batch_sums);
        if (threadIdx.x < num_batches)
        {
          if (batch_sums[0] != 32 * static_cast<int>(threadIdx.x + 1))
          {
            atomicAdd(errors, 1);
          }
        }

        // Test warp merge sort
        warp_merge_sort_t(warp_merge_sort_storage).Sort(
          items,
          [](int a, int b) { return a < b; });

        for (int i = 0; i < items_per_thread; i++)
        {
          if (items[i] != (i + threadIdx.x * items_per_thread))
          {
            atomicAdd(errors, 1);
          }
        }

        // Test warp bitonic sort of all items, then of the first 100 items (striped arrangement)
        int bitonic_keys[items_per_thread];
        for (int i = 0; i < items_per_thread; i++)
        {
          bitonic_keys[i] = (32 * items_per_thread - 1) - (i * 32 + threadIdx.x);
        }
        warp_bitonic_sort_t(warp_bitonic_sort_storage).Sort(bitonic_keys, ::cuda::std::less<>{});
        for (int i = 0; i < items_per_thread; i++)
        {
          if (bitonic_keys[i] != (i * 32 + threadIdx.x))
          {
            atomicAdd(errors, 1);
          }
        }

        constexpr int bitonic_valid_items = 100;
        for (int i = 0; i < items_per_thread; i++)
        {
          bitonic_keys[i] = (32 * items_per_thread - 1) - (i * 32 + threadIdx.x);
        }
        warp_bitonic_sort_t(warp_bitonic_sort_storage).Sort(bitonic_keys, ::cuda::std::less<>{}, bitonic_valid_items);
        for (int i = 0; i < items_per_thread; i++)
        {
          const int idx = i * 32 + threadIdx.x;
          if (idx < bitonic_valid_items && bitonic_keys[i] != (32 * items_per_thread - bitonic_valid_items) + idx)
          {
            atomicAdd(errors, 1);
          }
        }

        // Test warp shuffle sort
        // Re-sort reversed blocked keys to instantiate and exercise the
        // stateless shuffle primitive through NVRTC as well.
        for (int i = 0; i < items_per_thread; i++)
        {
          items[i] = 32 * items_per_thread - 1 - (threadIdx.x * items_per_thread + i);
        }
        cub::detail::WarpShuffleSort<int, items_per_thread>{}.Sort(
          items, [](int a, int b) { return a < b; });
        for (int i = 0; i < items_per_thread; i++)
        {
          if (items[i] != (i + threadIdx.x * items_per_thread))
          {
            atomicAdd(errors, 1);
          }
        }

        // Test warp store
        warp_store_t(warp_store_storage).Store(ptr, items);
      }
      ::__syncthreads();

      using block_load_t = cub::BlockLoad<int, threads_per_block, items_per_thread>;
      using block_load_storage_t = block_load_t::TempStorage;

      using block_exchange_t = cub::BlockExchange<int, threads_per_block, items_per_thread>;
      using block_exchange_storage_t = block_exchange_t::TempStorage;

      using block_reduce_t = cub::BlockReduce<int, threads_per_block>;
      using block_reduce_storage_t = block_reduce_t::TempStorage;

      using block_scan_t = cub::BlockScan<int, threads_per_block>;
      using block_scan_storage_t = block_scan_t::TempStorage;

      using block_radix_sort_t = cub::BlockRadixSort<int, threads_per_block, items_per_thread>;
      using block_radix_sort_storage_t = block_radix_sort_t::TempStorage;

      using block_store_t = cub::BlockStore<int, threads_per_block, items_per_thread>;
      using block_store_storage_t = block_store_t::TempStorage;

      // Radix sort upsweep pass over the 4 lowest bits
      using radix_sort_upsweep_policy_t =
        cub::detail::agent_radix_sort_upsweep_policy<threads_per_block, items_per_thread, int, cub::LOAD_DEFAULT, 4>;
      using radix_sort_upsweep_t = cub::detail::radix_sort::AgentRadixSortUpsweep<radix_sort_upsweep_policy_t, int, int>;
      using radix_sort_upsweep_storage_t = radix_sort_upsweep_t::TempStorage;

      __shared__ block_load_storage_t block_load_storage;
      __shared__ block_exchange_storage_t block_exchange_storage;
      __shared__ block_reduce_storage_t block_reduce_storage;
      __shared__ block_scan_storage_t block_scan_storage;
      __shared__ block_radix_sort_storage_t block_radix_sort_storage;
      __shared__ block_store_storage_t block_store_storage;
      __shared__ radix_sort_upsweep_storage_t radix_sort_upsweep_storage;

      // Test block load
      block_load_t(block_load_storage).Load(ptr, items);

      for (int i = 0; i < items_per_thread; i++)
      {
        if (items[i] != (i + threadIdx.x * items_per_thread))
        {
          atomicAdd(errors, 1);
        }
      }

      ::test_block_merge<cub::BlockMergeAlgorithm::PING_PONG>(ptr, errors);
      ::test_block_merge<cub::BlockMergeAlgorithm::REGISTER_STAGED>(ptr, errors);

      // Test radix sort upsweep: each of the 16 digits occurs 32 times in the 4 lowest bits of 0, ..., 511
      radix_sort_upsweep_t radix_sort_upsweep(radix_sort_upsweep_storage, ptr, 0, 4);
      radix_sort_upsweep.ProcessRegion(0, items_per_thread * threads_per_block);
      __syncthreads();
      int digit_counts[1];
      radix_sort_upsweep.ExtractCounts(digit_counts);
      if (threadIdx.x < 16 && digit_counts[0] != items_per_thread * threads_per_block / 16)
      {
        atomicAdd(errors, 1);
      }

      // Test block exchange
      block_exchange_t(block_exchange_storage).BlockedToStriped(items, items);

      for (int i = 0; i < items_per_thread; i++)
      {
        if (items[i] != (i * threads_per_block + threadIdx.x))
        {
          atomicAdd(errors, 1);
        }
      }

      // Test block reduce
      const int sum = block_reduce_t(block_reduce_storage).Sum(items[0]);
      if (threadIdx.x == 0)
      {
        if (sum != (threads_per_block * (threads_per_block - 1) / 2))
        {
          atomicAdd(errors, 1);
        }
      }

      // Test block scan
      int prefix_sum{};
      block_scan_t(block_scan_storage).InclusiveSum(items[0], prefix_sum);
      if (prefix_sum != (threadIdx.x * (threadIdx.x + 1) / 2))
      {
        atomicAdd(errors, 1);
      }

      // Test block radix sort
      block_radix_sort_t(block_radix_sort_storage).SortDescending(items);

      // Test block store
      block_store_t(block_store_storage).Store(ptr, items);

      // Test thrust::raw_reference_cast on a zip iterator reference, as used by CUB's transform kernel
      const auto zip_refs =
        thrust::raw_reference_cast(thrust::make_zip_iterator(ptr, ptr + threads_per_block)[threadIdx.x]);
      if (&::cuda::std::get<0>(zip_refs) != ptr + threadIdx.x
          || &::cuda::std::get<1>(zip_refs) != ptr + threads_per_block + threadIdx.x)
      {
        atomicAdd(errors, 1);
      }
    }
)asdf";
  const char* name = "test";

  REQUIRE(NVRTC_SUCCESS == nvrtcCreateProgram(&prog, src, name, 0, nullptr, nullptr));

  int ptx_version{};
  REQUIRE(cudaSuccess == cub::PtxVersion(ptx_version));
  const std::string arch = std::string("-arch=sm_") + std::to_string(ptx_version / 10);
  const std::string std  = std::string("-std=c++") + std::to_string(_CCCL_STD_VER - 2000);

  constexpr int num_includes = 6;
  // NOLINTNEXTLINE(misc-const-correctness)
  const char* includes[num_includes] = {
    NVRTC_CUB_PATH, NVRTC_THRUST_PATH, NVRTC_LIBCUDACXX_PATH, NVRTC_CTK_PATH, arch.c_str(), std.c_str()};

  std::size_t log_size{};
  const nvrtcResult compile_result = nvrtcCompileProgram(prog, num_includes, includes);

  REQUIRE(NVRTC_SUCCESS == nvrtcGetProgramLogSize(prog, &log_size));

  const std::unique_ptr<char[]> log{new char[log_size]};
  REQUIRE(NVRTC_SUCCESS == nvrtcGetProgramLog(prog, log.get()));
  INFO("nvrtc log = " << log.get());
  REQUIRE(NVRTC_SUCCESS == compile_result);

  std::size_t code_size{};
  REQUIRE(NVRTC_SUCCESS == nvrtcGetCUBINSize(prog, &code_size));

  const std::unique_ptr<char[]> code{new char[code_size]};
  REQUIRE(NVRTC_SUCCESS == nvrtcGetCUBIN(prog, code.get()));
  REQUIRE(NVRTC_SUCCESS == nvrtcDestroyProgram(&prog));

  CUcontext context{};
  CUdevice device{};
  CUmodule module{};
  CUfunction kernel{};

  REQUIRE(CUDA_SUCCESS == cuInit(0));
  REQUIRE(CUDA_SUCCESS == cuDeviceGet(&device, 0));
  REQUIRE(CUDA_SUCCESS == cuDevicePrimaryCtxRetain(&context, device));
  REQUIRE(CUDA_SUCCESS == cuCtxSetCurrent(context));
  REQUIRE(CUDA_SUCCESS == cuModuleLoadDataEx(&module, code.get(), 0, nullptr, nullptr));
  REQUIRE(CUDA_SUCCESS == cuModuleGetFunction(&kernel, module, "kernel"));

  // Generate input for execution, and create output buffers.
  constexpr int threads_in_block = 128;
  constexpr int items_per_thread = 4;
  constexpr int tile_size        = threads_in_block * items_per_thread;

  CUdeviceptr d_ptr{};
  REQUIRE(CUDA_SUCCESS == cuMemAlloc(&d_ptr, tile_size * sizeof(int)));

  CUdeviceptr d_err{};
  REQUIRE(CUDA_SUCCESS == cuMemAlloc(&d_err, sizeof(int)));

  int h_ptr[tile_size];
  for (int i = 0; i < tile_size; i++)
  {
    h_ptr[i] = i;
  }
  REQUIRE(CUDA_SUCCESS == cuMemcpyHtoD(d_ptr, h_ptr, tile_size * sizeof(int)));

  int h_err{0};
  REQUIRE(CUDA_SUCCESS == cuMemcpyHtoD(d_err, &h_err, sizeof(int)));

  void* args[] = {&d_ptr, &d_err};

  REQUIRE(CUDA_SUCCESS == cuLaunchKernel(kernel, 1, 1, 1, threads_in_block, 1, 1, 0, nullptr, args, nullptr));
  REQUIRE(CUDA_SUCCESS == cuCtxSynchronize());
  REQUIRE(CUDA_SUCCESS == cuMemcpyDtoH(h_ptr, d_ptr, tile_size * sizeof(int)));
  REQUIRE(CUDA_SUCCESS == cuMemcpyDtoH(&h_err, d_err, sizeof(int)));

  REQUIRE(h_err == 0);
  for (int i = 0; i < tile_size; i++)
  {
    const int actual   = h_ptr[i];
    const int expected = tile_size - i - 1;
    REQUIRE(actual == expected);
  }

  REQUIRE(CUDA_SUCCESS == cuMemFree(d_ptr));
  REQUIRE(CUDA_SUCCESS == cuMemFree(d_err));
  REQUIRE(CUDA_SUCCESS == cuModuleUnload(module));
  REQUIRE(CUDA_SUCCESS == cuDevicePrimaryCtxRelease(device));
}
