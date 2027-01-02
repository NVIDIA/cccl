// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/block/block_load.cuh>
#include <cub/detail/cub_vector.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_namespace.cuh>

#include <thrust/detail/raw_reference_cast.h>
#include <thrust/type_traits/is_contiguous_iterator.h>

#include <cuda/__memory/is_aligned.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__atomic/order.h>
#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__memory/is_sufficiently_aligned.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_pointer.h>

#if !_CCCL_HAS_NV_ATOMIC_BUILTINS()
#  include <cuda/atomic>
#endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()

CUB_NAMESPACE_BEGIN
namespace detail::find
{
template <int ThreadsPerBlock,
          int ItemsPerThread,
          int VecSize,
          CacheLoadModifier LoadModifier,
          typename InputIteratorT,
          typename OffsetT,
          typename PredicateT,
          bool BatchAdjacent = false>
struct agent_t
{
  // The input value type
  using InputT = typename ::cuda::std::iterator_traits<InputIteratorT>::value_type;

  // vectorized loads require a power-of-two vector size supported by CubVector
  static_assert(VecSize == 1 || VecSize == 2 || VecSize == 4, "FindIfPolicy: vec_size must be 1, 2 or 4");

  // Vector type of InputT for data movement
  using VectorT = typename CubVector<InputT, VecSize>::Type;

  static constexpr int tile_size = ThreadsPerBlock * ItemsPerThread;

  // Can vectorize according to the policy if the input iterator is a native pointer to a primitive type
  static constexpr bool attempt_vectorization =
    (VecSize > 1) && (ItemsPerThread % VecSize == 0) && (THRUST_NS_QUALIFIER::is_contiguous_iterator_v<InputIteratorT>)
    && ::cuda::is_trivially_copyable_v<InputT>;

  static constexpr CacheLoadModifier load_modifier = LoadModifier;

  // Shared memory type required by this thread block
  struct _TempStorage
  {
    OffsetT global_result;
    OffsetT block_result;
  };

  // Alias wrapper allowing storage to be unioned
  using TempStorage = Uninitialized<_TempStorage>;

  _TempStorage& temp_storage;
  InputIteratorT d_in;
  PredicateT predicate;
  OffsetT* found_pos_ptr;
  OffsetT num_items;

  template <typename Iterator = InputIteratorT, bool CanVectorize = attempt_vectorization>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE bool is_aligned_and_full_tile(OffsetT tile_offset)
  {
    if constexpr (CanVectorize)
    {
      static_assert(::cuda::std::is_pointer_v<Iterator>);

      // Retrieve the value type from the iterator to determine the vector type
      using InputT  = typename ::cuda::std::iterator_traits<Iterator>::value_type;
      using VectorT = typename CubVector<InputT, VecSize>::Type;

      const bool full_tile = (tile_offset + tile_size) <= num_items;

      // Check alignment at the actual load position (d_in + tile_offset)
      return full_tile && ::cuda::std::is_sufficiently_aligned<alignof(VectorT)>(d_in + tile_offset);
    }
    else
    {
      return false;
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE bool ConsumeTile(OffsetT tile_offset, ::cuda::std::true_type /*CAN_VECTORIZE*/)
  {
    using InputT = typename ::cuda::std::iterator_traits<InputIteratorT>::value_type;

    alignas(InputT) unsigned char input_bytes[ItemsPerThread * sizeof(InputT)];
    auto& input_items = *reinterpret_cast<InputT(*)[ItemsPerThread]>(input_bytes);
    // is_aligned_and_full_tile checked that the tile is aligned to VectorT
    _CUB::detail::load_direct_striped_vectorized_aligned<ThreadsPerBlock, VecSize, LoadModifier>(
      static_cast<int>(threadIdx.x), d_in + tile_offset, input_items);

    for (int i = 0; i < ItemsPerThread; ++i)
    {
      OffsetT nth_vector_of_thread = i / VecSize;
      OffsetT element_in_vector    = i % VecSize;
      OffsetT vector_of_tile       = (nth_vector_of_thread * ThreadsPerBlock) + threadIdx.x;

      OffsetT index = tile_offset + (vector_of_tile * VecSize) + element_in_vector;

      if (index < num_items && predicate(input_items[i]))
      {
        ::atomicMin(&temp_storage.block_result, index);
        // every thread goes over multiple elements per thread for every tile. If a thread finds a local minimum it
        // doesn't need to proceed further (inner early exit).
        return true;
      }
    }

    return false;
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE bool consume_full_adjacent_tile(OffsetT tile_offset)
  {
    static_assert(ItemsPerThread <= 32);
    // Every index in the first stripe precedes every index in the remaining stripes.
    // A matching warp can publish its earliest inversion once and skip the remaining loads.
    const auto first = tile_offset + threadIdx.x;
    const auto hits  = ::__ballot_sync(0xffffffffu, predicate(THRUST_NS_QUALIFIER::raw_reference_cast(d_in[first])));
    if (hits != 0)
    {
      if (threadIdx.x % 32 == 0)
      {
        ::atomicMin(&temp_storage.block_result, first + (::__ffs(static_cast<int>(hits)) - 1));
      }
      return true;
    }

    // Independent comparisons expose the loads for the whole tile to the scheduler.
    // Striped indices increase with the bit position, so the lowest set bit wins.
    unsigned int matches = 0;
#pragma unroll
    for (int item = 1; item < ItemsPerThread; ++item)
    {
      const auto index = tile_offset + threadIdx.x + item * ThreadsPerBlock;
      matches |= static_cast<unsigned int>(predicate(THRUST_NS_QUALIFIER::raw_reference_cast(d_in[index]))) << item;
    }
    if (matches != 0)
    {
      const auto index = tile_offset + threadIdx.x + (::__ffs(static_cast<int>(matches)) - 1) * ThreadsPerBlock;
      ::atomicMin(&temp_storage.block_result, index);
      return true;
    }
    return false;
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE bool ConsumeTile(OffsetT tile_offset, ::cuda::std::false_type /*CAN_VECTORIZE*/)
  {
    if constexpr (BatchAdjacent && ItemsPerThread <= 32)
    {
      if (num_items - tile_offset >= tile_size)
      {
        return consume_full_adjacent_tile(tile_offset);
      }
    }

    for (int i = 0; i < ItemsPerThread; ++i)
    {
      const auto index = tile_offset + threadIdx.x + (i * blockDim.x);
      if (index < num_items)
      {
        // using raw_reference_cast and passing directly to predicate should avoid creating a copy, and thus prevent
        // bugs like: http://github.com/NVIDIA/cccl/issues/3591
        if (predicate(THRUST_NS_QUALIFIER::raw_reference_cast(d_in[index])))
        {
          ::atomicMin(&temp_storage.block_result, index);
          return true;
        }
      }
    }

    return false;
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Process()
  {
    if (threadIdx.x == 0)
    {
      temp_storage.block_result = num_items;
    }
    // The barrier after the global minimum load also publishes block_result.
    if constexpr (!BatchAdjacent)
    {
      __syncthreads();
    }

    // use a grid strided loop
    OffsetT grid_stride = static_cast<OffsetT>(tile_size) * static_cast<OffsetT>(gridDim.x);
    for (OffsetT tile_offset = static_cast<OffsetT>(blockIdx.x) * static_cast<OffsetT>(tile_size);
         tile_offset < num_items;
         tile_offset += grid_stride)
    {
      // Only one thread reads atomically and propagates it to other threads of the block through shared memory
      if (threadIdx.x == 0)
      {
#if _CCCL_HAS_NV_ATOMIC_BUILTINS()
        // __nv_atomic_load is a compiler build-in and compiles a lot faster
        __nv_atomic_load(found_pos_ptr, &temp_storage.global_result, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
        temp_storage.global_result = ::cuda::atomic_ref<OffsetT, ::cuda::std::thread_scope_device>{*found_pos_ptr}.load(
          ::cuda::std::memory_order_relaxed);
#endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
      }
      __syncthreads();

      // early exit
      if (temp_storage.global_result < tile_offset)
      {
        return;
      }

      const bool found_thread =
        is_aligned_and_full_tile(tile_offset)
          ? ConsumeTile(tile_offset, ::cuda::std::bool_constant<attempt_vectorization>{})
          : ConsumeTile(tile_offset, ::cuda::std::false_type{});

      const bool found_block = ::__syncthreads_or(found_thread);
      if (found_block)
      {
        // our block found it, update global position and exit
        if (threadIdx.x == 0 && temp_storage.block_result < num_items)
        {
          ::atomicMin(found_pos_ptr, temp_storage.block_result);
        }
        return;
      }
    }
  }
};
} // namespace detail::find

CUB_NAMESPACE_END
