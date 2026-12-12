// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2018, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

/**
 * \file
 * Callback operator types for supplying BlockScan prefixes
 */

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/iket_support.cuh>
#include <cub/detail/key_value_pair.cuh>
#include <cub/detail/numeric_traits.cuh>
#include <cub/detail/strong_load.cuh>
#include <cub/detail/strong_store.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/detail/uninitialized_copy.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/thread/thread_operators.cuh>
#include <cub/thread/thread_store.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_namespace.cuh>
#include <cub/util_temporary_storage.cuh>
#include <cub/warp/warp_reduce.cuh>

#include <cuda/__cmath/ilog.h>
#include <cuda/__cmath/pow2.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h>

#include <nv/target>

CUB_NAMESPACE_BEGIN

/******************************************************************************
 * Prefix functor type for maintaining a running prefix while scanning a
 * region independent of other thread blocks
 ******************************************************************************/

/**
 * Stateful callback operator type for supplying BlockScan prefixes.
 * Maintains a running prefix that can be applied to consecutive
 * BlockScan operations.
 *
 * @tparam T
 *   BlockScan value type
 *
 * @tparam ScanOpT
 *   Wrapped scan operator type
 */
template <typename T, typename ScanOpT>
struct BlockScanRunningPrefixOp
{
  /// Wrapped scan operator
  ScanOpT op;

  /// Running block-wide prefix
  T running_total;

  /// Constructor
  _CCCL_DEVICE_API _CCCL_FORCEINLINE BlockScanRunningPrefixOp(ScanOpT op)
      : op(op)
  {}

  /// Constructor
  _CCCL_DEVICE_API _CCCL_FORCEINLINE BlockScanRunningPrefixOp(T starting_prefix, ScanOpT op)
      : op(op)
      , running_total(starting_prefix)
  {}

  /**
   * Prefix callback operator.  Returns the block-wide running_total in thread-0.
   *
   * @param block_aggregate
   *   The aggregate sum of the BlockScan inputs
   */
  _CCCL_DEVICE_API _CCCL_FORCEINLINE T operator()(const T& block_aggregate)
  {
    T retval      = running_total;
    running_total = op(running_total, block_aggregate);
    return retval;
  }
};

/******************************************************************************
 * Generic tile status interface types for block-cooperative scans
 ******************************************************************************/

/**
 * Enumerations of tile status
 */
enum ScanTileStatus // NOLINT(cppcoreguidelines-use-enum-class)
{
  SCAN_TILE_OOB       = 0, // Out-of-bounds (e.g., padding)
  SCAN_TILE_INVALID   = 99, // Not yet processed
  SCAN_TILE_PARTIAL   = 100, // Tile aggregate is available
  SCAN_TILE_INCLUSIVE = 101, // Inclusive tile prefix is available
};

/**
 * Enum class used for specifying the memory order that shall be enforced while reading and writing the tile status.
 */
enum class MemoryOrder
{
  // Uses relaxed loads when reading a tile's status and relaxed stores when updating a tile's status
  relaxed,
  // Uses load acquire when reading a tile's status and store release when updating a tile's status
  acquire_release
};

_CCCL_IKET_CREATE_PUSH_POP_RANGE(Delay);

namespace detail
{
template <unsigned int Delay, unsigned int GridThreshold = 500>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void delay()
{
  _CCCL_IKET_RANGE_PUSH(Delay);
  NV_IF_TARGET(NV_PROVIDES_SM_70, ({
                 if (Delay > 0)
                 {
                   if (gridDim.x < GridThreshold)
                   {
                     ::__threadfence_block();
                   }
                   else
                   {
                     ::__nanosleep(Delay);
                   }
                 }
               }));
  _CCCL_IKET_RANGE_POP();
}

template <unsigned int GridThreshold = 500>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void delay(unsigned int ns)
{
  _CCCL_IKET_RANGE_PUSH(Delay);
  NV_IF_TARGET(NV_PROVIDES_SM_70, ({
                 if (ns > 0)
                 {
                   if (gridDim.x < GridThreshold)
                   {
                     ::__threadfence_block();
                   }
                   else
                   {
                     ::__nanosleep(ns);
                   }
                 }
               }));
  _CCCL_IKET_RANGE_POP();
}

template <unsigned int Delay>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void always_delay()
{
  _CCCL_IKET_RANGE_PUSH(Delay);
  NV_IF_TARGET(NV_PROVIDES_SM_70, (::__nanosleep(Delay);));
  _CCCL_IKET_RANGE_POP();
}

_CCCL_DEVICE_API _CCCL_FORCEINLINE void always_delay([[maybe_unused]] unsigned int ns)
{
  _CCCL_IKET_RANGE_PUSH(Delay);
  NV_IF_TARGET(NV_PROVIDES_SM_70, (::__nanosleep(ns);));
  _CCCL_IKET_RANGE_POP();
}

template <unsigned int Delay = 350, unsigned int GridThreshold = 500>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void delay_or_prevent_hoisting()
{
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_70, (_CUB::detail::delay<Delay, GridThreshold>();), (__threadfence_block();));
}

template <unsigned int GridThreshold = 500>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void delay_or_prevent_hoisting([[maybe_unused]] unsigned int ns)
{
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_70, (_CUB::detail::delay<GridThreshold>(ns);), (__threadfence_block();));
}

template <unsigned int Delay = 350>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void always_delay_or_prevent_hoisting()
{
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_70, (_CUB::detail::always_delay(Delay);), (__threadfence_block();));
}

_CCCL_DEVICE_API _CCCL_FORCEINLINE void always_delay_or_prevent_hoisting([[maybe_unused]] unsigned int ns)
{
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_70, (_CUB::detail::always_delay(ns);), (__threadfence_block();));
}

template <unsigned int L2WriteLatency>
struct no_delay_constructor_t
{
  struct delay_t
  {
    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()()
    {
      NV_IF_ELSE_TARGET(NV_PROVIDES_SM_70, (), (__threadfence_block();));
    }
  };

  _CCCL_DEVICE_API _CCCL_FORCEINLINE no_delay_constructor_t(unsigned int /* seed */)
  {
    _CUB::detail::delay<L2WriteLatency>();
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE delay_t operator()()
  {
    return {};
  }
};

template <unsigned int Delay, unsigned int L2WriteLatency, unsigned int GridThreshold = 500>
struct reduce_by_key_delay_constructor_t
{
  struct delay_t
  {
    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()()
    {
      NV_DISPATCH_TARGET(
        NV_IS_EXACTLY_SM_80,
        (_CUB::detail::delay<Delay, GridThreshold>();),
        NV_PROVIDES_SM_70,
        (_CUB::detail::delay<0, GridThreshold>();),
        NV_IS_DEVICE,
        (__threadfence_block();));
    }
  };

  _CCCL_DEVICE_API _CCCL_FORCEINLINE reduce_by_key_delay_constructor_t(unsigned int /* seed */)
  {
    _CUB::detail::delay<L2WriteLatency>();
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE delay_t operator()()
  {
    return {};
  }
};

template <unsigned int Delay, unsigned int L2WriteLatency, bool UseGridThreshold = true>
struct fixed_delay_constructor_t
{
  struct delay_t
  {
    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()()
    {
      if constexpr (UseGridThreshold || Delay == 0)
      {
        _CUB::detail::delay_or_prevent_hoisting<Delay>();
      }
      else
      {
        _CUB::detail::always_delay_or_prevent_hoisting<Delay>();
      }
    }
  };

  _CCCL_DEVICE_API _CCCL_FORCEINLINE fixed_delay_constructor_t(unsigned int /* seed */)
  {
    if constexpr (UseGridThreshold || L2WriteLatency == 0)
    {
      _CUB::detail::delay<L2WriteLatency>();
    }
    else
    {
      _CUB::detail::always_delay<L2WriteLatency>();
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE delay_t operator()()
  {
    return {};
  }
};

template <unsigned int InitialDelay, unsigned int L2WriteLatency>
struct exponential_backoff_constructor_t
{
  struct delay_t
  {
    unsigned int delay;

    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()()
    {
      _CUB::detail::always_delay_or_prevent_hoisting(delay);
      delay <<= 1;
    }
  };

  _CCCL_DEVICE_API _CCCL_FORCEINLINE exponential_backoff_constructor_t(unsigned int /* seed */)
  {
    _CUB::detail::always_delay<L2WriteLatency>();
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE delay_t operator()()
  {
    return {InitialDelay};
  }
};

template <unsigned int InitialDelay, unsigned int L2WriteLatency>
struct exponential_backoff_jitter_constructor_t
{
  struct delay_t
  {
    static constexpr unsigned int a = 16807;
    static constexpr unsigned int c = 0;
    static constexpr unsigned int m = 1u << 31;

    unsigned int max_delay;
    unsigned int& seed;

    _CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned int next(unsigned int min, unsigned int max)
    {
      return ((seed = ((a * seed) + c) % m) % (max + 1 - min)) + min;
    }

    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()()
    {
      _CUB::detail::always_delay_or_prevent_hoisting(next(0, max_delay));
      max_delay <<= 1;
    }
  };

  unsigned int seed;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE exponential_backoff_jitter_constructor_t(unsigned int seed)
      : seed(seed)
  {
    _CUB::detail::always_delay<L2WriteLatency>();
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE delay_t operator()()
  {
    return {InitialDelay, seed};
  }
};

template <unsigned int InitialDelay, unsigned int L2WriteLatency>
struct exponential_backoff_jitter_window_constructor_t
{
  struct delay_t
  {
    static constexpr unsigned int a = 16807;
    static constexpr unsigned int c = 0;
    static constexpr unsigned int m = 1u << 31;

    unsigned int max_delay;
    unsigned int& seed;

    _CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned int next(unsigned int min, unsigned int max)
    {
      return ((seed = ((a * seed) + c) % m) % (max + 1 - min)) + min;
    }

    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()()
    {
      unsigned int next_max_delay = max_delay << 1;
      _CUB::detail::always_delay_or_prevent_hoisting(next(max_delay, next_max_delay));
      max_delay = next_max_delay;
    }
  };

  unsigned int seed;
  _CCCL_DEVICE_API _CCCL_FORCEINLINE exponential_backoff_jitter_window_constructor_t(unsigned int seed)
      : seed(seed)
  {
    _CUB::detail::always_delay<L2WriteLatency>();
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE delay_t operator()()
  {
    return {InitialDelay, seed};
  }
};

template <unsigned int InitialDelay, unsigned int L2WriteLatency>
struct exponential_backon_jitter_window_constructor_t
{
  struct delay_t
  {
    static constexpr unsigned int a = 16807;
    static constexpr unsigned int c = 0;
    static constexpr unsigned int m = 1u << 31;

    unsigned int max_delay;
    unsigned int& seed;

    _CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned int next(unsigned int min, unsigned int max)
    {
      return ((seed = ((a * seed) + c) % m) % (max + 1 - min)) + min;
    }

    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()()
    {
      const int prev_delay = max_delay >> 1;
      _CUB::detail::always_delay_or_prevent_hoisting(next(prev_delay, max_delay));
      max_delay = prev_delay;
    }
  };

  unsigned int seed;
  unsigned int max_delay = InitialDelay;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE exponential_backon_jitter_window_constructor_t(unsigned int seed)
      : seed(seed)
  {
    _CUB::detail::always_delay<L2WriteLatency>();
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE delay_t operator()()
  {
    max_delay >>= 1;
    return {max_delay, seed};
  }
};

template <unsigned int InitialDelay, unsigned int L2WriteLatency>
struct exponential_backon_jitter_constructor_t
{
  struct delay_t
  {
    static constexpr unsigned int a = 16807;
    static constexpr unsigned int c = 0;
    static constexpr unsigned int m = 1u << 31;

    unsigned int max_delay;
    unsigned int& seed;

    _CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned int next(unsigned int min, unsigned int max)
    {
      return ((seed = ((a * seed) + c) % m) % (max + 1 - min)) + min;
    }

    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()()
    {
      _CUB::detail::always_delay_or_prevent_hoisting(next(0, max_delay));
      max_delay >>= 1;
    }
  };

  unsigned int seed;
  unsigned int max_delay = InitialDelay;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE exponential_backon_jitter_constructor_t(unsigned int seed)
      : seed(seed)
  {
    _CUB::detail::always_delay<L2WriteLatency>();
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE delay_t operator()()
  {
    max_delay >>= 1;
    return {max_delay, seed};
  }
};

template <unsigned int InitialDelay, unsigned int L2WriteLatency>
struct exponential_backon_constructor_t
{
  struct delay_t
  {
    unsigned int delay;

    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()()
    {
      _CUB::detail::always_delay_or_prevent_hoisting(delay);
      delay >>= 1;
    }
  };

  unsigned int max_delay = InitialDelay;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE exponential_backon_constructor_t(unsigned int /* seed */)
  {
    _CUB::detail::always_delay<L2WriteLatency>();
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE delay_t operator()()
  {
    max_delay >>= 1;
    return {max_delay};
  }
};

using default_no_delay_constructor_t = no_delay_constructor_t<450>;
using default_no_delay_t             = default_no_delay_constructor_t::delay_t;

template <class T>
using default_delay_constructor_t =
  // TODO(bgruber): remove the check for is_primitive<ValueT> in CCCL 4.0
  ::cuda::std::conditional_t<is_primitive<T>::value || ::cuda::is_trivially_copyable_v<T>,
                             fixed_delay_constructor_t<350, 450>,
                             default_no_delay_constructor_t>;

template <class T>
using default_delay_t = typename default_delay_constructor_t<T>::delay_t;

template <class KeyT, class ValueT>
using default_reduce_by_key_delay_constructor_t =
  // TODO(bgruber): remove the check for is_primitive<ValueT> in CCCL 4.0
  ::cuda::std::conditional_t<(is_primitive<ValueT>::value || ::cuda::is_trivially_copyable_v<ValueT>)
                               && (sizeof(ValueT) + sizeof(KeyT) < largest_atomic_message_size),
                             reduce_by_key_delay_constructor_t<350, 450>,
                             default_delay_constructor_t<KeyValuePair<KeyT, ValueT>>>;

/**
 * @brief Alias template for a ScanTileState specialized for a given value type, `T`, and memory order `Order`.
 *
 * @tparam T The ScanTileState's value type
 * @tparam Order The memory order to be implemented by the ScanTileState
 */
template <typename ScanTileStateT, MemoryOrder Order>
struct tile_state_with_memory_order
{
  ScanTileStateT& tile_state;
  using T          = typename ScanTileStateT::StatusValueT;
  using StatusWord = typename ScanTileStateT::StatusWord;

  /**
   * Update the specified tile's inclusive value and corresponding status
   */
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void SetInclusive(int tile_idx, T tile_inclusive)
  {
    tile_state.template SetInclusive<Order>(tile_idx, tile_inclusive);
  }

  /**
   * Update the specified tile's partial value and corresponding status
   */
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void SetPartial(int tile_idx, T tile_partial)
  {
    tile_state.template SetPartial<Order>(tile_idx, tile_partial);
  }

  /**
   * Wait for the corresponding tile to become non-invalid
   */
  template <class DelayT = detail::default_no_delay_t>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void WaitForValid(int tile_idx, StatusWord& status, T& value, DelayT delay = {})
  {
    tile_state.template WaitForValid<DelayT, Order>(tile_idx, status, value, delay);
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE T LoadValid(int tile_idx)
  {
    return tile_state.template LoadValid<Order>(tile_idx);
  }
};

_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE constexpr size_t num_tiles_to_num_tile_states(size_t num_tiles)
{
  return warp_threads + num_tiles;
}

_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE cudaError_t tile_state_allocation_size(
  size_t& temp_storage_bytes, size_t bytes_per_description, size_t bytes_per_payload, size_t num_tiles)
{
  const size_t num_tile_states = _CUB::detail::num_tiles_to_num_tile_states(num_tiles);
  const size_t allocation_sizes[]{
    // bytes needed for tile status descriptors
    num_tile_states * bytes_per_description,
    // bytes needed for partials
    num_tile_states * bytes_per_payload,
    // bytes needed for inclusives
    num_tile_states * bytes_per_payload};
  // Set the necessary size of the blob
  temp_storage_bytes   = 0;
  void* allocations[3] = {};
  return _CUB::detail::alias_temporaries(nullptr, temp_storage_bytes, allocations, allocation_sizes);
};

_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE cudaError_t tile_state_init(
  size_t bytes_per_description,
  size_t bytes_per_payload,
  size_t num_tiles,
  void* d_temp_storage,
  size_t temp_storage_bytes,
  void* (&allocations)[3])
{
  const size_t num_tile_states = _CUB::detail::num_tiles_to_num_tile_states(num_tiles);
  const size_t allocation_sizes[]{
    // bytes needed for tile status descriptors
    num_tile_states * bytes_per_description,
    // bytes needed for partials
    num_tile_states * bytes_per_payload,
    // bytes needed for inclusives
    num_tile_states * bytes_per_payload};

  // Set the necessary size of the blob
  return _CUB::detail::alias_temporaries(d_temp_storage, temp_storage_bytes, allocations, allocation_sizes);
}
} // namespace detail

/**
 * Tile status interface.
 */
template <typename T,
          // TODO(bgruber): remove the check for is_primitive<T> in CCCL 4.0
          bool SingleWord = detail::is_primitive<T>::value
                         || (::cuda::is_trivially_copyable_v<T>
                             && sizeof(T) < detail::largest_atomic_message_size
                             // TODO(bgruber): a power of two size is not strictly necessary, but the implementation
                             // cannot handle it currently. For example, we could support status word + int3.
                             && ::cuda::is_power_of_two(sizeof(T)))>
struct ScanTileState;

_CCCL_IKET_CREATE_PUSH_POP_RANGE(LoadTileStates);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(__any_sync);
// _CCCL_IKET_CREATE_PUSH_POP_RANGE(LoadTileStatus);
// _CCCL_IKET_CREATE_PUSH_POP_RANGE(LoadTileAggr);

/**
 * Tile status interface specialized for scan status and value types
 * that can be combined into one machine word that can be
 * read/written coherently in a single access.
 */
#ifndef _CCCL_DOXYGEN_INVOKED // Do not document - causes Breathe/Sphinx parsing errors with nested templates
template <typename T>
struct ScanTileState<T, true>
{
  using StatusValueT = T;

  // Status word type
  using StatusWord = ::cuda::std::conditional_t<
    sizeof(T) == 8,
    unsigned long long,
    ::cuda::std::conditional_t<sizeof(T) == 4,
                               unsigned int,
                               ::cuda::std::conditional_t<sizeof(T) == 2, unsigned short, unsigned char>>>;

  // Unit word type
  using TxnWord = ::cuda::std::
    conditional_t<sizeof(T) == 8, ulonglong2, ::cuda::std::conditional_t<sizeof(T) == 4, uint2, unsigned int>>;
  static_assert(sizeof(TxnWord) <= detail::largest_atomic_message_size);

  // Device word type
  // Tile operations supply both fields while preserving triviality.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  struct TileDescriptor
  {
    StatusWord status;
    T value;
  };
  static_assert(sizeof(TileDescriptor) <= sizeof(TxnWord), "Tile descriptor must fit into the atomic transaction word");
  static_assert(sizeof(TileDescriptor) <= detail::largest_atomic_message_size);

  static constexpr int TILE_STATUS_PADDING = detail::warp_threads;

  // Device storage
  TxnWord* d_tile_descriptors;

  static constexpr size_t description_bytes_per_tile = sizeof(TxnWord);
  static constexpr size_t payload_bytes_per_tile     = 0;

  /// Constructor
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE ScanTileState()
      : d_tile_descriptors(nullptr)
  {}

  /**
   * @brief Initializer
   *
   * @param[in] d_temp_storage
   *   Device-accessible allocation of temporary storage.
   */
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE cudaError_t
  Init(int /*num_tiles*/, void* d_temp_storage, size_t /*temp_storage_bytes*/)
  {
    d_tile_descriptors = reinterpret_cast<TxnWord*>(d_temp_storage);
    return cudaSuccess;
  }

  /**
   * @brief Compute device memory needed for tile status
   *
   * @param[in] num_tiles
   *   Number of tiles
   *
   * @param[out] temp_storage_bytes
   *   Size in bytes of @p d_temp_storage allocation
   */
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE static constexpr cudaError_t
  AllocationSize(int num_tiles, size_t& temp_storage_bytes)
  {
    return _CUB::detail::tile_state_allocation_size(
      temp_storage_bytes, description_bytes_per_tile, payload_bytes_per_tile, num_tiles);
  }

  /**
   * Initialize (from device)
   */
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void InitializeStatus(int num_tiles)
  {
    const int tile_idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);

    TxnWord val                = TxnWord();
    TileDescriptor* descriptor = reinterpret_cast<TileDescriptor*>(&val);

    if (tile_idx < num_tiles)
    {
      // Not-yet-set
      descriptor->status                                 = StatusWord(SCAN_TILE_INVALID);
      d_tile_descriptors[TILE_STATUS_PADDING + tile_idx] = val;
    }

    if ((blockIdx.x == 0) && (threadIdx.x < TILE_STATUS_PADDING))
    {
      // Padding
      descriptor->status              = StatusWord(SCAN_TILE_OOB);
      d_tile_descriptors[threadIdx.x] = val;
    }
  }

private:
  template <MemoryOrder Order>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::enable_if_t<(Order == MemoryOrder::relaxed), void>
  StoreStatus(TxnWord* ptr, TxnWord alias)
  {
    _CUB::detail::store_relaxed(ptr, alias);
  }

  template <MemoryOrder Order>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::enable_if_t<(Order == MemoryOrder::acquire_release), void>
  StoreStatus(TxnWord* ptr, TxnWord alias)
  {
    _CUB::detail::store_release(ptr, alias);
  }

  template <MemoryOrder Order>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::enable_if_t<(Order == MemoryOrder::relaxed), TxnWord>
  LoadStatus(TxnWord* ptr)
  {
    return _CUB::detail::load_relaxed(ptr);
  }

  template <MemoryOrder Order>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::enable_if_t<(Order == MemoryOrder::acquire_release), TxnWord>
  LoadStatus(TxnWord* ptr)
  {
    // For pre-volta we hoist the memory barrier to outside the loop, i.e., after reading a valid state
    NV_IF_ELSE_TARGET(
      NV_PROVIDES_SM_70, (return _CUB::detail::load_acquire(ptr);), (return _CUB::detail::load_relaxed(ptr);));
  }

public:
  template <MemoryOrder Order = MemoryOrder::relaxed>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void SetInclusive(int tile_idx, T tile_inclusive)
  {
    const TileDescriptor tile_descriptor{SCAN_TILE_INCLUSIVE, tile_inclusive};

    TxnWord alias;
    *reinterpret_cast<TileDescriptor*>(&alias) = tile_descriptor;

    StoreStatus<Order>(d_tile_descriptors + TILE_STATUS_PADDING + tile_idx, alias);
  }

  template <MemoryOrder Order = MemoryOrder::relaxed>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void SetPartial(int tile_idx, T tile_partial)
  {
    const TileDescriptor tile_descriptor{SCAN_TILE_PARTIAL, tile_partial};

    TxnWord alias;
    *reinterpret_cast<TileDescriptor*>(&alias) = tile_descriptor;

    StoreStatus<Order>(d_tile_descriptors + TILE_STATUS_PADDING + tile_idx, alias);
  }

  //! Reset the specified tile to not-yet-set, so that the descriptor can be reused.
  _CCCL_DEVICE_API void __set_invalid(int tile_idx)
  {
    TxnWord value{};
    auto* const descriptor = reinterpret_cast<TileDescriptor*>(&value);
    descriptor->status     = StatusWord(SCAN_TILE_INVALID);
    _CUB::detail::store_relaxed(d_tile_descriptors + TILE_STATUS_PADDING + tile_idx, value);
  }

  /**
   * Wait for the corresponding tile to become non-invalid
   */
  template <class DelayT = detail::default_delay_t<T>, MemoryOrder Order = MemoryOrder::relaxed>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  WaitForValid(int tile_idx, StatusWord& status, T& value, DelayT delay_or_prevent_hoisting = {})
  {
    // The descriptor is loaded before any field is read.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    TileDescriptor tile_descriptor;

    _CCCL_IKET_RANGE_PUSH(LoadTileStates);
    {
      TxnWord alias   = LoadStatus<Order>(d_tile_descriptors + TILE_STATUS_PADDING + tile_idx);
      tile_descriptor = reinterpret_cast<TileDescriptor&>(alias);
    }
    _CCCL_IKET_RANGE_POP();

    while (true)
    {
      _CCCL_IKET_RANGE_PUSH(__any_sync);
      auto any_invalid = ::__any_sync(0xffffffff, (tile_descriptor.status == SCAN_TILE_INVALID));
      _CCCL_IKET_RANGE_POP();
      if (!any_invalid)
      {
        break;
      }

      delay_or_prevent_hoisting();
      _CCCL_IKET_RANGE_PUSH(LoadTileStates);
      TxnWord alias   = LoadStatus<Order>(d_tile_descriptors + TILE_STATUS_PADDING + tile_idx);
      tile_descriptor = reinterpret_cast<TileDescriptor&>(alias);
      _CCCL_IKET_RANGE_POP();
    }

    // For pre-Volta and load acquire we emit relaxed loads in LoadStatus and hoist the threadfence here
    if constexpr (Order == MemoryOrder::acquire_release)
    {
      NV_IF_ELSE_TARGET(NV_PROVIDES_SM_70, (), (__threadfence();));
    }

    status = tile_descriptor.status;
    value  = tile_descriptor.value;
  }

  /**
   * Loads and returns the tile's value. The returned value is undefined if either (a) the tile's status is invalid or
   * (b) there is no memory fence between reading a non-invalid status and the call to LoadValid.
   */
  _CCCL_DEVICE_API _CCCL_FORCEINLINE T LoadValid(int tile_idx)
  {
    TxnWord alias                        = d_tile_descriptors[TILE_STATUS_PADDING + tile_idx];
    const TileDescriptor tile_descriptor = reinterpret_cast<TileDescriptor&>(alias);
    return tile_descriptor.value;
  }
};
#endif // _CCCL_DOXYGEN_INVOKED

/**
 * Tile status interface specialized for scan status and value types that
 * cannot be combined into one machine word.
 */
template <typename T>
struct ScanTileState<T, false>
{
  using StatusValueT = T;

  // Status word type
  using StatusWord = unsigned int;

  static constexpr int TILE_STATUS_PADDING = detail::warp_threads;

  // Device storage
  StatusWord* d_tile_status{};
  T* d_tile_partial{};
  T* d_tile_inclusive{};

  static constexpr size_t description_bytes_per_tile = sizeof(StatusWord);
  static constexpr size_t payload_bytes_per_tile     = sizeof(Uninitialized<T>);

  /// Constructor
  _CCCL_HIDE_FROM_ABI ScanTileState() = default;

  /**
   * @brief Initializer
   *
   * @param[in] num_tiles
   *   Number of tiles
   *
   * @param[in] d_temp_storage
   *   Device-accessible allocation of temporary storage.
   *   When nullptr, the required allocation size is written to \p temp_storage_bytes and no work is
   *   done.
   *
   * @param[in] temp_storage_bytes
   *   Size in bytes of @p d_temp_storage allocation
   */
  /// Initializer
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE cudaError_t
  Init(int num_tiles, void* d_temp_storage, size_t temp_storage_bytes)
  {
    cudaError_t error = cudaSuccess;
    do
    {
      void* allocations[3] = {};
      error                = _CUB::detail::tile_state_init(
        description_bytes_per_tile, payload_bytes_per_tile, num_tiles, d_temp_storage, temp_storage_bytes, allocations);
      if (cudaSuccess != error)
      {
        break;
      }
      // Alias the offsets
      d_tile_status    = reinterpret_cast<StatusWord*>(allocations[0]);
      d_tile_partial   = reinterpret_cast<T*>(allocations[1]);
      d_tile_inclusive = reinterpret_cast<T*>(allocations[2]);
    } while (false);

    return error;
  }

  /**
   * @brief Compute device memory needed for tile status
   *
   * @param[in] num_tiles
   *   Number of tiles
   *
   * @param[out] temp_storage_bytes
   *   Size in bytes of @p d_temp_storage allocation
   */
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE static constexpr cudaError_t
  AllocationSize(int num_tiles, size_t& temp_storage_bytes)
  {
    return _CUB::detail::tile_state_allocation_size(
      temp_storage_bytes, description_bytes_per_tile, payload_bytes_per_tile, num_tiles);
  }
  /**
   * Initialize (from device)
   */
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void InitializeStatus(int num_tiles)
  {
    const int tile_idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (tile_idx < num_tiles)
    {
      // Not-yet-set
      d_tile_status[TILE_STATUS_PADDING + tile_idx] = StatusWord(SCAN_TILE_INVALID);
    }

    if ((blockIdx.x == 0) && (threadIdx.x < TILE_STATUS_PADDING))
    {
      // Padding
      d_tile_status[threadIdx.x] = StatusWord(SCAN_TILE_OOB);
    }
  }

  /**
   * Update the specified tile's inclusive value and corresponding status
   */
  template <MemoryOrder Order = MemoryOrder::relaxed>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void SetInclusive(int tile_idx, T tile_inclusive)
  {
    // Update tile inclusive value
    _CUB::ThreadStore<STORE_CG>(d_tile_inclusive + TILE_STATUS_PADDING + tile_idx, tile_inclusive);
    _CUB::detail::store_release(d_tile_status + TILE_STATUS_PADDING + tile_idx, StatusWord(SCAN_TILE_INCLUSIVE));
  }

  /**
   * Update the specified tile's partial value and corresponding status
   */
  template <MemoryOrder Order = MemoryOrder::relaxed>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void SetPartial(int tile_idx, T tile_partial)
  {
    // Update tile partial value
    _CUB::ThreadStore<STORE_CG>(d_tile_partial + TILE_STATUS_PADDING + tile_idx, tile_partial);
    _CUB::detail::store_release(d_tile_status + TILE_STATUS_PADDING + tile_idx, StatusWord(SCAN_TILE_PARTIAL));
  }

  //! Reset the specified tile to not-yet-set.
  _CCCL_DEVICE_API void __set_invalid(int tile_idx)
  {
    _CUB::detail::store_relaxed(d_tile_status + TILE_STATUS_PADDING + tile_idx, StatusWord(SCAN_TILE_INVALID));
  }

  /**
   * Wait for the corresponding tile to become non-invalid
   */
  template <class DelayT = detail::default_no_delay_t, MemoryOrder Order = MemoryOrder::relaxed>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void WaitForValid(int tile_idx, StatusWord& status, T& value, DelayT delay = {})
  {
    do
    {
      delay();
      //_CCCL_IKET_RANGE_PUSH(LoadTileStatus);
      status = _CUB::detail::load_relaxed(d_tile_status + TILE_STATUS_PADDING + tile_idx);
      //_CCCL_IKET_RANGE_POP();
      ::__threadfence();
    } while (::__any_sync(0xffffffff, (status == SCAN_TILE_INVALID)));

    //_CCCL_IKET_RANGE_PUSH(LoadTileAggr);
    if (status == StatusWord(SCAN_TILE_PARTIAL))
    {
      value = _CUB::ThreadLoad<LOAD_CG>(d_tile_partial + TILE_STATUS_PADDING + tile_idx);
    }
    else if (status == StatusWord(SCAN_TILE_INCLUSIVE))
    {
      value = _CUB::ThreadLoad<LOAD_CG>(d_tile_inclusive + TILE_STATUS_PADDING + tile_idx);
    }
    //_CCCL_IKET_RANGE_POP();
  }

  /**
   * Loads and returns the tile's value. The returned value is undefined if either (a) the tile's status is invalid or
   * (b) there is no memory fence between reading a non-invalid status and the call to LoadValid.
   */
  _CCCL_DEVICE_API _CCCL_FORCEINLINE T LoadValid(int tile_idx)
  {
    return d_tile_inclusive[TILE_STATUS_PADDING + tile_idx];
  }
};

/******************************************************************************
 * ReduceByKey tile status interface types for block-cooperative scans
 ******************************************************************************/

/**
 * Tile status interface for reduction by key.
 *
 */
template <typename ValueT,
          typename KeyT,
          // TODO(bgruber): remove the check for is_primitive<ValueT> in CCCL 4.0
          bool SingleWord = (detail::is_primitive<ValueT>::value || ::cuda::is_trivially_copyable_v<ValueT>)
                         && (sizeof(ValueT) + sizeof(KeyT) < detail::largest_atomic_message_size)>
struct ReduceByKeyScanTileState;

/**
 * Tile status interface for reduction by key, specialized for scan status and value types that
 * cannot be combined into one machine word.
 */
template <typename ValueT, typename KeyT>
struct ReduceByKeyScanTileState<ValueT, KeyT, false> : ScanTileState<KeyValuePair<KeyT, ValueT>>
{
  using SuperClass = ScanTileState<KeyValuePair<KeyT, ValueT>>;

  /// Constructor
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE ReduceByKeyScanTileState()
      : SuperClass()
  {}
};

/**
 * Tile status interface for reduction by key, specialized for scan status and value types that
 * can be combined into one machine word that can be read/written coherently in a single access.
 */
#ifndef _CCCL_DOXYGEN_INVOKED // Do not document - causes Breathe/Sphinx parsing errors with nested templates
template <typename ValueT, typename KeyT>
struct ReduceByKeyScanTileState<ValueT, KeyT, true>
{
  using KeyValuePairT = KeyValuePair<KeyT, ValueT>;

  // Constants
  static constexpr int PAIR_SIZE        = static_cast<int>(sizeof(ValueT) + sizeof(KeyT));
  static constexpr int TXN_WORD_SIZE    = 1 << ::cuda::ceil_ilog2(PAIR_SIZE + 1);
  static constexpr int STATUS_WORD_SIZE = TXN_WORD_SIZE - PAIR_SIZE;

  static constexpr int TILE_STATUS_PADDING = detail::warp_threads;

  // Status word type
  using StatusWord = ::cuda::std::conditional_t<
    STATUS_WORD_SIZE == 8,
    unsigned long long,
    ::cuda::std::conditional_t<STATUS_WORD_SIZE == 4,
                               unsigned int,
                               ::cuda::std::conditional_t<STATUS_WORD_SIZE == 2, unsigned short, unsigned char>>>;

  // Status word type
  using TxnWord =
    ::cuda::std::conditional_t<TXN_WORD_SIZE == 16,
                               ulonglong2,
                               ::cuda::std::conditional_t<TXN_WORD_SIZE == 8, unsigned long long, unsigned int>>;

  // Device word type (for when sizeof(ValueT) == sizeof(KeyT))
  // Preserve default construction for packed transaction storage.
  struct TileDescriptorBigStatus // NOLINT(cppcoreguidelines-pro-type-member-init)
  {
    KeyT key;
    ValueT value;
    StatusWord status;
  };

  // Device word type (for when sizeof(ValueT) != sizeof(KeyT))
  // Preserve default construction for packed transaction storage.
  struct TileDescriptorLittleStatus // NOLINT(cppcoreguidelines-pro-type-member-init)
  {
    ValueT value;
    StatusWord status;
    KeyT key;
  };

  // Device word type
  using TileDescriptor =
    ::cuda::std::conditional_t<sizeof(ValueT) == sizeof(KeyT), TileDescriptorBigStatus, TileDescriptorLittleStatus>;

  // Device storage
  TxnWord* d_tile_descriptors;

  /// Constructor
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE ReduceByKeyScanTileState()
      : d_tile_descriptors(nullptr)
  {}

  /**
   * @brief Initializer
   *
   * @param[in] num_tiles
   *   Number of tiles
   *
   * @param[in] d_temp_storage
   *   Device-accessible allocation of temporary storage.  When nullptr, the required allocation size
   *   is written to \p temp_storage_bytes and no work is done.
   *
   * @param[in] temp_storage_bytes
   *   Size in bytes of @p d_temp_storage allocation
   */
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE cudaError_t
  Init(int /*num_tiles*/, void* d_temp_storage, size_t /*temp_storage_bytes*/)
  {
    d_tile_descriptors = reinterpret_cast<TxnWord*>(d_temp_storage);
    return cudaSuccess;
  }

  /**
   * @brief Compute device memory needed for tile status
   *
   * @param[in] num_tiles
   *   Number of tiles
   *
   * @param[out] temp_storage_bytes
   *   Size in bytes of @p d_temp_storage allocation
   */
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE static cudaError_t AllocationSize(int num_tiles, size_t& temp_storage_bytes)
  {
    // bytes needed for tile status descriptors
    temp_storage_bytes = (num_tiles + TILE_STATUS_PADDING) * sizeof(TxnWord);
    return cudaSuccess;
  }

  /**
   * Initialize (from device)
   */
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void InitializeStatus(int num_tiles)
  {
    const int tile_idx         = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    TxnWord val                = TxnWord();
    TileDescriptor* descriptor = reinterpret_cast<TileDescriptor*>(&val);

    if (tile_idx < num_tiles)
    {
      // Not-yet-set
      descriptor->status                                 = StatusWord(SCAN_TILE_INVALID);
      d_tile_descriptors[TILE_STATUS_PADDING + tile_idx] = val;
    }

    if ((blockIdx.x == 0) && (threadIdx.x < TILE_STATUS_PADDING))
    {
      // Padding
      descriptor->status              = StatusWord(SCAN_TILE_OOB);
      d_tile_descriptors[threadIdx.x] = val;
    }
  }

  /**
   * Update the specified tile's inclusive value and corresponding status
   */
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void SetInclusive(int tile_idx, KeyValuePairT tile_inclusive)
  {
    TileDescriptor tile_descriptor;
    tile_descriptor.status = SCAN_TILE_INCLUSIVE;
    tile_descriptor.value  = tile_inclusive.value;
    tile_descriptor.key    = tile_inclusive.key;

    TxnWord alias;
    *reinterpret_cast<TileDescriptor*>(&alias) = tile_descriptor;

    _CUB::detail::store_relaxed(d_tile_descriptors + TILE_STATUS_PADDING + tile_idx, alias);
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void SetPartial(int tile_idx, KeyValuePairT tile_partial)
  {
    TileDescriptor tile_descriptor;
    tile_descriptor.status = SCAN_TILE_PARTIAL;
    tile_descriptor.value  = tile_partial.value;
    tile_descriptor.key    = tile_partial.key;

    TxnWord alias;
    *reinterpret_cast<TileDescriptor*>(&alias) = tile_descriptor;

    _CUB::detail::store_relaxed(d_tile_descriptors + TILE_STATUS_PADDING + tile_idx, alias);
  }

  /**
   * Wait for the corresponding tile to become non-invalid
   */
  template <class DelayT = detail::fixed_delay_constructor_t<350, 450>::delay_t>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  WaitForValid(int tile_idx, StatusWord& status, KeyValuePairT& value, DelayT delay_or_prevent_hoisting = {})
  {
    //        TxnWord         alias           = ThreadLoad<LOAD_CG>(d_tile_descriptors + TILE_STATUS_PADDING +
    //        tile_idx); TileDescriptor  tile_descriptor = reinterpret_cast<TileDescriptor&>(alias);
    //
    //        while (tile_descriptor.status == SCAN_TILE_INVALID)
    //        {
    //            __threadfence_block(); // prevent hoisting loads from loop
    //
    //            alias           = ThreadLoad<LOAD_CG>(d_tile_descriptors + TILE_STATUS_PADDING + tile_idx);
    //            tile_descriptor = reinterpret_cast<TileDescriptor&>(alias);
    //        }
    //
    //        status      = tile_descriptor.status;
    //        value.value = tile_descriptor.value;
    //        value.key   = tile_descriptor.key;

    TileDescriptor tile_descriptor;

    do
    {
      delay_or_prevent_hoisting();
      // _CCCL_IKET_RANGE_PUSH(LoadTileStates);
      TxnWord alias = _CUB::detail::load_relaxed(d_tile_descriptors + TILE_STATUS_PADDING + tile_idx);
      // _CCCL_IKET_RANGE_POP();
      tile_descriptor = reinterpret_cast<TileDescriptor&>(alias);

    } while (::__any_sync(0xffffffff, (tile_descriptor.status == SCAN_TILE_INVALID)));

    status      = tile_descriptor.status;
    value.value = tile_descriptor.value;
    value.key   = tile_descriptor.key;
  }
};
#endif // _CCCL_DOXYGEN_INVOKED

/******************************************************************************
 * Prefix callback operator for coupling local block scan within a
 * block-cooperative scan
 ******************************************************************************/

/**
 * Stateful block-scan prefix functor.  Provides the running prefix for
 * the current tile by using the callback warp to wait for
 * aggregates/prefixes from predecessor tiles to become available.
 *
 * @tparam DelayConstructorT
 *   Implementation detail, do not specify directly, requirements on the
 *   content of this type are subject to breaking change.
 */
_CCCL_IKET_CREATE_PUSH_POP_RANGE(Lookback);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(ProcessWindow);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(Reduce);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(SetPartial);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(WaitAnchor);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(SetInclusive);
_CCCL_IKET_CREATE_PUSH_POP_RANGE(WaitForValid);

template <typename T,
          typename ScanOpT,
          typename ScanTileStateT,
          typename DelayConstructorT = detail::default_delay_constructor_t<T>,
          bool StableReductionOrder  = false>
struct TilePrefixCallbackOp
{
  // Parameterized warp reduce
  using WarpReduceT = WarpReduce<T, (1 << 5)>;

  // Temporary storage type
  struct _TempStorage
  {
    typename WarpReduceT::TempStorage warp_reduce;
    T exclusive_prefix;
    T inclusive_prefix;
    T block_aggregate;
  };

  // Alias wrapper allowing temporary storage to be unioned
  using TempStorage = Uninitialized<_TempStorage>;

  // Type of status word
  using StatusWord = typename ScanTileStateT::StatusWord;

  // Fields
  _TempStorage& temp_storage; ///< Reference to a warp-reduction instance
  ScanTileStateT& tile_status; ///< Interface to tile status (non-anchor tiles stay at PARTIAL on the deterministic
                               ///< path)
  ScanOpT scan_op; ///< Binary scan operator
  int tile_idx; ///< The current tile index
  T exclusive_prefix; ///< Exclusive prefix for the tile
  T inclusive_prefix; ///< Inclusive prefix for the tile

  // Constructs prefix functor for a given tile index.
  // Precondition: thread blocks processing all of the predecessor tiles were scheduled.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE
  TilePrefixCallbackOp(ScanTileStateT& tile_status, TempStorage& temp_storage, ScanOpT scan_op, int tile_idx)
      : temp_storage(temp_storage.Alias())
      , tile_status(tile_status)
      , scan_op(scan_op)
      , tile_idx(tile_idx)
  {}

  // Computes the tile index and constructs prefix functor with it.
  // Precondition: thread block per tile assignment.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE
  TilePrefixCallbackOp(ScanTileStateT& tile_status, TempStorage& temp_storage, ScanOpT scan_op)
      : TilePrefixCallbackOp(tile_status, temp_storage, scan_op, blockIdx.x)
  {}

  /**
   * @brief Block until all predecessors within the warp-wide window have non-invalid status
   *
   * @param predecessor_idx
   *   Preceding tile index to inspect
   *
   * @param[out] predecessor_status
   *   Preceding tile status
   *
   * @param[out] window_aggregate
   *   Relevant partial reduction from this window of preceding tiles
   */
  template <class DelayT = detail::default_delay_t<T>>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  ProcessWindow(int predecessor_idx, StatusWord& predecessor_status, T& window_aggregate, DelayT delay = {})
  {
    _CCCL_IKET_RANGE_PUSH(ProcessWindow);
    // WaitForValid fills value before it is read.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    T value;

    _CCCL_IKET_RANGE_PUSH(WaitForValid);
    tile_status.WaitForValid(predecessor_idx, predecessor_status, value, delay);
    _CCCL_IKET_RANGE_POP();

    // Perform a segmented reduction to get the prefix for the current window.
    // Use the swizzled scan operator because we are now scanning *down* towards thread0.
    // Treat OOB tiles as singleton ranges so we don't call the scan_op for values that are not part of the input.

    _CCCL_IKET_RANGE_PUSH(Reduce);
    const int tail_flag =
      (predecessor_status == StatusWord(SCAN_TILE_INCLUSIVE)) || (predecessor_status == StatusWord(SCAN_TILE_OOB));
    window_aggregate =
      WarpReduceT(temp_storage.warp_reduce).TailSegmentedReduce(value, tail_flag, SwizzleScanOp<ScanOpT>(scan_op));
    _CCCL_IKET_RANGE_POP();
    _CCCL_IKET_RANGE_POP();
  }

private:
  // Classic decoupled-lookback prefix computation.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE T lookback(T block_aggregate)
  {
    _CCCL_IKET_RANGE_PUSH(Lookback);
    _CCCL_IKET_RANGE_PUSH(SetPartial);
    // Update our status with our tile-aggregate
    if (threadIdx.x == 0)
    {
      _CUB::detail::uninitialized_copy_single(&temp_storage.block_aggregate, block_aggregate);

      tile_status.SetPartial(tile_idx, block_aggregate);
    }
    _CCCL_IKET_RANGE_POP();

    int predecessor_idx = tile_idx - threadIdx.x - 1;
    StatusWord predecessor_status;
    // ProcessWindow fills the aggregate before it is read.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    T window_aggregate;

    // Wait for the warp-wide window of predecessor tiles to become valid
    DelayConstructorT construct_delay(tile_idx);
    ProcessWindow(predecessor_idx, predecessor_status, window_aggregate, construct_delay());

    // The exclusive tile prefix starts out as the current window aggregate
    exclusive_prefix = window_aggregate;

    // Keep sliding the window back until we come across a tile whose inclusive prefix is known
    while (::__all_sync(0xffffffff, (predecessor_status != StatusWord(SCAN_TILE_INCLUSIVE))))
    {
      predecessor_idx -= detail::warp_threads;

      // Update exclusive tile prefix with the window prefix
      ProcessWindow(predecessor_idx, predecessor_status, window_aggregate, construct_delay());
      if (predecessor_status != StatusWord(SCAN_TILE_OOB))
      {
        exclusive_prefix = scan_op(window_aggregate, exclusive_prefix);
      }
    }

    // Compute the inclusive tile prefix and update the status for this tile
    _CCCL_IKET_RANGE_PUSH(SetInclusive);
    if (threadIdx.x == 0)
    {
      inclusive_prefix = scan_op(exclusive_prefix, block_aggregate);
      tile_status.SetInclusive(tile_idx, inclusive_prefix);

      _CUB::detail::uninitialized_copy_single(&temp_storage.exclusive_prefix, exclusive_prefix);

      _CUB::detail::uninitialized_copy_single(&temp_storage.inclusive_prefix, inclusive_prefix);
    }
    _CCCL_IKET_RANGE_POP();

    _CCCL_IKET_RANGE_POP();
    // Return exclusive_prefix
    return exclusive_prefix;
  }

  // Run-to-run-deterministic K=1 32-batched lookback. Only anchor tiles publish INCLUSIVE.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE T lookback_stable_reduction_order(T block_aggregate)
  {
    _CCCL_IKET_RANGE_PUSH(Lookback);
    _CCCL_IKET_RANGE_PUSH(SetPartial);
    if (threadIdx.x == 0)
    {
      _CUB::detail::uninitialized_copy_single(&temp_storage.block_aggregate, block_aggregate);
      tile_status.SetPartial(tile_idx, block_aggregate);
    }
    _CCCL_IKET_RANGE_POP();

    const int predecessor_idx = tile_idx - threadIdx.x - 1;
    StatusWord predecessor_status;
    DelayConstructorT construct_delay(tile_idx);

    // lane that maps to the anchor tile (tile idx multiple of 32)
    const int anchor_tile_lane = (tile_idx - 1) % detail::warp_threads;

    T value;
    _CCCL_IKET_RANGE_PUSH(WaitAnchor);
    while (true)
    {
      tile_status.WaitForValid(predecessor_idx, predecessor_status, value, construct_delay());
      const int my_is_inclusive     = (predecessor_status == StatusWord(SCAN_TILE_INCLUSIVE));
      const int anchor_is_inclusive = ::__shfl_sync(0xffffffff, my_is_inclusive, anchor_tile_lane);
      if (anchor_is_inclusive)
      {
        break;
      }
    }
    _CCCL_IKET_RANGE_POP();

    // mark everything before the anchor (= higher lanes) as tail, so we don't execute unnecessary scan_op calls
    // especially OOB values before the first tile
    const int tail_flag = (static_cast<int>(threadIdx.x) >= anchor_tile_lane);
    exclusive_prefix =
      WarpReduceT(temp_storage.warp_reduce).TailSegmentedReduce(value, tail_flag, SwizzleScanOp<ScanOpT>(scan_op));

    _CCCL_IKET_RANGE_PUSH(SetInclusive);
    if (threadIdx.x == 0)
    {
      inclusive_prefix = scan_op(exclusive_prefix, block_aggregate);

      // Only anchor tiles publish INCLUSIVE; non-anchor tiles stay at PARTIAL.
      if (tile_idx % detail::warp_threads == 0)
      {
        tile_status.SetInclusive(tile_idx, inclusive_prefix);
      }

      _CUB::detail::uninitialized_copy_single(&temp_storage.exclusive_prefix, exclusive_prefix);
      _CUB::detail::uninitialized_copy_single(&temp_storage.inclusive_prefix, inclusive_prefix);
    }
    _CCCL_IKET_RANGE_POP();

    _CCCL_IKET_RANGE_POP();
    return exclusive_prefix;
  }

public:
  // BlockScan prefix callback functor.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE T operator()(T block_aggregate)
  {
    if constexpr (StableReductionOrder)
    {
      return lookback_stable_reduction_order(block_aggregate);
    }
    else
    {
      return lookback(block_aggregate);
    }
  }

  // Get the exclusive prefix stored in temporary storage
  _CCCL_DEVICE_API _CCCL_FORCEINLINE T GetExclusivePrefix()
  {
    return temp_storage.exclusive_prefix;
  }

  // Get the inclusive prefix stored in temporary storage
  _CCCL_DEVICE_API _CCCL_FORCEINLINE T GetInclusivePrefix()
  {
    return temp_storage.inclusive_prefix;
  }

  // Get the block aggregate stored in temporary storage
  _CCCL_DEVICE_API _CCCL_FORCEINLINE T GetBlockAggregate()
  {
    return temp_storage.block_aggregate;
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE int GetTileIdx() const
  {
    return tile_idx;
  }
};

CUB_NAMESPACE_END
