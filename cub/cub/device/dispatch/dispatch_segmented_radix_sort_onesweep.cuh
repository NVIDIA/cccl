// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cub/detail/choose_offset.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/device/dispatch/kernels/kernel_segmented_radix_sort_onesweep.cuh>
#include <cub/device/dispatch/tuning/tuning_radix_sort.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__device/compute_capability.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_trivially_copyable.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::segmented_radix_sort::onesweep
{
// CUB's one-sweep agent packs a partial/global tag into the high two bits of a
// signed 32-bit portion offset. Keep the same conservative portion limit as
// DeviceRadixSort so the lookback payload cannot overflow those remaining
// bits. The actual portion length is rounded down to a whole one-sweep tile.
constexpr ::cuda::std::uint64_t max_unrounded_portion_items = (::cuda::std::uint64_t{1} << 28) - 1;

inline bool checked_add(::cuda::std::size_t lhs, ::cuda::std::size_t rhs, ::cuda::std::size_t& result)
{
  if (lhs > (::cuda::std::numeric_limits<::cuda::std::size_t>::max)() - rhs)
  {
    return false;
  }
  result = lhs + rhs;
  return true;
}

inline bool checked_multiply(::cuda::std::size_t lhs, ::cuda::std::size_t rhs, ::cuda::std::size_t& result)
{
  if (lhs != 0 && rhs > (::cuda::std::numeric_limits<::cuda::std::size_t>::max)() / lhs)
  {
    return false;
  }
  result = lhs * rhs;
  return true;
}

inline bool round_up_256(::cuda::std::size_t bytes, ::cuda::std::size_t& result)
{
  ::cuda::std::size_t padded = 0;
  if (!checked_add(bytes, ::cuda::std::size_t{255}, padded))
  {
    return false;
  }
  result = padded & ~::cuda::std::size_t{255};
  return true;
}

template <int NumAllocations>
inline cudaError_t alias_temporaries(
  void* d_temp_storage,
  ::cuda::std::size_t& temp_storage_bytes,
  void* (&allocations)[NumAllocations],
  const ::cuda::std::size_t (&allocation_sizes)[NumAllocations])
{
  ::cuda::std::size_t offsets[NumAllocations]{};
  ::cuda::std::size_t bytes_needed = 0;
  for (int allocation = 0; allocation < NumAllocations; ++allocation)
  {
    offsets[allocation]         = bytes_needed;
    ::cuda::std::size_t rounded = 0;
    if (!round_up_256(allocation_sizes[allocation], rounded) || !checked_add(bytes_needed, rounded, bytes_needed))
    {
      return cudaErrorInvalidValue;
    }
  }
  if (!checked_add(bytes_needed, ::cuda::std::size_t{255}, bytes_needed))
  {
    return cudaErrorInvalidValue;
  }

  if (d_temp_storage == nullptr)
  {
    temp_storage_bytes = bytes_needed;
    return cudaSuccess;
  }
  if (temp_storage_bytes < bytes_needed)
  {
    return cudaErrorInvalidValue;
  }

  const auto address         = reinterpret_cast<::cuda::std::uintptr_t>(d_temp_storage);
  const auto aligned_address = (address + ::cuda::std::uintptr_t{255}) & ~::cuda::std::uintptr_t{255};
  auto* const aligned        = reinterpret_cast<unsigned char*>(aligned_address);
  for (int allocation = 0; allocation < NumAllocations; ++allocation)
  {
    allocations[allocation] = aligned + offsets[allocation];
  }
  return cudaSuccess;
}

inline ::cuda::std::uint64_t
capacity_for(::cuda::std::uint64_t num_items, ::cuda::std::uint64_t num_segments, ::cuda::std::uint64_t tile_items)
{
  const ::cuda::std::uint64_t positive_segments = (::cuda::std::min) (num_items, num_segments);
  return positive_segments + (num_items - positive_segments) / tile_items;
}

inline int radix_pass_count(int begin_bit, int end_bit, int radix_bits)
{
  const int bits = end_bit - begin_bit;
  return bits == 0 ? 0 : (bits + radix_bits - 1) / radix_bits;
}

// The segment ranges must be disjoint and lie within the input extent. Empty and reversed
// ranges are ignored. A positive segment length must fit in a signed 32-bit integer.
// The caller owns the alternate output buffers and must keep the input intact unless
// overwrite_input is set. MaxPortionItems can be reduced to exercise cross-portion carry.
template <bool Descending,
          ::cuda::std::uint64_t MaxPortionItems = max_unrounded_portion_items,
          typename KeyT,
          typename ValueT,
          typename BeginOffsetIteratorT,
          typename EndOffsetIteratorT,
          typename LauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY>
_CCCL_HOST_API cudaError_t dispatch(
  void* d_temp_storage,
  ::cuda::std::size_t& temp_storage_bytes,
  const KeyT* d_keys_in,
  KeyT* d_keys_out,
  const ValueT* d_values_in,
  ValueT* d_values_out,
  ::cuda::std::int64_t num_items,
  ::cuda::std::int64_t num_segments,
  BeginOffsetIteratorT begin_offsets,
  EndOffsetIteratorT end_offsets,
  int begin_bit,
  int end_bit,
  bool overwrite_input,
  cudaStream_t stream,
  int* executed_passes             = nullptr,
  LauncherFactory launcher_factory = {})
{
  static_assert(MaxPortionItems > 0 && MaxPortionItems <= max_unrounded_portion_items);
  using offset_t          = choose_offset_t<::cuda::std::int64_t>;
  using policy_selector_t = radix_sort::policy_selector_from_types<KeyT, ValueT, offset_t>;
  using begin_offset_t    = typename ::cuda::std::iterator_traits<BeginOffsetIteratorT>::value_type;
  using end_offset_t      = typename ::cuda::std::iterator_traits<EndOffsetIteratorT>::value_type;

  static_assert(::cuda::std::is_integral_v<begin_offset_t>, "segment beginning offsets must be integral");
  static_assert(::cuda::std::is_integral_v<end_offset_t>, "segment ending offsets must be integral");
  static_assert(sizeof(KeyT) == 1 || sizeof(KeyT) == 2 || sizeof(KeyT) == 4 || sizeof(KeyT) == 8,
                "radix keys must contain 8, 16, 32, or 64 bits");
  static_assert(::cuda::std::is_arithmetic_v<KeyT> && !::cuda::std::is_same_v<KeyT, bool>,
                "radix keys must be built-in integral or floating-point types");
  static_assert(::cuda::std::is_same_v<ValueT, NullType> || ::cuda::std::is_trivially_copyable_v<ValueT>,
                "radix-sort values must be trivially copyable");
  static_assert(::cuda::std::is_same_v<ValueT, NullType> || sizeof(ValueT) <= 16,
                "radix-sort values larger than 16 bytes are not supported");

  if (executed_passes != nullptr)
  {
    *executed_passes = 0;
  }

  constexpr int key_bits = static_cast<int>(sizeof(KeyT) * 8);
  if (num_items < 0 || num_segments < 0 || num_segments > (::cuda::std::numeric_limits<int>::max)() || begin_bit < 0
      || end_bit < begin_bit || end_bit > key_bits)
  {
    return cudaErrorInvalidValue;
  }
  if (num_items == 0 || num_segments == 0 || (overwrite_input && begin_bit == end_bit))
  {
    if (d_temp_storage == nullptr)
    {
      temp_storage_bytes = 1;
    }
    return cudaSuccess;
  }

  ::cuda::compute_capability compute_capability{};
  cudaError_t status = launcher_factory.PtxComputeCap(compute_capability);
  if (status != cudaSuccess)
  {
    return status;
  }
  const auto policy = policy_selector_t{}(compute_capability);
  if (policy.histogram.radix_bits != policy.onesweep.radix_bits
      || policy.exclusive_sum.radix_bits != policy.onesweep.radix_bits || policy.histogram.threads_per_block <= 0
      || policy.histogram.items_per_thread <= 0 || policy.onesweep.threads_per_block <= 0
      || policy.onesweep.items_per_thread <= 0 || policy.exclusive_sum.threads_per_block <= 0)
  {
    return cudaErrorInvalidConfiguration;
  }

  const int radix_bits   = policy.onesweep.radix_bits;
  const int radix_digits = 1 << radix_bits;
  const int num_passes   = radix_pass_count(begin_bit, end_bit, radix_bits);
  if (num_passes != 0 && policy.algorithm != RadixSortAlgorithm::onesweep)
  {
    return cudaErrorNotSupported;
  }
  if (executed_passes != nullptr)
  {
    *executed_passes = num_passes;
  }

  const ::cuda::std::uint64_t onesweep_tile_items =
    static_cast<::cuda::std::uint64_t>(policy.onesweep.threads_per_block) * policy.onesweep.items_per_thread;
  const ::cuda::std::uint64_t histogram_tile_items =
    static_cast<::cuda::std::uint64_t>(policy.histogram.threads_per_block) * policy.histogram.items_per_thread;
  const ::cuda::std::uint64_t portion_items = MaxPortionItems / onesweep_tile_items * onesweep_tile_items;
  if (onesweep_tile_items == 0U || histogram_tile_items == 0U || portion_items == 0U
      || onesweep_tile_items > (::cuda::std::numeric_limits<unsigned int>::max)()
      || histogram_tile_items > (::cuda::std::numeric_limits<unsigned int>::max)()
      || portion_items > (::cuda::std::numeric_limits<unsigned int>::max)())
  {
    return cudaErrorInvalidConfiguration;
  }

  const ::cuda::std::uint64_t item_count                = static_cast<::cuda::std::uint64_t>(num_items);
  const ::cuda::std::uint64_t segment_count             = static_cast<::cuda::std::uint64_t>(num_segments);
  const ::cuda::std::uint64_t tile_capacity64           = capacity_for(item_count, segment_count, onesweep_tile_items);
  const ::cuda::std::uint64_t histogram_tile_capacity64 = capacity_for(item_count, segment_count, histogram_tile_items);
  const ::cuda::std::uint64_t portion_capacity64        = capacity_for(item_count, segment_count, portion_items);
  const ::cuda::std::uint64_t max_grid_x =
    static_cast<::cuda::std::uint64_t>((::cuda::std::numeric_limits<int>::max)());
  if (tile_capacity64 == 0U || tile_capacity64 > max_grid_x || histogram_tile_capacity64 == 0U
      || histogram_tile_capacity64 > max_grid_x || portion_capacity64 == 0U || portion_capacity64 > max_grid_x)
  {
    return cudaErrorInvalidValue;
  }

  const unsigned int tile_capacity           = static_cast<unsigned int>(tile_capacity64);
  const unsigned int histogram_tile_capacity = static_cast<unsigned int>(histogram_tile_capacity64);
  const unsigned int portion_capacity        = static_cast<unsigned int>(portion_capacity64);
  const ::cuda::std::uint64_t max_segment_items =
    (::cuda::std::min) (item_count, static_cast<::cuda::std::uint64_t>((::cuda::std::numeric_limits<int>::max)()));
  const ::cuda::std::uint64_t max_portion_levels64 = (max_segment_items - 1U) / portion_items + 1U;
  if (max_portion_levels64 > max_grid_x)
  {
    return cudaErrorInvalidValue;
  }
  const unsigned int max_portion_levels = static_cast<unsigned int>(max_portion_levels64);

  ::cuda::std::size_t segment_bytes        = 0;
  ::cuda::std::size_t portion_bytes        = 0;
  ::cuda::std::size_t tile_work_bytes      = 0;
  ::cuda::std::size_t histogram_work_bytes = 0;
  ::cuda::std::size_t bin_items            = 0;
  ::cuda::std::size_t bin_bytes            = 0;
  ::cuda::std::size_t lookback_items       = 0;
  ::cuda::std::size_t lookback_bytes       = 0;
  ::cuda::std::size_t counter_items        = 0;
  ::cuda::std::size_t counter_bytes        = 0;
  ::cuda::std::size_t keys_scratch_bytes   = 0;
  ::cuda::std::size_t values_scratch_bytes = 0;

  const bool sizes_fit =
    checked_multiply(static_cast<::cuda::std::size_t>(num_segments), sizeof(segment_metadata), segment_bytes)
    && checked_multiply(static_cast<::cuda::std::size_t>(portion_capacity), sizeof(portion_metadata), portion_bytes)
    && checked_multiply(static_cast<::cuda::std::size_t>(tile_capacity), sizeof(tile_work), tile_work_bytes)
    && checked_multiply(
      static_cast<::cuda::std::size_t>(histogram_tile_capacity), sizeof(histogram_work), histogram_work_bytes)
    && checked_multiply(
      static_cast<::cuda::std::size_t>(portion_capacity), static_cast<::cuda::std::size_t>(num_passes), bin_items)
    && checked_multiply(bin_items, static_cast<::cuda::std::size_t>(radix_digits), bin_items)
    && checked_multiply(bin_items, sizeof(offset_t), bin_bytes)
    && checked_multiply(
      static_cast<::cuda::std::size_t>(tile_capacity), static_cast<::cuda::std::size_t>(radix_digits), lookback_items)
    && checked_multiply(lookback_items, sizeof(int), lookback_bytes)
    && checked_multiply(
      static_cast<::cuda::std::size_t>(portion_capacity), static_cast<::cuda::std::size_t>(num_passes), counter_items)
    && checked_multiply(counter_items, sizeof(int), counter_bytes)
    && (overwrite_input || num_passes <= 1
        || checked_multiply(static_cast<::cuda::std::size_t>(num_items), sizeof(KeyT), keys_scratch_bytes))
    && (::cuda::std::is_same_v<ValueT, NullType> || overwrite_input || num_passes <= 1
        || checked_multiply(static_cast<::cuda::std::size_t>(num_items), sizeof(ValueT), values_scratch_bytes));
  if (!sizes_fit)
  {
    return cudaErrorInvalidValue;
  }

  void* allocations[10]{};
  const ::cuda::std::size_t allocation_sizes[10]{
    sizeof(queue_state),
    segment_bytes,
    portion_bytes,
    tile_work_bytes,
    histogram_work_bytes,
    num_passes == 0 ? 0U : bin_bytes,
    num_passes == 0 ? 0U : lookback_bytes,
    num_passes == 0 ? 0U : counter_bytes,
    keys_scratch_bytes,
    values_scratch_bytes};
  status = alias_temporaries(d_temp_storage, temp_storage_bytes, allocations, allocation_sizes);
  if (status != cudaSuccess || d_temp_storage == nullptr)
  {
    return status;
  }

  if (d_keys_in == nullptr || d_keys_out == nullptr
      || (!::cuda::std::is_same_v<ValueT, NullType> && (d_values_in == nullptr || d_values_out == nullptr)))
  {
    return cudaErrorInvalidValue;
  }

  auto* state                = static_cast<queue_state*>(allocations[0]);
  auto* segments             = static_cast<segment_metadata*>(allocations[1]);
  auto* portions             = static_cast<portion_metadata*>(allocations[2]);
  auto* tile_work_items      = static_cast<tile_work*>(allocations[3]);
  auto* histogram_work_items = static_cast<histogram_work*>(allocations[4]);
  auto* bins                 = static_cast<offset_t*>(allocations[5]);
  auto* lookback             = static_cast<int*>(allocations[6]);
  auto* counters             = static_cast<int*>(allocations[7]);
  auto* keys_scratch         = static_cast<KeyT*>(allocations[8]);
  auto* values_scratch       = static_cast<ValueT*>(allocations[9]);

  status = launcher_factory.MemsetAsync(state, 0, sizeof(queue_state), stream);
  if (status != cudaSuccess)
  {
    return status;
  }
  if (num_passes != 0)
  {
    status = launcher_factory.MemsetAsync(bins, 0, bin_bytes, stream);
    if (status != cudaSuccess)
    {
      return status;
    }
    status = launcher_factory.MemsetAsync(counters, 0, counter_bytes, stream);
    if (status != cudaSuccess)
    {
      return status;
    }
  }

  status =
    launcher_factory(static_cast<unsigned int>(num_segments), 256, 0, stream)
      .doit(
        build_metadata_kernel<BeginOffsetIteratorT, EndOffsetIteratorT>,
        begin_offsets,
        end_offsets,
        static_cast<unsigned int>(num_segments),
        num_items,
        static_cast<unsigned int>(onesweep_tile_items),
        static_cast<unsigned int>(histogram_tile_items),
        static_cast<unsigned int>(portion_items),
        tile_capacity,
        histogram_tile_capacity,
        portion_capacity,
        segments,
        portions,
        tile_work_items,
        histogram_work_items,
        state);
  if (status != cudaSuccess)
  {
    return status;
  }

  if (num_passes == 0)
  {
    return launcher_factory(tile_capacity, 256, 0, stream)
      .doit(copy_segments_kernel<KeyT, ValueT>,
            d_keys_in,
            d_keys_out,
            d_values_in,
            d_values_out,
            static_cast<unsigned int>(onesweep_tile_items),
            segments,
            portions,
            tile_work_items,
            state);
  }

  status =
    launcher_factory(histogram_tile_capacity, policy.histogram.threads_per_block, 0, stream)
      .doit(segmented_histogram_kernel<policy_selector_t, Descending, KeyT, offset_t>,
            d_keys_in,
            begin_bit,
            end_bit,
            num_passes,
            radix_digits,
            segments,
            histogram_work_items,
            state,
            bins);
  if (status != cudaSuccess)
  {
    return status;
  }

  const dim3 scan_grid(static_cast<unsigned int>(num_segments), static_cast<unsigned int>(num_passes));
  status =
    launcher_factory(scan_grid, policy.exclusive_sum.threads_per_block, 0, stream)
      .doit(segmented_exclusive_sum_kernel<policy_selector_t, offset_t>,

            segments,
            static_cast<unsigned int>(num_segments),
            num_passes,
            bins);
  if (status != cudaSuccess)
  {
    return status;
  }

  const bool first_pass_writes_output = (num_passes & 1) != 0;
  const KeyT* current_keys            = d_keys_in;
  KeyT* next_keys              = overwrite_input ? d_keys_out : (first_pass_writes_output ? d_keys_out : keys_scratch);
  const ValueT* current_values = d_values_in;
  ValueT* next_values = overwrite_input ? d_values_out : (first_pass_writes_output ? d_values_out : values_scratch);

  int current_bit = begin_bit;
  for (int pass = 0; pass < num_passes; ++pass)
  {
    const int pass_bits = (::cuda::std::min) (radix_bits, end_bit - current_bit);
    for (unsigned int portion_level = 0; portion_level < max_portion_levels; ++portion_level)
    {
      status = launcher_factory.MemsetAsync(lookback, 0, lookback_bytes, stream);
      if (status != cudaSuccess)
      {
        return status;
      }
      status =
        launcher_factory(tile_capacity, policy.onesweep.threads_per_block, 0, stream)
          .doit(
            segmented_onesweep_kernel<policy_selector_t, Descending, KeyT, ValueT, offset_t>,
            lookback,
            counters,
            bins,
            next_keys,
            current_keys,
            next_values,
            current_values,
            current_bit,
            pass_bits,
            pass,
            num_passes,
            radix_digits,
            portion_level,
            segments,
            portions,
            tile_work_items,
            state);
      if (status != cudaSuccess)
      {
        return status;
      }
    }

    current_bit += pass_bits;
    current_keys = next_keys;
    next_keys = next_keys == d_keys_out ? (overwrite_input ? const_cast<KeyT*>(d_keys_in) : keys_scratch) : d_keys_out;
    if constexpr (!::cuda::std::is_same_v<ValueT, NullType>)
    {
      current_values = next_values;
      next_values    = next_values == d_values_out
                       ? (overwrite_input ? const_cast<ValueT*>(d_values_in) : values_scratch)
                       : d_values_out;
    }
  }

  return current_bit == end_bit ? cudaSuccess : cudaErrorInvalidValue;
}
} // namespace detail::segmented_radix_sort::onesweep

CUB_NAMESPACE_END
