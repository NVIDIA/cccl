// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

//! @file
//! cub::DeviceFind provides device-wide, parallel operations for computing search across a sequence of data items
//! residing within device-accessible memory.

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <thrust/detail/config.h>

#include <cub/agent/agent_find.cuh>
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/detail/logging.cuh>
#include <cub/detail/max_sm_occupancy.cuh>
#include <cub/detail/policy_selector.cuh>
#include <cub/detail/ptx_version.cuh>
#include <cub/detail/sync_stream.cuh>
#include <cub/detail/type_size.cuh>
#include <cub/device/dispatch/tuning/tuning_find.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_macro.cuh> // suppresses kernel visibility warnings
#include <cub/util_namespace.cuh>
#include <cub/util_temporary_storage.cuh>

#include <thrust/detail/internal_functional.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/detail/normal_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/type_traits/unwrap_contiguous_iterator.h>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/__device/compute_capability.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__execution/env.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>
#include <cuda/std/tuple>

CUB_NAMESPACE_BEGIN

namespace detail::find
{
// Only speculate on side-effect-free reads and built-in comparisons. A contiguous
// user iterator can still have observable effects when dereferenced.
template <typename Iterator, typename Predicate>
inline constexpr bool can_batch_adjacent_v = false;

template <typename It, typename T>
inline constexpr bool can_batch_adjacent_v<THRUST_NS_QUALIFIER::zip_iterator<::cuda::std::tuple<It, It>>,
                                           THRUST_NS_QUALIFIER::detail::tuple_binary_predicate<::cuda::std::less<T>>> =
  [] {
    using value_t = it_value_t<It>;
    using ptr_t   = THRUST_NS_QUALIFIER::device_ptr<value_t>;
    using cptr_t  = THRUST_NS_QUALIFIER::device_ptr<const value_t>;
    return (::cuda::std::is_same_v<value_t, ::cuda::std::int32_t>
            || ::cuda::std::is_same_v<value_t, ::cuda::std::int64_t>)
        && (::cuda::std::is_same_v<T, void> || ::cuda::std::is_same_v<T, value_t>)
        && (::cuda::std::is_same_v<It, value_t*> || ::cuda::std::is_same_v<It, const value_t*>
            || ::cuda::std::is_same_v<It, ptr_t> || ::cuda::std::is_same_v<It, cptr_t>
            || ::cuda::std::is_same_v<It, THRUST_NS_QUALIFIER::detail::normal_iterator<ptr_t>>
            || ::cuda::std::is_same_v<It, THRUST_NS_QUALIFIER::detail::normal_iterator<cptr_t>>);
  }();

template <typename ValueType, typename OffsetT>
__launch_bounds__(1) _CCCL_KERNEL_ATTRIBUTES void init_found_pos_pointer(ValueType* found_pos_ptr, OffsetT num_items)
{
  // we immediately trigger launching the find kernel, before waiting for a previous kernel
  _CCCL_PDL_TRIGGER_NEXT_LAUNCH();
  _CCCL_PDL_GRID_DEPENDENCY_SYNC();
  *found_pos_ptr = num_items;
}

template <typename PolicySelector, typename IteratorT, typename OffsetT, typename PredicateT, bool BatchAdjacent = false>
#if _CCCL_HAS_CONCEPTS()
  requires find_policy_selector<PolicySelector>
#endif // _CCCL_HAS_CONCEPTS()
__launch_bounds__(int(_CUB::detail::current_policy<PolicySelector>().threads_per_block))
  _CCCL_KERNEL_ATTRIBUTES void find_kernel(
    IteratorT d_in, OffsetT num_items, OffsetT* found_pos_ptr, PredicateT predicate)
{
  constexpr FindIfPolicy policy = _CUB::detail::current_policy<PolicySelector>();
  using agent_find_t =
    agent_t<policy.threads_per_block,
            policy.items_per_thread,
            policy.vec_size,
            policy.load_modifier,
            IteratorT,
            OffsetT,
            PredicateT,
            BatchAdjacent>;

  __shared__ typename agent_find_t::TempStorage sresult;

  _CCCL_PDL_GRID_DEPENDENCY_SYNC();
  agent_find_t{sresult.Alias(), d_in, predicate, found_pos_ptr, num_items}.Process();
}

template <typename ValueType, typename OutputIteratorT>
__launch_bounds__(1)
  _CCCL_KERNEL_ATTRIBUTES void copy_final_result_to_output_iterator(ValueType* found_pos_ptr, OutputIteratorT d_out)
{
  _CCCL_PDL_GRID_DEPENDENCY_SYNC();
  *d_out = *found_pos_ptr;
}

template <typename InputIteratorT,
          typename OutputIteratorT,
          typename OffsetT,
          typename PredicateT,
          typename TuningEnvT = ::cuda::std::execution::env<>>
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t dispatch(
  void* d_temp_storage,
  size_t& temp_storage_bytes,
  InputIteratorT d_in,
  OutputIteratorT d_out,
  OffsetT num_items,
  PredicateT predicate,
  cudaStream_t stream,
  TuningEnvT = {})
{
  using default_policy_selector_t = policy_selector_from_types<it_value_t<InputIteratorT>>;
  using policy_selector_t = policy_selector_from_tuning_env_t<TuningEnvT, FindIfPolicy, default_policy_selector_t>;
#if _CCCL_HAS_CONCEPTS()
  static_assert(find_policy_selector<policy_selector_t>);
#endif // _CCCL_HAS_CONCEPTS()

  using output_t = it_value_t<OutputIteratorT>;

  // if the output iterator can be turned into a pointer, the value type is integral, and has the same size as OffsetT
  // (we tolerate a sign mismatch, because both the output value type and the offset type must be able to represent all
  // offsets), then we can just atomically write to the output pointer directly.
  static constexpr bool can_write_to_output_directly =
    THRUST_NS_QUALIFIER::is_contiguous_iterator_v<OutputIteratorT> && ::cuda::std::is_integral_v<output_t>
    && size_of<output_t> == sizeof(OffsetT);

  ::cuda::compute_capability cc{};
  if (const auto error = CubDebug(_CUB::detail::ptx_compute_cap(cc)))
  {
    return error;
  }

  const FindIfPolicy active_policy = policy_selector_t{}(cc);

  _CUB::detail::log_dispatch("DeviceFind", cc, active_policy);

  const int tile_size = active_policy.threads_per_block * active_policy.items_per_thread;
  const int num_tiles = static_cast<int>(::cuda::ceil_div(num_items, tile_size));

  int device_ordinal;
  if (const auto error = CubDebug(::cudaGetDevice(&device_ordinal)))
  {
    return error;
  }

  int sm_count;
  if (const auto error = CubDebug(::cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_ordinal)))
  {
    return error;
  }

  using unwrapped_input_iterator_t = THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator_t<InputIteratorT>;
  auto kernel_ptr                  = find_kernel<policy_selector_t, unwrapped_input_iterator_t, OffsetT, PredicateT>;

  // Keep small searches on the original kernel. Count comparisons, not input elements.
  if constexpr (can_batch_adjacent_v<unwrapped_input_iterator_t, PredicateT>)
  {
    constexpr int min_comparisons = 1 << 18;
    if ((cc == ::cuda::compute_capability{9, 0} || cc == ::cuda::compute_capability{10, 0})
        && num_items >= min_comparisons)
    {
      const auto inputs = d_in.get_iterator_tuple();
      if (::cuda::std::get<0>(inputs) == ::cuda::std::get<1>(inputs) + 1)
      {
        kernel_ptr = find_kernel<policy_selector_t, unwrapped_input_iterator_t, OffsetT, PredicateT, true>;
      }
    }
  }

  int find_if_sm_occupancy;
  if (const auto error =
        CubDebug(_CUB::MaxSmOccupancy(find_if_sm_occupancy, kernel_ptr, active_policy.threads_per_block)))
  {
    return error;
  }

  // no * CUB_SUBSCRIPTION_FACTOR(0) because max_blocks gets too big
  const int max_blocks       = find_if_sm_occupancy * sm_count;
  const int findif_grid_size = (::cuda::std::min) (num_tiles, max_blocks);

  // Temporary storage allocation requirements
  void* allocations[1]             = {};
  const size_t allocation_sizes[1] = {sizeof(OffsetT)};
  if (const auto error =
        CubDebug(_CUB::detail::alias_temporaries(d_temp_storage, temp_storage_bytes, allocations, allocation_sizes)))
  {
    return error;
  }

  if (d_temp_storage == nullptr)
  { // Return if the caller is simply requesting the size of the storage allocation
    return cudaSuccess;
  }

  OffsetT* found_pos_ptr = [&] { // NOLINT(misc-const-correctness)
    if constexpr (can_write_to_output_directly)
    {
      return reinterpret_cast<OffsetT*>(THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(d_out));
    }
    else
    {
      return static_cast<OffsetT*>(allocations[0]);
    }
  }();

  // use d_temp_storage as the intermediate device result to read and write from. Then store the final result in the
  // output iterator.
  if (const auto error = CubDebug(
        detail::TripleChevronFactory{}(1, 1, 0, stream, /* dependent_launch */ cc >= ::cuda::compute_capability{9, 0})
          .doit(init_found_pos_pointer<OffsetT, OffsetT>, found_pos_ptr, num_items)))
  {
    return error;
  }

  if (num_items != 0)
  {
    // Unwrap the input iterator to convert device_ptr<T> to T* (raw pointer). This ensures that dereferencing yields T&
    // instead of device_reference<T>, which is necessary for predicates that don't accept proxy types.
    auto d_in_unwrapped = THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(d_in);
    if (const auto error = CubDebug(
          detail::TripleChevronFactory{}(
            findif_grid_size,
            active_policy.threads_per_block,
            0,
            stream,
            /* dependent_launch */ cc >= ::cuda::compute_capability{9, 0})
            .doit(kernel_ptr, d_in_unwrapped, num_items, found_pos_ptr, predicate)))
    {
      return error;
    }
  }

  if constexpr (!can_write_to_output_directly)
  {
    if (const auto error = CubDebug(
          detail::TripleChevronFactory{}(1, 1, 0, stream, /* dependent_launch */ cc >= ::cuda::compute_capability{9, 0})
            .doit(copy_final_result_to_output_iterator<OffsetT, OutputIteratorT>, found_pos_ptr, d_out)))
    {
      return error;
    }
  }

  // Sync the stream if specified to flush runtime errors
  return CubDebug(_CUB::detail::DebugSyncStream(stream));
}
} // namespace detail::find
CUB_NAMESPACE_END
