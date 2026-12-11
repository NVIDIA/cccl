// SPDX-FileCopyrightText: Copyright (c) 2011-2022, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#pragma once

#include <cuda/__cccl_config>

#ifndef CCCL_DISABLE_NVRTC_COMPATIBILITY_CHECK
#  if _CCCL_CUDA_COMPILER(NVRTC)
#    error \
      "Including <cub/device/device_merge_sort.cuh> is not supported when compiling with NVRTC. Include block-, warp-, or thread-level primitives instead (e.g. <cub/block/block_reduce.cuh>). You can define CCCL_DISABLE_NVRTC_COMPATIBILITY_CHECK to disable this warning."
#  endif // _CCCL_CUDA_COMPILER(NVRTC)
#endif // CCCL_DISABLE_NVRTC_COMPATIBILITY_CHECK

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/choose_offset.cuh>
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/env_dispatch.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/policy_selector.cuh>
#include <cub/device/dispatch/dispatch_merge_sort.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__execution/require.h>
#include <cuda/__execution/shared_memory_carveout.h>
#include <cuda/__nvtx/nvtx.h>
#include <cuda/std/__execution/env.h>
#include <cuda/std/__type_traits/decay.h>

CUB_NAMESPACE_BEGIN

/**
 * @brief DeviceMergeSort provides device-wide, parallel operations for
 *        computing a merge sort across a sequence of data items residing within
 *        device-accessible memory.
 *
 * @par Overview
 * - DeviceMergeSort arranges items into ascending order using a comparison
 *   functor with less-than semantics. Merge sort can handle arbitrary types (as
 *   long as a value of these types is a model of [LessThan Comparable]) and
 *   comparison functors, but is slower than DeviceRadixSort when sorting
 *   arithmetic types into ascending/descending order.
 * - Another difference from RadixSort is the fact that DeviceMergeSort can
 *   handle arbitrary random-access iterators, as shown below.
 *
 * @par A Simple Example
 * @par
 * The code snippet below illustrates a thrust reverse iterator usage.
 * @par
 * @code
 * #include <cub/cub.cuh>  // or equivalently <cub/device/device_merge_sort.cuh>
 *
 * struct CustomLess
 * {
 *   template <typename DataType>
 *   __device__ bool operator()(const DataType &lhs, const DataType &rhs)
 *   {
 *     return lhs < rhs;
 *   }
 * };
 *
 * // Declare, allocate, and initialize device-accessible pointers
 * // for sorting data
 * thrust::device_vector<KeyType> d_keys(num_items);
 * thrust::device_vector<DataType> d_values(num_items);
 * // ...
 *
 * // Initialize iterator
 * using KeyIterator = typename thrust::device_vector<KeyType>::iterator;
 * cuda::std::reverse_iterator<KeyIterator> reverse_iter(d_keys.end());
 *
 * // Determine temporary device storage requirements
 * size_t temp_storage_bytes = 0;
 * cub::DeviceMergeSort::SortPairs(
 *   nullptr,
 *   temp_storage_bytes,
 *   reverse_iter,
 *   thrust::raw_pointer_cast(d_values.data()),
 *   num_items,
 *   CustomLess());
 *
 * // Allocate temporary storage
 * cudaMalloc(&d_temp_storage, temp_storage_bytes);
 *
 * // Run sorting operation
 * cub::DeviceMergeSort::SortPairs(
 *   d_temp_storage,
 *   temp_storage_bytes,
 *   reverse_iter,
 *   thrust::raw_pointer_cast(d_values.data()),
 *   num_items,
 *   CustomLess());
 * @endcode
 *
 * @rst
 *
 * Tuning
 * +++++++++++++++++++++++++++++++++++++++++++++
 *
 * All algorithms in DeviceMergeSort can be tuned by passing a custom :ref:`policy selector
 * <cub-policy-selectors>` that returns a :cpp:struct:`cub::MergeSortPolicy`, as shown in the example below:
 *
 *  .. literalinclude:: ../../../cub/test/catch2_test_device_merge_sort_env_api.cu
 *      :language: c++
 *      :dedent:
 *      :start-after: example-begin sort-pairs-policy-selector
 *      :end-before: example-end sort-pairs-policy-selector
 *
 *  .. literalinclude:: ../../../cub/test/catch2_test_device_merge_sort_env_api.cu
 *      :language: c++
 *      :dedent:
 *      :start-after: example-begin sort-pairs-tuning
 *      :end-before: example-end sort-pairs-tuning
 * @endrst
 *
 * [LessThan Comparable]: https://en.cppreference.com/w/cpp/named_req/LessThanComparable
 */
struct DeviceMergeSort
{
private:
  // Name reported for NVTX ranges
  _CCCL_HOST_DEVICE_API static constexpr auto GetName() -> const char*
  {
    return "cub::DeviceMergeSort";
  }

  struct carveout_launcher_factory : detail::TripleChevronFactory
  {
    int carveout;

    CUB_RUNTIME_FUNCTION explicit carveout_launcher_factory(int value)
        : carveout(value)
    {}

    CUB_RUNTIME_FUNCTION auto
    operator()(dim3 grid, dim3 block, size_t shared_mem, cudaStream_t stream, bool dependent_launch = false) const
    {
      return detail::TripleChevronFactory{}(grid, block, shared_mem, stream, dependent_launch, dim3{0, 0, 0}, carveout);
    }
  };

  // TODO(bgruber): I would ideally like to have the logic of extracting the policy selector from the tuning environment
  // inside the dispatch function, but this will not work with CCCL.C, which needs to pass a stateful policy selector.
  // Refactor this once we have a host code JIT compiler.
  template <typename KeyInputIteratorT,
            typename ValueInputIteratorT,
            typename KeyIteratorT,
            typename ValueIteratorT,
            typename NumItemsT,
            typename CompareOpT,
            typename TuningEnvT,
            typename EnvT>
  CUB_RUNTIME_FUNCTION static auto select_tuning_and_dispatch(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyInputIteratorT d_input_keys,
    ValueInputIteratorT d_input_values,
    KeyIteratorT d_output_keys,
    ValueIteratorT d_output_values,
    NumItemsT num_items,
    CompareOpT compare_op,
    cudaStream_t stream,
    TuningEnvT,
    const EnvT& env)
  {
    using default_policy_selector_t = detail::merge_sort::policy_selector_from_types<KeyIteratorT>;
    using policy_selector_t =
      detail::policy_selector_from_tuning_env_t<TuningEnvT, MergeSortPolicy, default_policy_selector_t>;
    using query_t = ::cuda::execution::__get_shared_memory_carveout_t;

    if constexpr (::cuda::std::execution::__queryable_with<EnvT, query_t>)
    {
      const int carveout = query_t{}(env);

      using kernel_source_t = detail::merge_sort::DeviceMergeSortKernelSource<
        policy_selector_t,
        KeyInputIteratorT,
        ValueInputIteratorT,
        KeyIteratorT,
        ValueIteratorT,
        NumItemsT,
        CompareOpT>;

      return _CUB::detail::merge_sort::dispatch(
        d_temp_storage,
        temp_storage_bytes,
        d_input_keys,
        d_input_values,
        d_output_keys,
        d_output_values,
        num_items,
        compare_op,
        stream,
        policy_selector_t{},
        kernel_source_t{},
        carveout_launcher_factory{carveout});
    }
    else
    {
      return _CUB::detail::merge_sort::dispatch(
        d_temp_storage,
        temp_storage_bytes,
        d_input_keys,
        d_input_values,
        d_output_keys,
        d_output_values,
        num_items,
        compare_op,
        stream,
        policy_selector_t{});
    }
  }

  // Internal version without NVTX range
  template <typename KeyIteratorT, typename ValueIteratorT, typename NumItemsT, typename CompareOpT, typename EnvT>
  CUB_RUNTIME_FUNCTION static cudaError_t SortPairsNoNVTX(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyIteratorT d_keys,
    ValueIteratorT d_values,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env)
  {
    using offset_t = detail::choose_offset_t<NumItemsT>;

    return _CUB::detail::dispatch_with_env(
      d_temp_storage, temp_storage_bytes, env, [&](auto tuning_env, void* storage, size_t& bytes, auto stream) {
        return select_tuning_and_dispatch(
          storage,
          bytes,
          d_keys,
          d_values,
          d_keys,
          d_values,
          static_cast<offset_t>(num_items),
          compare_op,
          stream,
          tuning_env,
          env);
      });
  }

public:
  /**
   * @brief Sorts items using a merge sorting method.
   *
   * @par
   * SortPairs is not guaranteed to be stable. That is, suppose that i and j are
   * equivalent: neither one is less than the other. It is not guaranteed
   * that the relative order of these two elements will be preserved by sort.
   *
   * @par Snippet
   * The code snippet below illustrates the sorting of a device vector of `int`
   * keys with associated vector of `int` values.
   * @par
   * @code
   * #include <cub/cub.cuh>
   * // or equivalently <cub/device/device_merge_sort.cuh>
   *
   * // Declare, allocate, and initialize device-accessible pointers for
   * // sorting data
   * int  num_items;       // e.g., 7
   * int  *d_keys;         // e.g., [8, 6, 6, 5, 3, 0, 9]
   * int  *d_values;       // e.g., [0, 1, 2, 3, 4, 5, 6]
   * ...
   *
   * // Initialize comparator
   * CustomOpT custom_op;
   *
   * // Determine temporary device storage requirements
   * void *d_temp_storage = nullptr;
   * size_t temp_storage_bytes = 0;
   * cub::DeviceMergeSort::SortPairs(
   *   d_temp_storage, temp_storage_bytes,
   *   d_keys, d_values, num_items, custom_op);
   *
   * // Allocate temporary storage
   * cudaMalloc(&d_temp_storage, temp_storage_bytes);
   *
   * // Run sorting operation
   * cub::DeviceMergeSort::SortPairs(
   *   d_temp_storage, temp_storage_bytes,
   *   d_keys, d_values, num_items, custom_op);
   *
   * // d_keys      <-- [0, 3, 5, 6, 6, 8, 9]
   * // d_values    <-- [5, 4, 3, 2, 1, 0, 6]
   *
   * @endcode
   *
   * @tparam KeyIteratorT
   *   is a model of [Random Access Iterator]. `KeyIteratorT` is mutable, and
   *   its `value_type` is a model of [LessThan Comparable]. This `value_type`'s
   *   ordering relation is a *strict weak ordering* as defined in
   *   the [LessThan Comparable] requirements.
   *
   * @tparam ValueIteratorT
   *   is a model of [Random Access Iterator], and `ValueIteratorT` is mutable.
   *
   * @tparam NumItemsT
   *   is an integer type for the number of items.
   *
   * @tparam CompareOpT
   *   is a type of callable object with the signature
   *   `bool operator()(KeyT lhs, KeyT rhs)` that models
   *   the [Strict Weak Ordering] concept.
   *
   * @tparam EnvT
   *   **[inferred]** Execution environment type. Default is `cuda::std::execution::env<>`.
   *   Supports customization of the stream via `cuda::get_stream` and of the tuning via
   *   `cuda::execution::tune`.
   *
   * @param[in] d_temp_storage
   *   @devicestorage
   *
   * @param[in,out] temp_storage_bytes
   *   Reference to size in bytes of `d_temp_storage` allocation
   *
   * @param[in,out] d_keys
   *   Pointer to the input sequence of unsorted input keys
   *
   * @param[in,out] d_values
   *   Pointer to the input sequence of unsorted input values
   *
   * @param[in] num_items
   *   Number of items to sort
   *
   * @param[in] compare_op
   *   Comparison function object which returns true if the first argument is
   *   ordered before the second
   *
   * @param[in] env
   *   **[optional]** Execution environment. Default is `cuda::std::execution::env{}`.
   *
   * [Random Access Iterator]: https://en.cppreference.com/w/cpp/iterator/random_access_iterator
   * [Strict Weak Ordering]: https://en.cppreference.com/w/cpp/concepts/strict_weak_order
   * [LessThan Comparable]: https://en.cppreference.com/w/cpp/named_req/LessThanComparable
   *
   * @rst
   * .. versionadded:: 2.2.0
   *    First appears in CUDA Toolkit 12.3.
   * @endrst
   */
  template <typename KeyIteratorT,
            typename ValueIteratorT,
            typename NumItemsT,
            typename CompareOpT,
            typename EnvT = ::cuda::std::execution::env<>>
  CUB_RUNTIME_FUNCTION static cudaError_t SortPairs(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyIteratorT d_keys,
    ValueIteratorT d_values,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE_IF(d_temp_storage, GetName());
    return SortPairsNoNVTX(d_temp_storage, temp_storage_bytes, d_keys, d_values, num_items, compare_op, env);
  }

  //! @rst
  //! Sorts items using a merge sorting method.
  //!
  //! .. versionadded:: 3.4.0
  //!    First appears in CUDA Toolkit 13.4.
  //!
  //! This is an environment-based API that allows customization of:
  //!
  //! - Stream: Query via ``cuda::get_stream``
  //! - Memory resource: Query via ``cuda::mr::get_memory_resource``
  //! - Shared memory carveout: Set via ``cuda::execution::shared_memory_carveout``.
  //!   Values from 0 to 100 specify the preferred percentage of the shared memory/L1 cache capacity
  //!   allocated to shared memory. This is a hint, not a guarantee.
  //!   A value of -1 preserves the default launch behavior.
  //!   Non-default preferences require CUDA Toolkit 12.5 or newer for kernel launches.
  //!
  //! - SortPairs is not guaranteed to be stable.
  //!
  //! Snippet
  //! +++++++++++++++++++++++++++++++++++++++++++++
  //!
  //! .. literalinclude:: ../../../cub/test/catch2_test_device_merge_sort_env_api.cu
  //!     :language: c++
  //!     :dedent:
  //!     :start-after: example-begin sort-pairs-env
  //!     :end-before: example-end sort-pairs-env
  //!
  //! @endrst
  //!
  //! @tparam KeyIteratorT
  //!   **[inferred]** Random-access iterator type for keys @iterator
  //!
  //! @tparam ValueIteratorT
  //!   **[inferred]** Random-access iterator type for values @iterator
  //!
  //! @tparam NumItemsT
  //!   **[inferred]** Integer type for the number of items
  //!
  //! @tparam CompareOpT
  //!   **[inferred]** Comparison function object type
  //!
  //! @tparam EnvT
  //!   **[inferred]** Execution environment type
  //!
  //! @param[in,out] d_keys
  //!   Keys to sort
  //!
  //! @param[in,out] d_values
  //!   Values corresponding to keys
  //!
  //! @param[in] num_items
  //!   Number of items to sort
  //!
  //! @param[in] compare_op
  //!   Comparison function object
  //!
  //! @param[in] env
  //!   @rst
  //!   **[optional]** Execution environment. Default is ``cuda::std::execution::env{}``.
  //!   @endrst
  template <typename KeyIteratorT,
            typename ValueIteratorT,
            typename NumItemsT,
            typename CompareOpT,
            typename EnvT = ::cuda::std::execution::env<>>
  [[nodiscard]] CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE static cudaError_t SortPairs(
    KeyIteratorT d_keys, ValueIteratorT d_values, NumItemsT num_items, CompareOpT compare_op, const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE(GetName());

    using offset_t = detail::choose_offset_t<NumItemsT>;
    return _CUB::detail::dispatch_with_env(env, [&](auto tuning_env, void* storage, size_t& bytes, auto stream) {
      return select_tuning_and_dispatch(
        storage,
        bytes,
        d_keys,
        d_values,
        d_keys,
        d_values,
        static_cast<offset_t>(num_items),
        compare_op,
        stream,
        tuning_env,
        env);
    });
  }

  /**
   * @brief Sorts items using a merge sorting method.
   *
   * @par
   * - SortPairsCopy is not guaranteed to be stable. That is, suppose
   *   that `i` and `j` are equivalent: neither one is less than the
   *   other. It is not guaranteed that the relative order of these
   *   two elements will be preserved by sort.
   * - Input arrays `d_input_keys` and `d_input_values` are not modified.
   * - Note that the behavior is undefined if the input and output ranges
   *   overlap in any way.
   *
   * @par Snippet
   * The code snippet below illustrates the sorting of a device vector of
   * `int` keys with associated vector of `int` values.
   * @par
   * @code
   * #include <cub/cub.cuh>
   * // or equivalently <cub/device/device_merge_sort.cuh>
   *
   * // Declare, allocate, and initialize device-accessible pointers
   * // for sorting data
   * int  num_items;       // e.g., 7
   * int  *d_keys;         // e.g., [8, 6, 6, 5, 3, 0, 9]
   * int  *d_values;       // e.g., [0, 1, 2, 3, 4, 5, 6]
   * ...
   *
   * // Initialize comparator
   * CustomOpT custom_op;
   *
   * // Determine temporary device storage requirements
   * void *d_temp_storage = nullptr;
   * size_t temp_storage_bytes = 0;
   * cub::DeviceMergeSort::SortPairsCopy(
   *   d_temp_storage, temp_storage_bytes,
   *   d_keys, d_values, num_items, custom_op);
   *
   * // Allocate temporary storage
   * cudaMalloc(&d_temp_storage, temp_storage_bytes);
   *
   * // Run sorting operation
   * cub::DeviceMergeSort::SortPairsCopy(
   *   d_temp_storage, temp_storage_bytes,
   *   d_keys, d_values, num_items, custom_op);
   *
   * // d_keys      <-- [0, 3, 5, 6, 6, 8, 9]
   * // d_values    <-- [5, 4, 3, 2, 1, 0, 6]
   *
   * @endcode
   *
   * @tparam KeyInputIteratorT
   *   is a model of [Random Access Iterator]. Its `value_type` is a model of
   *   [LessThan Comparable]. This `value_type`'s ordering relation is a
   *   *strict weak ordering* as defined in the [LessThan Comparable]
   *   requirements.
   *
   * @tparam ValueInputIteratorT
   *   is a model of [Random Access Iterator].
   *
   * @tparam KeyIteratorT
   *   is a model of [Random Access Iterator]. `KeyIteratorT` is mutable, and
   *   its `value_type` is a model of [LessThan Comparable]. This `value_type`'s
   *   ordering relation is a *strict weak ordering* as defined in
   *   the [LessThan Comparable] requirements.
   *
   * @tparam ValueIteratorT
   *   is a model of [Random Access Iterator], and `ValueIteratorT` is mutable.
   *
   * @tparam NumItemsT
   *   is an integer type for the number of items.
   *
   * @tparam CompareOpT
   *   is a type of callable object with the signature
   *   `bool operator()(KeyT lhs, KeyT rhs)` that models
   *   the [Strict Weak Ordering] concept.
   *
   * @tparam EnvT
   *   **[inferred]** Execution environment type. Default is `cuda::std::execution::env<>`.
   *   Supports customization of the stream via `cuda::get_stream` and of the tuning via
   *   `cuda::execution::tune`.
   *
   * @param[in] d_temp_storage
   *   @devicestorage
   *
   * @param[in,out] temp_storage_bytes
   *   Reference to size in bytes of `d_temp_storage` allocation
   *
   * @param[in] d_input_keys
   *   Pointer to the input sequence of unsorted input keys
   *
   * @param[in] d_input_values
   *   Pointer to the input sequence of unsorted input values
   *
   * @param[out] d_output_keys
   *   Pointer to the output sequence of sorted input keys
   *
   * @param[out] d_output_values
   *   Pointer to the output sequence of sorted input values
   *
   * @param[in] num_items
   *   Number of items to sort
   *
   * @param[in] compare_op
   *   Comparison function object which returns `true` if the first argument is
   *   ordered before the second
   *
   * @param[in] env
   *   **[optional]** Execution environment. Default is `cuda::std::execution::env{}`.
   *
   * [Random Access Iterator]: https://en.cppreference.com/w/cpp/iterator/random_access_iterator
   * [Strict Weak Ordering]: https://en.cppreference.com/w/cpp/concepts/strict_weak_order
   * [LessThan Comparable]: https://en.cppreference.com/w/cpp/named_req/LessThanComparable
   *
   * @rst
   * .. versionadded:: 2.2.0
   *    First appears in CUDA Toolkit 12.3.
   * @endrst
   */
  template <typename KeyInputIteratorT,
            typename ValueInputIteratorT,
            typename KeyIteratorT,
            typename ValueIteratorT,
            typename NumItemsT,
            typename CompareOpT,
            typename EnvT = ::cuda::std::execution::env<>>
  CUB_RUNTIME_FUNCTION static cudaError_t SortPairsCopy(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyInputIteratorT d_input_keys,
    ValueInputIteratorT d_input_values,
    KeyIteratorT d_output_keys,
    ValueIteratorT d_output_values,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE_IF(d_temp_storage, GetName());

    using offset_t = detail::choose_offset_t<NumItemsT>;

    return _CUB::detail::dispatch_with_env(
      d_temp_storage, temp_storage_bytes, env, [&](auto tuning_env, void* storage, size_t& bytes, auto stream) {
        return select_tuning_and_dispatch(
          storage,
          bytes,
          d_input_keys,
          d_input_values,
          d_output_keys,
          d_output_values,
          static_cast<offset_t>(num_items),
          compare_op,
          stream,
          tuning_env,
          env);
      });
  }

  //! @rst
  //! Sorts items using a merge sorting method.
  //!
  //! .. versionadded:: 3.4.0
  //!    First appears in CUDA Toolkit 13.4.
  //!
  //! This is an environment-based API that allows customization of:
  //!
  //! - Stream: Query via ``cuda::get_stream``
  //! - Memory resource: Query via ``cuda::mr::get_memory_resource``
  //! - Shared memory carveout: Set via ``cuda::execution::shared_memory_carveout``.
  //!   Values from 0 to 100 specify the preferred percentage of the shared memory/L1 cache capacity
  //!   allocated to shared memory. This is a hint, not a guarantee.
  //!   A value of -1 preserves the default launch behavior.
  //!   Non-default preferences require CUDA Toolkit 12.5 or newer for kernel launches.
  //!
  //! - SortPairsCopy is not guaranteed to be stable.
  //! - Input arrays ``d_input_keys`` and ``d_input_values`` are not modified.
  //! - The behavior is undefined if the input and output ranges overlap in any way.
  //!
  //! Snippet
  //! +++++++++++++++++++++++++++++++++++++++++++++
  //!
  //! .. literalinclude:: ../../../cub/test/catch2_test_device_merge_sort_env_api.cu
  //!     :language: c++
  //!     :dedent:
  //!     :start-after: example-begin sort-pairs-copy-env
  //!     :end-before: example-end sort-pairs-copy-env
  //!
  //! @endrst
  //!
  //! @tparam KeyInputIteratorT
  //!   **[inferred]** Random-access iterator type for input keys @iterator
  //!
  //! @tparam ValueInputIteratorT
  //!   **[inferred]** Random-access iterator type for input values @iterator
  //!
  //! @tparam KeyIteratorT
  //!   **[inferred]** Random-access iterator type for output keys @iterator
  //!
  //! @tparam ValueIteratorT
  //!   **[inferred]** Random-access iterator type for output values @iterator
  //!
  //! @tparam NumItemsT
  //!   **[inferred]** Integer type for the number of items
  //!
  //! @tparam CompareOpT
  //!   **[inferred]** Comparison function object type
  //!
  //! @tparam EnvT
  //!   **[inferred]** Execution environment type
  //!
  //! @param[in] d_input_keys
  //!   Pointer to the input sequence of unsorted input keys
  //!
  //! @param[in] d_input_values
  //!   Pointer to the input sequence of unsorted input values
  //!
  //! @param[out] d_output_keys
  //!   Pointer to the output sequence of sorted input keys
  //!
  //! @param[out] d_output_values
  //!   Pointer to the output sequence of sorted input values
  //!
  //! @param[in] num_items
  //!   Number of items to sort
  //!
  //! @param[in] compare_op
  //!   Comparison function object
  //!
  //! @param[in] env
  //!   @rst
  //!   **[optional]** Execution environment. Default is ``cuda::std::execution::env{}``.
  //!   @endrst
  template <typename KeyInputIteratorT,
            typename ValueInputIteratorT,
            typename KeyIteratorT,
            typename ValueIteratorT,
            typename NumItemsT,
            typename CompareOpT,
            typename EnvT = ::cuda::std::execution::env<>>
  [[nodiscard]] CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE static cudaError_t SortPairsCopy(
    KeyInputIteratorT d_input_keys,
    ValueInputIteratorT d_input_values,
    KeyIteratorT d_output_keys,
    ValueIteratorT d_output_values,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE(GetName());

    using offset_t = detail::choose_offset_t<NumItemsT>;
    return _CUB::detail::dispatch_with_env(env, [&](auto tuning_env, void* storage, size_t& bytes, auto stream) {
      return select_tuning_and_dispatch(
        storage,
        bytes,
        d_input_keys,
        d_input_values,
        d_output_keys,
        d_output_values,
        static_cast<offset_t>(num_items),
        compare_op,
        stream,
        tuning_env,
        env);
    });
  }

private:
  // Internal version without NVTX range
  template <typename KeyIteratorT, typename NumItemsT, typename CompareOpT, typename EnvT>
  CUB_RUNTIME_FUNCTION static cudaError_t SortKeysNoNVTX(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyIteratorT d_keys,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env)
  {
    using offset_t = detail::choose_offset_t<NumItemsT>;

    return _CUB::detail::dispatch_with_env(
      d_temp_storage, temp_storage_bytes, env, [&](auto tuning_env, void* storage, size_t& bytes, auto stream) {
        return select_tuning_and_dispatch(
          storage,
          bytes,
          d_keys,
          static_cast<NullType*>(nullptr),
          d_keys,
          static_cast<NullType*>(nullptr),
          static_cast<offset_t>(num_items),
          compare_op,
          stream,
          tuning_env,
          env);
      });
  }

public:
  /**
   * @brief Sorts items using a merge sorting method.
   *
   * @par
   * SortKeys is not guaranteed to be stable. That is, suppose that `i` and `j`
   * are equivalent: neither one is less than the other. It is not guaranteed
   * that the relative order of these two elements will be preserved by sort.
   *
   * @par Snippet
   * The code snippet below illustrates the sorting of a device vector of `int`
   * keys.
   * @par
   * @code
   * #include <cub/cub.cuh>
   * // or equivalently <cub/device/device_merge_sort.cuh>
   *
   * // Declare, allocate, and initialize device-accessible pointers
   * // for sorting data
   * int  num_items;       // e.g., 7
   * int  *d_keys;         // e.g., [8, 6, 7, 5, 3, 0, 9]
   * ...
   *
   * // Initialize comparator
   * CustomOpT custom_op;
   *
   * // Determine temporary device storage requirements
   * void *d_temp_storage = nullptr;
   * size_t temp_storage_bytes = 0;
   * cub::DeviceMergeSort::SortKeys(
   *   d_temp_storage, temp_storage_bytes,
   *   d_keys, num_items, custom_op);
   *
   * // Allocate temporary storage
   * cudaMalloc(&d_temp_storage, temp_storage_bytes);
   *
   * // Run sorting operation
   * cub::DeviceMergeSort::SortKeys(
   *   d_temp_storage, temp_storage_bytes,
   *   d_keys, num_items, custom_op);
   *
   * // d_keys      <-- [0, 3, 5, 6, 7, 8, 9]
   * @endcode
   *
   * @tparam KeyIteratorT
   *   is a model of [Random Access Iterator]. `KeyIteratorT` is mutable, and
   *   its `value_type` is a model of [LessThan Comparable]. This `value_type`'s
   *   ordering relation is a *strict weak ordering* as defined in
   *   the [LessThan Comparable] requirements.
   *
   * @tparam NumItemsT
   *   is an integer type for the number of items.
   *
   * @tparam CompareOpT
   *   is a type of callable object with the signature
   *   `bool operator()(KeyT lhs, KeyT rhs)` that models
   *   the [Strict Weak Ordering] concept.
   *
   * @tparam EnvT
   *   **[inferred]** Execution environment type. Default is `cuda::std::execution::env<>`.
   *   Supports customization of the stream via `cuda::get_stream` and of the tuning via
   *   `cuda::execution::tune`.
   *
   * @param[in] d_temp_storage
   *   @devicestorage
   *
   * @param[in,out] temp_storage_bytes
   *   Reference to size in bytes of `d_temp_storage` allocation
   *
   * @param[in,out] d_keys
   *   Pointer to the input sequence of unsorted input keys
   *
   * @param[in] num_items
   *   Number of items to sort
   *
   * @param[in] compare_op
   *   Comparison function object which returns true if the first argument is
   *   ordered before the second
   *
   * @param[in] env
   *   **[optional]** Execution environment. Default is `cuda::std::execution::env{}`.
   *
   * [Random Access Iterator]: https://en.cppreference.com/w/cpp/iterator/random_access_iterator
   * [Strict Weak Ordering]: https://en.cppreference.com/w/cpp/concepts/strict_weak_order
   * [LessThan Comparable]: https://en.cppreference.com/w/cpp/named_req/LessThanComparable
   *
   * @rst
   * .. versionadded:: 2.2.0
   *    First appears in CUDA Toolkit 12.3.
   * @endrst
   */
  template <typename KeyIteratorT, typename NumItemsT, typename CompareOpT, typename EnvT = ::cuda::std::execution::env<>>
  CUB_RUNTIME_FUNCTION static cudaError_t SortKeys(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyIteratorT d_keys,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE_IF(d_temp_storage, GetName());
    return SortKeysNoNVTX(d_temp_storage, temp_storage_bytes, d_keys, num_items, compare_op, env);
  }

  //! @rst
  //! Sorts keys using a merge sorting method.
  //!
  //! .. versionadded:: 3.4.0
  //!    First appears in CUDA Toolkit 13.4.
  //!
  //! This is an environment-based API that allows customization of:
  //!
  //! - Stream: Query via ``cuda::get_stream``
  //! - Memory resource: Query via ``cuda::mr::get_memory_resource``
  //! - Shared memory carveout: Set via ``cuda::execution::shared_memory_carveout``.
  //!   Values from 0 to 100 specify the preferred percentage of the shared memory/L1 cache capacity
  //!   allocated to shared memory. This is a hint, not a guarantee.
  //!   A value of -1 preserves the default launch behavior.
  //!   Non-default preferences require CUDA Toolkit 12.5 or newer for kernel launches.
  //!
  //! - SortKeys is not guaranteed to be stable.
  //!
  //! Snippet
  //! +++++++++++++++++++++++++++++++++++++++++++++
  //!
  //! .. literalinclude:: ../../../cub/test/catch2_test_device_merge_sort_env_api.cu
  //!     :language: c++
  //!     :dedent:
  //!     :start-after: example-begin sort-keys-env
  //!     :end-before: example-end sort-keys-env
  //!
  //! @endrst
  //!
  //! @tparam KeyIteratorT
  //!   **[inferred]** Random-access iterator type for keys @iterator
  //!
  //! @tparam NumItemsT
  //!   **[inferred]** Integer type for the number of items
  //!
  //! @tparam CompareOpT
  //!   **[inferred]** Comparison function object type
  //!
  //! @tparam EnvT
  //!   **[inferred]** Execution environment type
  //!
  //! @param[in,out] d_keys
  //!   Keys to sort
  //!
  //! @param[in] num_items
  //!   Number of items to sort
  //!
  //! @param[in] compare_op
  //!   Comparison function object
  //!
  //! @param[in] env
  //!   @rst
  //!   **[optional]** Execution environment. Default is ``cuda::std::execution::env{}``.
  //!   @endrst
  template <typename KeyIteratorT, typename NumItemsT, typename CompareOpT, typename EnvT = ::cuda::std::execution::env<>>
  [[nodiscard]] CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE static cudaError_t
  SortKeys(KeyIteratorT d_keys, NumItemsT num_items, CompareOpT compare_op, const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE(GetName());

    using offset_t = detail::choose_offset_t<NumItemsT>;
    return _CUB::detail::dispatch_with_env(env, [&](auto tuning_env, void* storage, size_t& bytes, auto stream) {
      return select_tuning_and_dispatch(
        storage,
        bytes,
        d_keys,
        static_cast<NullType*>(nullptr),
        d_keys,
        static_cast<NullType*>(nullptr),
        static_cast<offset_t>(num_items),
        compare_op,
        stream,
        tuning_env,
        env);
    });
  }

private:
  // Internal version without NVTX range
  template <typename KeyInputIteratorT, typename KeyIteratorT, typename NumItemsT, typename CompareOpT, typename EnvT>
  CUB_RUNTIME_FUNCTION static cudaError_t SortKeysCopyNoNVTX(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyInputIteratorT d_input_keys,
    KeyIteratorT d_output_keys,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env)
  {
    using offset_t = detail::choose_offset_t<NumItemsT>;

    return _CUB::detail::dispatch_with_env(
      d_temp_storage, temp_storage_bytes, env, [&](auto tuning_env, void* storage, size_t& bytes, auto stream) {
        return select_tuning_and_dispatch(
          storage,
          bytes,
          d_input_keys,
          static_cast<NullType*>(nullptr),
          d_output_keys,
          static_cast<NullType*>(nullptr),
          static_cast<offset_t>(num_items),
          compare_op,
          stream,
          tuning_env,
          env);
      });
  }

public:
  /**
   * @brief Sorts items using a merge sorting method.
   *
   * @par
   * - SortKeysCopy is not guaranteed to be stable. That is, suppose that `i`
   *   and `j` are equivalent: neither one is less than the other. It is not
   *   guaranteed that the relative order of these two elements will be
   *   preserved by sort.
   * - Input array d_input_keys is not modified.
   * - Note that the behavior is undefined if the input and output ranges
   *   overlap in any way.
   *
   * @par Snippet
   * The code snippet below illustrates the sorting of a device vector of
   * `int` keys.
   * @par
   * @code
   * #include <cub/cub.cuh>
   * // or equivalently <cub/device/device_merge_sort.cuh>
   *
   * // Declare, allocate, and initialize device-accessible pointers for
   * // sorting data
   * int  num_items;       // e.g., 7
   * int  *d_input_keys;   // e.g., [8, 6, 7, 5, 3, 0, 9]
   * int  *d_output_keys;  // must hold at least num_items elements
   * ...
   *
   * // Initialize comparator
   * CustomOpT custom_op;
   *
   * // Determine temporary device storage requirements
   * void *d_temp_storage = nullptr;
   * size_t temp_storage_bytes = 0;
   * cub::DeviceMergeSort::SortKeysCopy(
   *   d_temp_storage, temp_storage_bytes,
   *   d_input_keys, d_output_keys, num_items, custom_op);
   *
   * // Allocate temporary storage
   * cudaMalloc(&d_temp_storage, temp_storage_bytes);
   *
   * // Run sorting operation
   * cub::DeviceMergeSort::SortKeysCopy(
   *   d_temp_storage, temp_storage_bytes,
   *   d_input_keys, d_output_keys, num_items, custom_op);
   *
   * // d_output_keys   <-- [0, 3, 5, 6, 7, 8, 9]
   * @endcode
   *
   * @tparam KeyInputIteratorT
   *   is a model of [Random Access Iterator]. Its `value_type` is a model of
   *   [LessThan Comparable]. This `value_type`'s ordering relation is a
   *   *strict weak ordering* as defined in the [LessThan Comparable]
   *   requirements.
   *
   * @tparam KeyIteratorT
   *   is a model of [Random Access Iterator]. `KeyIteratorT` is mutable, and
   *   its `value_type` is a model of [LessThan Comparable]. This `value_type`'s
   *   ordering relation is a *strict weak ordering* as defined in
   *   the [LessThan Comparable] requirements.
   *
   * @tparam NumItemsT
   *   is an integer type for the number of items.
   *
   * @tparam CompareOpT
   *   is a type of callable object with the signature
   *   `bool operator()(KeyT lhs, KeyT rhs)` that models
   *   the [Strict Weak Ordering] concept.
   *
   * @tparam EnvT
   *   **[inferred]** Execution environment type. Default is `cuda::std::execution::env<>`.
   *   Supports customization of the stream via `cuda::get_stream` and of the tuning via
   *   `cuda::execution::tune`.
   *
   * @param[in] d_temp_storage
   *   @devicestorage
   *
   * @param[in,out] temp_storage_bytes
   *   Reference to size in bytes of `d_temp_storage` allocation
   *
   * @param[in] d_input_keys
   *   Pointer to the input sequence of unsorted input keys
   *
   * @param[out] d_output_keys
   *   Pointer to the output sequence of sorted input keys
   *
   * @param[in] num_items
   *   Number of items to sort
   *
   * @param[in] compare_op
   *   Comparison function object which returns true if the first argument is
   *   ordered before the second
   *
   * @param[in] env
   *   **[optional]** Execution environment. Default is `cuda::std::execution::env{}`.
   *
   * [Random Access Iterator]: https://en.cppreference.com/w/cpp/iterator/random_access_iterator
   * [Strict Weak Ordering]: https://en.cppreference.com/w/cpp/concepts/strict_weak_order
   * [LessThan Comparable]: https://en.cppreference.com/w/cpp/named_req/LessThanComparable
   *
   * @rst
   * .. versionadded:: 2.2.0
   *    First appears in CUDA Toolkit 12.3.
   * @endrst
   */
  template <typename KeyInputIteratorT,
            typename KeyIteratorT,
            typename NumItemsT,
            typename CompareOpT,
            typename EnvT = ::cuda::std::execution::env<>>
  CUB_RUNTIME_FUNCTION static cudaError_t SortKeysCopy(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyInputIteratorT d_input_keys,
    KeyIteratorT d_output_keys,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE_IF(d_temp_storage, GetName());
    return SortKeysCopyNoNVTX(
      d_temp_storage, temp_storage_bytes, d_input_keys, d_output_keys, num_items, compare_op, env);
  }

  //! @rst
  //! Sorts keys using a merge sorting method.
  //!
  //! .. versionadded:: 3.4.0
  //!    First appears in CUDA Toolkit 13.4.
  //!
  //! This is an environment-based API that allows customization of:
  //!
  //! - Stream: Query via ``cuda::get_stream``
  //! - Memory resource: Query via ``cuda::mr::get_memory_resource``
  //! - Shared memory carveout: Set via ``cuda::execution::shared_memory_carveout``.
  //!   Values from 0 to 100 specify the preferred percentage of the shared memory/L1 cache capacity
  //!   allocated to shared memory. This is a hint, not a guarantee.
  //!   A value of -1 preserves the default launch behavior.
  //!   Non-default preferences require CUDA Toolkit 12.5 or newer for kernel launches.
  //!
  //! - SortKeysCopy is not guaranteed to be stable.
  //! - Input array ``d_input_keys`` is not modified.
  //! - The behavior is undefined if the input and output ranges overlap in any way.
  //!
  //! Snippet
  //! +++++++++++++++++++++++++++++++++++++++++++++
  //!
  //! .. literalinclude:: ../../../cub/test/catch2_test_device_merge_sort_env_api.cu
  //!     :language: c++
  //!     :dedent:
  //!     :start-after: example-begin sort-keys-copy-env
  //!     :end-before: example-end sort-keys-copy-env
  //!
  //! @endrst
  //!
  //! @tparam KeyInputIteratorT
  //!   **[inferred]** Random-access iterator type for input keys @iterator
  //!
  //! @tparam KeyIteratorT
  //!   **[inferred]** Random-access iterator type for output keys @iterator
  //!
  //! @tparam NumItemsT
  //!   **[inferred]** Integer type for the number of items
  //!
  //! @tparam CompareOpT
  //!   **[inferred]** Comparison function object type
  //!
  //! @tparam EnvT
  //!   **[inferred]** Execution environment type
  //!
  //! @param[in] d_input_keys
  //!   Pointer to the input sequence of unsorted input keys
  //!
  //! @param[out] d_output_keys
  //!   Pointer to the output sequence of sorted input keys
  //!
  //! @param[in] num_items
  //!   Number of items to sort
  //!
  //! @param[in] compare_op
  //!   Comparison function object
  //!
  //! @param[in] env
  //!   @rst
  //!   **[optional]** Execution environment. Default is ``cuda::std::execution::env{}``.
  //!   @endrst
  template <typename KeyInputIteratorT,
            typename KeyIteratorT,
            typename NumItemsT,
            typename CompareOpT,
            typename EnvT = ::cuda::std::execution::env<>>
  [[nodiscard]] CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE static cudaError_t SortKeysCopy(
    KeyInputIteratorT d_input_keys,
    KeyIteratorT d_output_keys,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE(GetName());

    using offset_t = detail::choose_offset_t<NumItemsT>;
    return _CUB::detail::dispatch_with_env(env, [&](auto tuning_env, void* storage, size_t& bytes, auto stream) {
      return select_tuning_and_dispatch(
        storage,
        bytes,
        d_input_keys,
        static_cast<NullType*>(nullptr),
        d_output_keys,
        static_cast<NullType*>(nullptr),
        static_cast<offset_t>(num_items),
        compare_op,
        stream,
        tuning_env,
        env);
    });
  }

  /**
   * @brief Sorts items using a merge sorting method.
   *
   * @par
   * StableSortPairs is stable: it preserves the relative ordering of equivalent
   * elements. That is, if x and y are elements such that x precedes y,
   * and if the two elements are equivalent (neither x < y nor y < x) then
   * a postcondition of stable_sort is that x still precedes y.
   *
   * @par Snippet
   * The code snippet below illustrates the sorting of a device vector of `int`
   * keys with associated vector of `int` values.
   * @par
   * @code
   * #include <cub/cub.cuh>
   * // or equivalently <cub/device/device_merge_sort.cuh>
   *
   * // Declare, allocate, and initialize device-accessible pointers for
   * // sorting data
   * int  num_items;       // e.g., 7
   * int  *d_keys;         // e.g., [8, 6, 6, 5, 3, 0, 9]
   * int  *d_values;       // e.g., [0, 1, 2, 3, 4, 5, 6]
   * ...
   *
   * // Initialize comparator
   * CustomOpT custom_op;
   *
   * // Determine temporary device storage requirements
   * void *d_temp_storage = nullptr;
   * size_t temp_storage_bytes = 0;
   * cub::DeviceMergeSort::StableSortPairs(
   *   d_temp_storage, temp_storage_bytes,
   *   d_keys, d_values, num_items, custom_op);
   *
   * // Allocate temporary storage
   * cudaMalloc(&d_temp_storage, temp_storage_bytes);
   *
   * // Run sorting operation
   * cub::DeviceMergeSort::StableSortPairs(
   *   d_temp_storage, temp_storage_bytes,
   *   d_keys, d_values, num_items, custom_op);
   *
   * // d_keys      <-- [0, 3, 5, 6, 6, 8, 9]
   * // d_values    <-- [5, 4, 3, 1, 2, 0, 6]
   * @endcode
   *
   * @tparam KeyIteratorT
   *   is a model of [Random Access Iterator]. `KeyIteratorT` is mutable, and
   *   its `value_type` is a model of [LessThan Comparable]. This `value_type`'s
   *   ordering relation is a *strict weak ordering* as defined in
   *   the [LessThan Comparable] requirements.
   *
   * @tparam ValueIteratorT
   *   is a model of [Random Access Iterator], and `ValueIteratorT` is mutable.
   *
   * @tparam NumItemsT
   *   is an integer type for the number of items.
   *
   * @tparam CompareOpT
   *   is a type of callable object with the signature
   *   `bool operator()(KeyT lhs, KeyT rhs)` that models
   *   the [Strict Weak Ordering] concept.
   *
   * @tparam EnvT
   *   **[inferred]** Execution environment type. Default is `cuda::std::execution::env<>`.
   *   Supports customization of the stream via `cuda::get_stream` and of the tuning via
   *   `cuda::execution::tune`.
   *
   * @param[in] d_temp_storage
   *   @devicestorage
   *
   * @param[in,out] temp_storage_bytes
   *   Reference to size in bytes of `d_temp_storage` allocation
   *
   * @param[in,out] d_keys
   *   Pointer to the input sequence of unsorted input keys
   *
   * @param[in,out] d_values
   *   Pointer to the input sequence of unsorted input values
   *
   * @param[in] num_items
   *   Number of items to sort
   *
   * @param[in] compare_op
   *   Comparison function object which returns true if the first argument is
   *   ordered before the second
   *
   * @param[in] env
   *   **[optional]** Execution environment. Default is `cuda::std::execution::env{}`.
   *
   * [Random Access Iterator]: https://en.cppreference.com/w/cpp/iterator/random_access_iterator
   * [Strict Weak Ordering]: https://en.cppreference.com/w/cpp/concepts/strict_weak_order
   * [LessThan Comparable]: https://en.cppreference.com/w/cpp/named_req/LessThanComparable
   *
   * @rst
   * .. versionadded:: 2.2.0
   *    First appears in CUDA Toolkit 12.3.
   * @endrst
   */
  template <typename KeyIteratorT,
            typename ValueIteratorT,
            typename NumItemsT,
            typename CompareOpT,
            typename EnvT = ::cuda::std::execution::env<>>
  CUB_RUNTIME_FUNCTION static cudaError_t StableSortPairs(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyIteratorT d_keys,
    ValueIteratorT d_values,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE_IF(d_temp_storage, GetName());

    return SortPairsNoNVTX<KeyIteratorT, ValueIteratorT, NumItemsT, CompareOpT>(
      d_temp_storage, temp_storage_bytes, d_keys, d_values, num_items, compare_op, env);
  }

  //! @rst
  //! Stably sorts items using a merge sorting method.
  //!
  //! .. versionadded:: 3.4.0
  //!    First appears in CUDA Toolkit 13.4.
  //!
  //! This is an environment-based API that allows customization of:
  //!
  //! - Stream: Query via ``cuda::get_stream``
  //! - Memory resource: Query via ``cuda::mr::get_memory_resource``
  //! - Shared memory carveout: Set via ``cuda::execution::shared_memory_carveout``.
  //!   Values from 0 to 100 specify the preferred percentage of the shared memory/L1 cache capacity
  //!   allocated to shared memory. This is a hint, not a guarantee.
  //!   A value of -1 preserves the default launch behavior.
  //!   Non-default preferences require CUDA Toolkit 12.5 or newer for kernel launches.
  //!
  //! - StableSortPairs preserves the relative ordering of equivalent elements.
  //!
  //! Snippet
  //! +++++++++++++++++++++++++++++++++++++++++++++
  //!
  //! .. literalinclude:: ../../../cub/test/catch2_test_device_merge_sort_env_api.cu
  //!     :language: c++
  //!     :dedent:
  //!     :start-after: example-begin stable-sort-pairs-env
  //!     :end-before: example-end stable-sort-pairs-env
  //!
  //! @endrst
  //!
  //! @tparam KeyIteratorT
  //!   **[inferred]** Random-access iterator type for keys @iterator
  //!
  //! @tparam ValueIteratorT
  //!   **[inferred]** Random-access iterator type for values @iterator
  //!
  //! @tparam NumItemsT
  //!   **[inferred]** Integer type for the number of items
  //!
  //! @tparam CompareOpT
  //!   **[inferred]** Comparison function object type
  //!
  //! @tparam EnvT
  //!   **[inferred]** Execution environment type
  //!
  //! @param[in,out] d_keys
  //!   Keys to sort
  //!
  //! @param[in,out] d_values
  //!   Values corresponding to keys
  //!
  //! @param[in] num_items
  //!   Number of items to sort
  //!
  //! @param[in] compare_op
  //!   Comparison function object
  //!
  //! @param[in] env
  //!   @rst
  //!   **[optional]** Execution environment. Default is ``cuda::std::execution::env{}``.
  //!   @endrst
  template <typename KeyIteratorT,
            typename ValueIteratorT,
            typename NumItemsT,
            typename CompareOpT,
            typename EnvT = ::cuda::std::execution::env<>>
  [[nodiscard]] CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE static cudaError_t StableSortPairs(
    KeyIteratorT d_keys, ValueIteratorT d_values, NumItemsT num_items, CompareOpT compare_op, const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE(GetName());

    using offset_t = detail::choose_offset_t<NumItemsT>;
    return _CUB::detail::dispatch_with_env(env, [&](auto tuning_env, void* storage, size_t& bytes, auto stream) {
      return select_tuning_and_dispatch(
        storage,
        bytes,
        d_keys,
        d_values,
        d_keys,
        d_values,
        static_cast<offset_t>(num_items),
        compare_op,
        stream,
        tuning_env,
        env);
    });
  }

  /**
   * @brief Sorts items using a merge sorting method.
   *
   * @par
   * StableSortKeys is stable: it preserves the relative ordering of equivalent
   * elements. That is, if `x` and `y` are elements such that `x` precedes `y`,
   * and if the two elements are equivalent (neither `x < y` nor `y < x`) then
   * a postcondition of stable_sort is that `x` still precedes `y`.
   *
   * @par Snippet
   * The code snippet below illustrates the sorting of a device vector of `int`
   * keys.
   * \par
   * \code
   * #include <cub/cub.cuh>
   * // or equivalently <cub/device/device_merge_sort.cuh>
   *
   * // Declare, allocate, and initialize device-accessible pointers for
   * // sorting data
   * int  num_items;       // e.g., 7
   * int  *d_keys;         // e.g., [8, 6, 7, 5, 3, 0, 9]
   * ...
   *
   * // Initialize comparator
   * CustomOpT custom_op;
   *
   * // Determine temporary device storage requirements
   * void *d_temp_storage = nullptr;
   * size_t temp_storage_bytes = 0;
   * cub::DeviceMergeSort::StableSortKeys(
   *   d_temp_storage, temp_storage_bytes,
   *   d_keys, num_items, custom_op);
   *
   * // Allocate temporary storage
   * cudaMalloc(&d_temp_storage, temp_storage_bytes);
   *
   * // Run sorting operation
   * cub::DeviceMergeSort::StableSortKeys(
   *   d_temp_storage, temp_storage_bytes,
   *   d_keys, num_items, custom_op);
   *
   * // d_keys      <-- [0, 3, 5, 6, 7, 8, 9]
   * @endcode
   *
   * @tparam KeyIteratorT
   *   is a model of [Random Access Iterator]. `KeyIteratorT` is mutable, and
   *   its `value_type` is a model of [LessThan Comparable]. This `value_type`'s
   *   ordering relation is a *strict weak ordering* as defined in
   *   the [LessThan Comparable] requirements.
   *
   * @tparam NumItemsT
   *   is an integer type for the number of items.
   *
   * @tparam CompareOpT
   *   is a type of callable object with the signature
   *   `bool operator()(KeyT lhs, KeyT rhs)` that models
   *   the [Strict Weak Ordering] concept.
   *
   * @tparam EnvT
   *   **[inferred]** Execution environment type. Default is `cuda::std::execution::env<>`.
   *   Supports customization of the stream via `cuda::get_stream` and of the tuning via
   *   `cuda::execution::tune`.
   *
   * @param[in] d_temp_storage
   *   @devicestorage
   *
   * @param[in,out] temp_storage_bytes
   *   Reference to size in bytes of `d_temp_storage` allocation
   *
   * @param[in,out] d_keys
   *   Pointer to the input sequence of unsorted input keys
   *
   * @param[in] num_items
   *   Number of items to sort
   *
   * @param[in] compare_op
   *   Comparison function object which returns true if the first argument is
   *   ordered before the second
   *
   * @param[in] env
   *   **[optional]** Execution environment. Default is `cuda::std::execution::env{}`.
   *
   * [Random Access Iterator]: https://en.cppreference.com/w/cpp/iterator/random_access_iterator
   * [Strict Weak Ordering]: https://en.cppreference.com/w/cpp/concepts/strict_weak_order
   * [LessThan Comparable]: https://en.cppreference.com/w/cpp/named_req/LessThanComparable
   *
   * @rst
   * .. versionadded:: 2.2.0
   *    First appears in CUDA Toolkit 12.3.
   * @endrst
   */
  template <typename KeyIteratorT, typename NumItemsT, typename CompareOpT, typename EnvT = ::cuda::std::execution::env<>>
  CUB_RUNTIME_FUNCTION static cudaError_t StableSortKeys(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyIteratorT d_keys,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE_IF(d_temp_storage, GetName());

    return SortKeysNoNVTX<KeyIteratorT, NumItemsT, CompareOpT>(
      d_temp_storage, temp_storage_bytes, d_keys, num_items, compare_op, env);
  }

  //! @rst
  //! Stably sorts keys using a merge sorting method.
  //!
  //! .. versionadded:: 3.4.0
  //!    First appears in CUDA Toolkit 13.4.
  //!
  //! This is an environment-based API that allows customization of:
  //!
  //! - Stream: Query via ``cuda::get_stream``
  //! - Memory resource: Query via ``cuda::mr::get_memory_resource``
  //! - Shared memory carveout: Set via ``cuda::execution::shared_memory_carveout``.
  //!   Values from 0 to 100 specify the preferred percentage of the shared memory/L1 cache capacity
  //!   allocated to shared memory. This is a hint, not a guarantee.
  //!   A value of -1 preserves the default launch behavior.
  //!   Non-default preferences require CUDA Toolkit 12.5 or newer for kernel launches.
  //!
  //! - StableSortKeys preserves the relative ordering of equivalent elements.
  //!
  //! Snippet
  //! +++++++++++++++++++++++++++++++++++++++++++++
  //!
  //! .. literalinclude:: ../../../cub/test/catch2_test_device_merge_sort_env_api.cu
  //!     :language: c++
  //!     :dedent:
  //!     :start-after: example-begin stable-sort-keys-env
  //!     :end-before: example-end stable-sort-keys-env
  //!
  //! @endrst
  //!
  //! @tparam KeyIteratorT
  //!   **[inferred]** Random-access iterator type for keys @iterator
  //!
  //! @tparam NumItemsT
  //!   **[inferred]** Integer type for the number of items
  //!
  //! @tparam CompareOpT
  //!   **[inferred]** Comparison function object type
  //!
  //! @tparam EnvT
  //!   **[inferred]** Execution environment type
  //!
  //! @param[in,out] d_keys
  //!   Keys to sort
  //!
  //! @param[in] num_items
  //!   Number of items to sort
  //!
  //! @param[in] compare_op
  //!   Comparison function object
  //!
  //! @param[in] env
  //!   @rst
  //!   **[optional]** Execution environment. Default is ``cuda::std::execution::env{}``.
  //!   @endrst
  template <typename KeyIteratorT, typename NumItemsT, typename CompareOpT, typename EnvT = ::cuda::std::execution::env<>>
  [[nodiscard]] CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE static cudaError_t
  StableSortKeys(KeyIteratorT d_keys, NumItemsT num_items, CompareOpT compare_op, const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE(GetName());

    using offset_t = detail::choose_offset_t<NumItemsT>;
    return _CUB::detail::dispatch_with_env(env, [&](auto tuning_env, void* storage, size_t& bytes, auto stream) {
      return select_tuning_and_dispatch(
        storage,
        bytes,
        d_keys,
        static_cast<NullType*>(nullptr),
        d_keys,
        static_cast<NullType*>(nullptr),
        static_cast<offset_t>(num_items),
        compare_op,
        stream,
        tuning_env,
        env);
    });
  }

  /**
   * @brief Sorts items using a merge sorting method.
   *
   * @par
   * - StableSortKeysCopy is stable: it preserves the relative ordering of equivalent
   *   elements. That is, if `x` and `y` are elements such that `x` precedes `y`,
   *   and if the two elements are equivalent (neither `x < y` nor `y < x`) then
   *   a postcondition of stable_sort is that `x` still precedes `y`.
   * - Input array d_input_keys is not modified
   * - Note that the behavior is undefined if the input and output ranges overlap
   *   in any way.
   *
   * @par Snippet
   * The code snippet below illustrates the sorting of a device vector of `int`
   * keys.
   * \par
   * \code
   * #include <cub/cub.cuh>
   * // or equivalently <cub/device/device_merge_sort.cuh>
   *
   * // Declare, allocate, and initialize device-accessible pointers for
   * // sorting data
   * int  num_items;       // e.g., 7
   * int  *d_input_keys;   // e.g., [8, 6, 7, 5, 3, 0, 9]
   * int  *d_output_keys;  // must hold at least num_items elements
   * ...
   *
   * // Initialize comparator
   * CustomOpT custom_op;
   *
   * // Determine temporary device storage requirements
   * void *d_temp_storage = nullptr;
   * size_t temp_storage_bytes = 0;
   * cub::DeviceMergeSort::StableSortKeysCopy(
   *   d_temp_storage, temp_storage_bytes,
   *   d_input_keys, d_output_keys, num_items, custom_op);
   *
   * // Allocate temporary storage
   * cudaMalloc(&d_temp_storage, temp_storage_bytes);
   *
   * // Run sorting operation
   * cub::DeviceMergeSort::StableSortKeysCopy(
   *   d_temp_storage, temp_storage_bytes,
   *   d_input_keys, d_output_keys, num_items, custom_op);
   *
   * // d_output_keys   <-- [0, 3, 5, 6, 7, 8, 9]
   * @endcode
   *
   * @tparam KeyInputIteratorT
   *   is a model of [Random Access Iterator]. Its `value_type` is a model of
   *   [LessThan Comparable]. This `value_type`'s ordering relation is a
   *   *strict weak ordering* as defined in the [LessThan Comparable]
   *   requirements.
   *
   * @tparam KeyIteratorT
   *   is a model of [Random Access Iterator]. `KeyIteratorT` is mutable, and
   *   its `value_type` is a model of [LessThan Comparable]. This `value_type`'s
   *   ordering relation is a *strict weak ordering* as defined in
   *   the [LessThan Comparable] requirements.
   *
   * @tparam NumItemsT
   *   is an integer type for the number of items.
   *
   * @tparam CompareOpT
   *   is a type of callable object with the signature
   *   `bool operator()(KeyT lhs, KeyT rhs)` that models
   *   the [Strict Weak Ordering] concept.
   *
   * @tparam EnvT
   *   **[inferred]** Execution environment type. Default is `cuda::std::execution::env<>`.
   *   Supports customization of the stream via `cuda::get_stream` and of the tuning via
   *   `cuda::execution::tune`.
   *
   * @param[in] d_temp_storage
   *   @devicestorage
   *
   * @param[in,out] temp_storage_bytes
   *   Reference to size in bytes of `d_temp_storage` allocation
   *
   * @param[in] d_input_keys
   *   Pointer to the input sequence of unsorted input keys
   *
   * @param[out] d_output_keys
   *   Pointer to the output sequence of sorted input keys
   *
   * @param[in] num_items
   *   Number of elements in d_input_keys to sort
   *
   * @param[in] compare_op
   *   Comparison function object which returns true if the first argument is
   *   ordered before the second
   *
   * @param[in] env
   *   **[optional]** Execution environment. Default is `cuda::std::execution::env{}`.
   *
   * [Random Access Iterator]: https://en.cppreference.com/w/cpp/iterator/random_access_iterator
   * [Strict Weak Ordering]: https://en.cppreference.com/w/cpp/concepts/strict_weak_order
   * [LessThan Comparable]: https://en.cppreference.com/w/cpp/named_req/LessThanComparable
   *
   * @rst
   * .. versionadded:: 2.2.0
   *    First appears in CUDA Toolkit 12.3.
   * @endrst
   */
  template <typename KeyInputIteratorT,
            typename KeyIteratorT,
            typename NumItemsT,
            typename CompareOpT,
            typename EnvT = ::cuda::std::execution::env<>>
  CUB_RUNTIME_FUNCTION static cudaError_t StableSortKeysCopy(
    void* d_temp_storage,
    size_t& temp_storage_bytes,
    KeyInputIteratorT d_input_keys,
    KeyIteratorT d_output_keys,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE_IF(d_temp_storage, GetName());
    return SortKeysCopyNoNVTX<KeyInputIteratorT, KeyIteratorT, NumItemsT, CompareOpT>(
      d_temp_storage, temp_storage_bytes, d_input_keys, d_output_keys, num_items, compare_op, env);
  }

  //! @rst
  //! Stably sorts keys using a merge sorting method.
  //!
  //! .. versionadded:: 3.4.0
  //!    First appears in CUDA Toolkit 13.4.
  //!
  //! This is an environment-based API that allows customization of:
  //!
  //! - Stream: Query via ``cuda::get_stream``
  //! - Memory resource: Query via ``cuda::mr::get_memory_resource``
  //! - Shared memory carveout: Set via ``cuda::execution::shared_memory_carveout``.
  //!   Values from 0 to 100 specify the preferred percentage of the shared memory/L1 cache capacity
  //!   allocated to shared memory. This is a hint, not a guarantee.
  //!   A value of -1 preserves the default launch behavior.
  //!   Non-default preferences require CUDA Toolkit 12.5 or newer for kernel launches.
  //!
  //! - StableSortKeysCopy preserves the relative ordering of equivalent elements.
  //! - Input array ``d_input_keys`` is not modified.
  //! - The behavior is undefined if the input and output ranges overlap in any way.
  //!
  //! Snippet
  //! +++++++++++++++++++++++++++++++++++++++++++++
  //!
  //! .. literalinclude:: ../../../cub/test/catch2_test_device_merge_sort_env_api.cu
  //!     :language: c++
  //!     :dedent:
  //!     :start-after: example-begin stable-sort-keys-copy-env
  //!     :end-before: example-end stable-sort-keys-copy-env
  //!
  //! @endrst
  //!
  //! @tparam KeyInputIteratorT
  //!   **[inferred]** Random-access iterator type for input keys @iterator
  //!
  //! @tparam KeyIteratorT
  //!   **[inferred]** Random-access iterator type for output keys @iterator
  //!
  //! @tparam NumItemsT
  //!   **[inferred]** Integer type for the number of items
  //!
  //! @tparam CompareOpT
  //!   **[inferred]** Comparison function object type
  //!
  //! @tparam EnvT
  //!   **[inferred]** Execution environment type
  //!
  //! @param[in] d_input_keys
  //!   Pointer to the input sequence of unsorted input keys
  //!
  //! @param[out] d_output_keys
  //!   Pointer to the output sequence of sorted input keys
  //!
  //! @param[in] num_items
  //!   Number of items to sort
  //!
  //! @param[in] compare_op
  //!   Comparison function object
  //!
  //! @param[in] env
  //!   @rst
  //!   **[optional]** Execution environment. Default is ``cuda::std::execution::env{}``.
  //!   @endrst
  template <typename KeyInputIteratorT,
            typename KeyIteratorT,
            typename NumItemsT,
            typename CompareOpT,
            typename EnvT = ::cuda::std::execution::env<>>
  [[nodiscard]] CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE static cudaError_t StableSortKeysCopy(
    KeyInputIteratorT d_input_keys,
    KeyIteratorT d_output_keys,
    NumItemsT num_items,
    CompareOpT compare_op,
    const EnvT& env = {})
  {
    _CCCL_NVTX_RANGE_SCOPE(GetName());

    using offset_t = detail::choose_offset_t<NumItemsT>;
    return _CUB::detail::dispatch_with_env(env, [&](auto tuning_env, void* storage, size_t& bytes, auto stream) {
      return select_tuning_and_dispatch(
        storage,
        bytes,
        d_input_keys,
        static_cast<NullType*>(nullptr),
        d_output_keys,
        static_cast<NullType*>(nullptr),
        static_cast<offset_t>(num_items),
        compare_op,
        stream,
        tuning_env,
        env);
    });
  }
};

CUB_NAMESPACE_END
