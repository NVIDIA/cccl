// SPDX-FileCopyrightText: Copyright (c) 2008-2013, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

// OMP parallel scan implementation
#include <thrust/detail/function.h>
#include <thrust/detail/temporary_array.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/system/omp/detail/execution_policy.h>
#include <thrust/system/omp/detail/pragma_omp.h>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__numeric/exclusive_scan.h>
#include <cuda/std/__numeric/inclusive_scan.h>
#include <cuda/std/__numeric/reduce.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_same.h>

#include <omp.h>

THRUST_NAMESPACE_BEGIN
namespace system::omp::detail
{
struct __no_init_tag
{};

// Threshold below which serial scan is faster than parallel
// Benchmarking shows parallel overhead dominates for small arrays
inline constexpr size_t parallel_scan_threshold = 1024;

template <bool IsInclusive,
          typename DerivedPolicy,
          typename InputIterator,
          typename OutputIterator,
          typename InitialValueType,
          typename BinaryFunction>
OutputIterator scan_impl(
  execution_policy<DerivedPolicy>& exec,
  InputIterator first,
  InputIterator last,
  OutputIterator result,
  [[maybe_unused]] InitialValueType init,
  BinaryFunction binary_op)
{
  using namespace thrust::detail;

  static constexpr bool has_init = !::cuda::std::is_same_v<InitialValueType, __no_init_tag>;
  // Use logic from https://wg21.link/P0571
  using accum_t = ::cuda::std::conditional_t<has_init, InitialValueType, it_value_t<InputIterator>>;
  using Size    = it_difference_t<InputIterator>;

  const Size n = ::cuda::std::distance(first, last);

  if (n == 0)
  {
    return result;
  }

  auto wrapped_binary_op = wrapped_function<BinaryFunction, accum_t>{binary_op};

  const int num_threads = omp_get_max_threads();

  // Use serial scan for small arrays where parallel overhead dominates
  if (static_cast<size_t>(n) < (::cuda::std::max) (parallel_scan_threshold, static_cast<size_t>(num_threads))
      || num_threads <= 1)
  {
    if constexpr (IsInclusive)
    {
      if constexpr (has_init)
      {
        return ::cuda::std::inclusive_scan(first, last, result, wrapped_binary_op, init);
      }
      else
      {
        return ::cuda::std::inclusive_scan(first, last, result, wrapped_binary_op);
      }
    }
    else
    {
      return ::cuda::std::exclusive_scan(first, last, result, init, wrapped_binary_op);
    }
  }

  _CCCL_ASSERT(num_threads > 1, "Parallel scan requires multiple threads");

  // The chosen block size may leave some threads without work
  const Size block_size    = ::cuda::ceil_div(n, static_cast<Size>(num_threads));
  const int active_threads = static_cast<int>(::cuda::ceil_div(n, block_size));

  temporary_array<accum_t, DerivedPolicy> block_sums(exec, active_threads);

  // Step 1: Reduce each block (N reads)
  THRUST_PRAGMA_OMP(parallel for num_threads(active_threads))
  for (int block = 0; block < active_threads; ++block)
  {
    const Size start = block * block_size;
    const Size end   = (::cuda::std::min) (start + block_size, n);

    // Combine the first two inputs of the block before switching to the accumulator type, so an input is not
    // converted to accum_t on its own, which can lose information (e.g. an int input with a bool accumulator)
    if (end - start == 1)
    {
      block_sums[block] = accum_t(*(first + start));
    }
    else
    {
      const accum_t first_two = wrapped_binary_op(*(first + start), *(first + start + 1));
      block_sums[block]       = ::cuda::std::reduce(first + start + 2, first + end, first_two, wrapped_binary_op);
    }
  }

  // Step 2: Scan block sums
  if constexpr (has_init)
  {
    ::cuda::std::exclusive_scan(block_sums.begin(), block_sums.end(), block_sums.begin(), init, wrapped_binary_op);
  }
  else
  {
    // For no init inclusive scan: exclusive_scan starting at second element with first element as init
    accum_t first_block_sum = block_sums[0];
    ::cuda::std::exclusive_scan(
      block_sums.begin() + 1, block_sums.end(), block_sums.begin() + 1, first_block_sum, wrapped_binary_op);
  }

  // Step 3: Scan each block with offset (N reads/writes)
  THRUST_PRAGMA_OMP(parallel for num_threads(active_threads))
  for (int block = 0; block < active_threads; ++block)
  {
    const Size start = block * block_size;
    const Size end   = (::cuda::std::min) (start + block_size, n);

    if constexpr (IsInclusive)
    {
      if constexpr (has_init)
      {
        const accum_t prefix = block_sums[block];
        ::cuda::std::inclusive_scan(first + start, first + end, result + start, wrapped_binary_op, prefix);
      }
      else
      {
        // For no init: block 0 has no prefix, others use block_sums
        if (block == 0)
        {
          ::cuda::std::inclusive_scan(first + start, first + end, result + start, wrapped_binary_op);
        }
        else
        {
          const accum_t prefix = block_sums[block];
          ::cuda::std::inclusive_scan(first + start, first + end, result + start, wrapped_binary_op, prefix);
        }
      }
    }
    else
    {
      const accum_t prefix = block_sums[block];
      ::cuda::std::exclusive_scan(first + start, first + end, result + start, prefix, wrapped_binary_op);
    }
  }

  return result + n;
}

template <typename DerivedPolicy, typename InputIterator, typename OutputIterator, typename BinaryFunction>
OutputIterator inclusive_scan(
  execution_policy<DerivedPolicy>& exec,
  InputIterator first,
  InputIterator last,
  OutputIterator result,
  BinaryFunction binary_op)
{
  return scan_impl<true>(exec, first, last, result, __no_init_tag{}, binary_op);
}

template <typename DerivedPolicy,
          typename InputIterator,
          typename OutputIterator,
          typename InitialValueType,
          typename BinaryFunction>
OutputIterator inclusive_scan(
  execution_policy<DerivedPolicy>& exec,
  InputIterator first,
  InputIterator last,
  OutputIterator result,
  InitialValueType init,
  BinaryFunction binary_op)
{
  // accumulate in the type from https://wg21.link/P2322, like the sequential, TBB and CUDA backends
  using ValueType =
    ::cuda::std::__accumulator_t<BinaryFunction, thrust::detail::it_value_t<InputIterator>, InitialValueType>;
  return scan_impl<true>(exec, first, last, result, ValueType(init), binary_op);
}

template <typename DerivedPolicy,
          typename InputIterator,
          typename OutputIterator,
          typename InitialValueType,
          typename BinaryFunction>
OutputIterator exclusive_scan(
  execution_policy<DerivedPolicy>& exec,
  InputIterator first,
  InputIterator last,
  OutputIterator result,
  InitialValueType init,
  BinaryFunction binary_op)
{
  return scan_impl<false>(exec, first, last, result, init, binary_op);
}
} // namespace system::omp::detail
THRUST_NAMESPACE_END
