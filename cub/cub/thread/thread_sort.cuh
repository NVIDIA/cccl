// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/null_type.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__cmath/ilog.h>
#include <cuda/__cmath/pow2.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__utility/swap.h>

CUB_NAMESPACE_BEGIN

namespace detail
{
// RAPIDS cuDF needs to avoid unrolling some loops in sort to prevent compile time issues
#ifdef CCCL_AVOID_SORT_UNROLL
inline constexpr bool sort_unroll_default = false;
#else // ^^^ CCCL_AVOID_SORT_UNROLL ^^^ / vvv !CCCL_AVOID_SORT_UNROLL vvv
inline constexpr bool sort_unroll_default = true;
#endif // !CCCL_AVOID_SORT_UNROLL

// Unroll count for the sorting loops. nvcc does not always fully unroll a loop with `#pragma unroll N`, even if N
// covers the trip count (e.g. N == ItemsPerThread), which leads to local memory spills for larger ItemsPerThread. An
// unroll count the loop cannot reach behaves like a full unroll.
// See: https://github.com/NVIDIA-dev/cccl_qa_agent_findings/issues/491
// Clang, on the other hand, honors the explicit count, but an unreachable count makes it consume excessive memory and
// time (>100 GB for the sort tests), so we use the trip count there.
#if _CCCL_COMPILER(CLANG)
template <bool Unroll, int ItemsPerThread>
inline constexpr int sort_unroll_count = Unroll ? ItemsPerThread : 1;
#elif !_CCCL_DEVICE_COMPILATION() && _CCCL_COMPILER(GCC, >=, 8)
// #pragma GCC unroll supports values up to 65534
template <bool Unroll, int ItemsPerThread>
inline constexpr int sort_unroll_count = Unroll ? 65534 : 1;
#else // ^^^ host GCC ^^^ / vvv other compilers vvv
template <bool Unroll, int ItemsPerThread>
inline constexpr int sort_unroll_count = Unroll ? (::cuda::std::numeric_limits<int>::max)() : 1;
#endif // ^^^ other compilers ^^^

template <typename KeyT, typename ValueT, typename CompareOp>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
compare_swap(KeyT& key_lhs, KeyT& key_rhs, ValueT& item_lhs, ValueT& item_rhs, CompareOp compare_op)
{
  if (compare_op(key_rhs, key_lhs))
  {
    using ::cuda::std::swap;
    swap(key_lhs, key_rhs); // NOLINT(cccl-avoid-adl)
    if constexpr (!::cuda::std::is_same_v<ValueT, NullType>)
    {
      swap(item_lhs, item_rhs); // NOLINT(cccl-avoid-adl)
    }
  }
}

template <bool Unroll = sort_unroll_default, typename KeyT, typename ValueT, typename CompareOp, int ItemsPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
stable_odd_even_sort(KeyT (&keys)[ItemsPerThread], ValueT (&items)[ItemsPerThread], CompareOp compare_op)
{
  constexpr int unroll = sort_unroll_count<Unroll, ItemsPerThread>;
  _CCCL_PRAGMA_UNROLL(unroll)
  for (int i = 0; i < ItemsPerThread; ++i)
  {
    _CCCL_PRAGMA_UNROLL(unroll)
    for (int j = i % 2; j < ItemsPerThread - 1; j += 2)
    {
      _CUB::detail::compare_swap(keys[j], keys[j + 1], items[j], items[j + 1], compare_op);
    } // inner loop
  } // outer loop
}

template <typename KeyT, typename ValueT, typename CompareOp, int ItemsPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
unstable_pairwise_sort(KeyT (&keys)[ItemsPerThread], ValueT (&items)[ItemsPerThread], CompareOp compare_op)
{
  constexpr int network_degree = ::cuda::ceil_ilog2(ItemsPerThread);
  constexpr int network_size   = ::cuda::next_power_of_two(ItemsPerThread);

  _CCCL_PRAGMA_UNROLL_FULL()
  for (int group_size = 1; group_size < network_size; group_size *= 2)
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int group_offset = 0; group_offset < group_size; ++group_offset)
    {
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int lhs = group_offset; lhs < ItemsPerThread - group_size; lhs += 2 * group_size)
      {
        const int rhs = lhs + group_size;
        _CUB::detail::compare_swap(keys[lhs], keys[rhs], items[lhs], items[rhs], compare_op);
      }
    }
  }

  _CCCL_PRAGMA_UNROLL_FULL()
  for (int stage = 0; stage < network_degree - 1; ++stage)
  {
    const int group_size = network_size >> (stage + 2); // network_size / 2^(stage + 2)
    const int first_step = (1 << (stage + 1)) - 1; // 2^(stage + 1) - 1

    _CCCL_PRAGMA_UNROLL_FULL()
    for (int step = first_step; step > 0; step /= 2)
    {
      const int stride = group_size * step;

      _CCCL_PRAGMA_UNROLL_FULL()
      for (int lhs = 0; lhs < ItemsPerThread; ++lhs)
      {
        if ((lhs / group_size) % 2 == 1)
        {
          const int rhs = lhs + stride;
          if (rhs < ItemsPerThread)
          {
            _CUB::detail::compare_swap(keys[lhs], keys[rhs], items[lhs], items[rhs], compare_op);
          }
        }
      }
    }
  }
}
} // namespace detail

/**
 * @brief Sorts data using odd-even sort method
 *
 * The sorting method is stable. Further details can be found in:
 * A. Nico Habermann. Parallel neighbor sort (or the glory of the induction principle). Technical Report AD-759 248,
 * Carnegie Mellon University, 1972.
 *
 * @tparam KeyT
 *   Key type
 *
 * @tparam ValueT
 *   Value type. If `cub::NullType` is used as `ValueT`, only keys are sorted.
 *
 * @tparam CompareOp
 *   functor type having member `bool operator()(KeyT lhs, KeyT rhs)`
 *
 * @tparam ItemsPerThread
 *   The number of items per thread
 *
 * @param[in,out] keys
 *   Keys to sort
 *
 * @param[in,out] items
 *   Values to sort
 *
 * @param[in] compare_op
 *   Comparison function object which returns true if the first argument is
 *   ordered before the second
 */
template <typename KeyT, typename ValueT, typename CompareOp, int ItemsPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
StableOddEvenSort(KeyT (&keys)[ItemsPerThread], ValueT (&items)[ItemsPerThread], CompareOp compare_op)
{
  return _CUB::detail::stable_odd_even_sort(keys, items, compare_op);
}

//! @brief Sorts data using Ian Parberry's unstable pairwise sorting network.
//!
//! The algorithm has \f$O(N \log^2 N)\f$ complexity and supports any positive number of items, including non-powers of
//! two.
//!
//! @note The algorithm is particularly useful for order-statistic selection, such as median and top-k.
//! The compiler can eliminate unnecessary operations when only a subset of the output is consumed.
//!
//! @tparam KeyT Key type.
//! @tparam ValueT Value type. If @c cub::NullType is used, only keys are sorted.
//! @tparam CompareOp Comparison function object that provides a strict weak ordering.
//! @tparam ItemsPerThread Number of items per thread.
//!
//! @param[in,out] keys Keys to sort.
//! @param[in,out] items Values to reorder with their corresponding keys.
//! @param[in] compare_op Comparison function object.
//!
//! @see Ian Parberry, "The Pairwise Sorting Network", Parallel Processing Letters,
//! Vol. 2, No. 2-3, pp. 205-211, 1992. https://ianparberry.com/pubs/pairwise.pdf
template <typename KeyT, typename ValueT, typename CompareOp, int ItemsPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
UnstablePairwiseSort(KeyT (&keys)[ItemsPerThread], ValueT (&items)[ItemsPerThread], CompareOp compare_op)
{
  return _CUB::detail::unstable_pairwise_sort(keys, items, compare_op);
}

CUB_NAMESPACE_END
