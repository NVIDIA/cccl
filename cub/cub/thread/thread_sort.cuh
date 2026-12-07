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
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__utility/swap.h>
#include <cuda/std/cstdint>

#include <nv/target>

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
    swap(key_lhs, key_rhs);
    if constexpr (!::cuda::std::is_same_v<ValueT, NullType>)
    {
      swap(item_lhs, item_rhs);
    }
  }
}

//----------------------------------------------------------------------------------------------------------------------
// SM90+ (Hopper / Blackwell) DPX 3-input sorting networks for 32-bit integer keys
//
// Each 3-input sorting primitive executes in 4 SASS instructions on SM90+ (vs. 6 instructions and 3 serial stages for
// three 2-input compare-exchanges): ptxas fuses the chained min/max into native DPX VIMNMX3 and each 3-way XOR into
// a single LOP3.LUT(..., 0x96):
//   t0  = (a ^ b) ^ c        // LOP3.LUT 0x96
//   lo  = min(min(a, b), c)  // DPX VIMNMX3
//   hi  = max(max(a, b), c)  // DPX VIMNMX3
//   mid = (t0 ^ lo) ^ hi     // LOP3.LUT 0x96 (exact for all inputs including duplicates, zero overflow)
//
// Pure C++ (zero inline PTX) preserves NVRTC/clang-cuda/nvc++ portability and allows ptxas dead-code elimination when
// callers consume only a subset of outputs (e.g. median or top-k).

template <typename CompareOp, typename KeyT>
inline constexpr bool is_standard_less_v =
  ::cuda::std::is_same_v<CompareOp, ::cuda::std::less<>> || ::cuda::std::is_same_v<CompareOp, ::cuda::std::less<KeyT>>;

template <typename CompareOp, typename KeyT>
inline constexpr bool is_standard_greater_v =
  ::cuda::std::is_same_v<CompareOp, ::cuda::std::greater<>>
  || ::cuda::std::is_same_v<CompareOp, ::cuda::std::greater<KeyT>>;

template <int ItemsPerThread>
inline constexpr bool has_dpx_sort_network_v =
  ItemsPerThread == 3 || ItemsPerThread == 5 || ItemsPerThread == 6 || ItemsPerThread == 7 || ItemsPerThread == 8
  || ItemsPerThread == 9;

template <typename KeyT, typename ValueT, typename CompareOp, int ItemsPerThread>
inline constexpr bool enable_dpx_sort_network_v =
  ::cuda::std::is_same_v<ValueT, NullType>
  && (::cuda::std::is_same_v<KeyT, ::cuda::std::int32_t> || ::cuda::std::is_same_v<KeyT, ::cuda::std::uint32_t>)
  && (is_standard_less_v<CompareOp, KeyT> || is_standard_greater_v<CompareOp, KeyT>)
  && has_dpx_sort_network_v<ItemsPerThread>;

template <typename KeyT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE KeyT dpx_min3(KeyT a, KeyT b, KeyT c) noexcept
{
  const KeyT ab = (a < b) ? a : b;
  return (ab < c) ? ab : c;
}

template <typename KeyT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE KeyT dpx_max3(KeyT a, KeyT b, KeyT c) noexcept
{
  const KeyT ab = (a > b) ? a : b;
  return (ab > c) ? ab : c;
}

template <typename KeyT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE KeyT dpx_xor3(KeyT a, KeyT b, KeyT c) noexcept
{
  return static_cast<KeyT>((a ^ b) ^ c);
}

template <bool Descending, typename KeyT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void dpx_sort2(KeyT& a, KeyT& b) noexcept
{
  const KeyT lo = (a < b) ? a : b;
  const KeyT hi = (a < b) ? b : a;
  if constexpr (Descending)
  {
    a = hi;
    b = lo;
  }
  else
  {
    a = lo;
    b = hi;
  }
}

template <bool Descending, typename KeyT>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void dpx_sort3(KeyT& a, KeyT& b, KeyT& c) noexcept
{
  const KeyT t0  = _CUB::detail::dpx_xor3(a, b, c);
  const KeyT lo  = _CUB::detail::dpx_min3(a, b, c);
  const KeyT hi  = _CUB::detail::dpx_max3(a, b, c);
  const KeyT mid = _CUB::detail::dpx_xor3(t0, lo, hi);
  if constexpr (Descending)
  {
    a = hi;
    b = mid;
    c = lo;
  }
  else
  {
    a = lo;
    b = mid;
    c = hi;
  }
}

template <bool Descending, typename KeyT, int ItemsPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void dpx_sort_network(KeyT (&keys)[ItemsPerThread]) noexcept
{
  if constexpr (ItemsPerThread == 3)
  {
    // Depth 1, 1x Sort3 + 0x Sort2 = 4 insns (2^3-verified)
    _CUB::detail::dpx_sort3<Descending>(keys[0], keys[1], keys[2]);
  }
  else if constexpr (ItemsPerThread == 5)
  {
    // Depth 3, 2x Sort3 + 3x Sort2 = 14 insns (2^5-verified)
    _CUB::detail::dpx_sort2<Descending>(keys[0], keys[1]);
    _CUB::detail::dpx_sort3<Descending>(keys[2], keys[3], keys[4]);
    _CUB::detail::dpx_sort2<Descending>(keys[0], keys[2]);
    _CUB::detail::dpx_sort2<Descending>(keys[1], keys[4]);
    _CUB::detail::dpx_sort3<Descending>(keys[1], keys[2], keys[3]);
  }
  else if constexpr (ItemsPerThread == 6)
  {
    // Depth 3, 3x Sort3 + 4x Sort2 = 20 insns (2^6-verified)
    _CUB::detail::dpx_sort3<Descending>(keys[0], keys[1], keys[2]);
    _CUB::detail::dpx_sort3<Descending>(keys[3], keys[4], keys[5]);
    _CUB::detail::dpx_sort2<Descending>(keys[0], keys[4]);
    _CUB::detail::dpx_sort2<Descending>(keys[1], keys[3]);
    _CUB::detail::dpx_sort2<Descending>(keys[2], keys[5]);
    _CUB::detail::dpx_sort2<Descending>(keys[0], keys[1]);
    _CUB::detail::dpx_sort3<Descending>(keys[2], keys[3], keys[4]);
  }
  else if constexpr (ItemsPerThread == 7)
  {
    // Depth 4, 5x Sort3 + 3x Sort2 = 26 insns (2^7-verified)
    _CUB::detail::dpx_sort2<Descending>(keys[0], keys[1]);
    _CUB::detail::dpx_sort3<Descending>(keys[2], keys[3], keys[4]);
    _CUB::detail::dpx_sort2<Descending>(keys[5], keys[6]);
    _CUB::detail::dpx_sort3<Descending>(keys[0], keys[3], keys[5]);
    _CUB::detail::dpx_sort3<Descending>(keys[1], keys[4], keys[6]);
    _CUB::detail::dpx_sort3<Descending>(keys[1], keys[2], keys[3]);
    _CUB::detail::dpx_sort2<Descending>(keys[0], keys[1]);
    _CUB::detail::dpx_sort3<Descending>(keys[3], keys[4], keys[5]);
  }
  else if constexpr (ItemsPerThread == 8)
  {
    // Depth 4, 7x Sort3 + 2x Sort2 = 32 insns (2^8-verified)
    _CUB::detail::dpx_sort3<Descending>(keys[0], keys[1], keys[2]);
    _CUB::detail::dpx_sort3<Descending>(keys[3], keys[4], keys[5]);
    _CUB::detail::dpx_sort2<Descending>(keys[6], keys[7]);
    _CUB::detail::dpx_sort2<Descending>(keys[0], keys[3]);
    _CUB::detail::dpx_sort3<Descending>(keys[1], keys[4], keys[6]);
    _CUB::detail::dpx_sort3<Descending>(keys[2], keys[5], keys[7]);
    _CUB::detail::dpx_sort3<Descending>(keys[2], keys[3], keys[4]);
    _CUB::detail::dpx_sort3<Descending>(keys[0], keys[1], keys[2]);
    _CUB::detail::dpx_sort3<Descending>(keys[4], keys[5], keys[6]);
  }
  else if constexpr (ItemsPerThread == 9)
  {
    // Depth 4, 8x Sort3 + 2x Sort2 = 36 insns (2^9-verified)
    _CUB::detail::dpx_sort3<Descending>(keys[0], keys[1], keys[2]);
    _CUB::detail::dpx_sort3<Descending>(keys[3], keys[4], keys[5]);
    _CUB::detail::dpx_sort3<Descending>(keys[6], keys[7], keys[8]);
    _CUB::detail::dpx_sort3<Descending>(keys[0], keys[3], keys[6]);
    _CUB::detail::dpx_sort3<Descending>(keys[1], keys[4], keys[7]);
    _CUB::detail::dpx_sort3<Descending>(keys[2], keys[5], keys[8]);
    _CUB::detail::dpx_sort3<Descending>(keys[2], keys[4], keys[6]);
    _CUB::detail::dpx_sort2<Descending>(keys[5], keys[7]);
    _CUB::detail::dpx_sort3<Descending>(keys[1], keys[2], keys[3]);
    _CUB::detail::dpx_sort2<Descending>(keys[5], keys[6]);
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
unstable_pairwise_sort_impl(KeyT (&keys)[ItemsPerThread], ValueT (&items)[ItemsPerThread], CompareOp compare_op)
{
  constexpr int network_degree = cuda::ceil_ilog2(ItemsPerThread);
  constexpr int network_size   = cuda::next_power_of_two(ItemsPerThread);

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

template <typename KeyT, typename ValueT, typename CompareOp, int ItemsPerThread>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
unstable_pairwise_sort(KeyT (&keys)[ItemsPerThread], ValueT (&items)[ItemsPerThread], CompareOp compare_op)
{
  if constexpr (enable_dpx_sort_network_v<KeyT, ValueT, CompareOp, ItemsPerThread>)
  {
    constexpr bool is_descending = is_standard_greater_v<CompareOp, KeyT>;
    NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90,
                      (_CUB::detail::dpx_sort_network<is_descending>(keys);),
                      (_CUB::detail::unstable_pairwise_sort_impl(keys, items, compare_op);))
  }
  else
  {
    _CUB::detail::unstable_pairwise_sort_impl(keys, items, compare_op);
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
