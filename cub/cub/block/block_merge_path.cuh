// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cub/config.cuh>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/block/block_merge_sort.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__cmath/clamp.h>
#include <cuda/__cmath/min_max.h>
#include <cuda/std/__cmath/isfinite.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/is_integer.h>

CUB_NAMESPACE_BEGIN
namespace detail
{
// Materialize iterator values before comparison. Deducing the return type preserves
// predicates whose results require explicit boolean conversion.
template <typename KeyIt1, typename KeyIt2, typename OffsetT, typename CompareOp>
[[nodiscard]] _CCCL_DEVICE_API auto
block_merge_path_compare(KeyIt1 keys1, KeyIt2 keys2, OffsetT diagonal, OffsetT index, CompareOp compare_op)
{
  const _CUB::detail::it_value_t<KeyIt1> key1 = keys1[index];
  const _CUB::detail::it_value_t<KeyIt2> key2 = keys2[diagonal - 1 - index];

  return compare_op(key2, key1);
}

// Restrict binary search to a bracket around the estimated crossing.
template <typename KeyIt1, typename KeyIt2, typename OffsetT, typename CompareOp>
_CCCL_DEVICE_API void block_merge_path_bracket(
  KeyIt1 keys1, KeyIt2 keys2, OffsetT diagonal, OffsetT pivot, OffsetT& first, OffsetT& last, CompareOp compare_op)
{
  const bool left =
    static_cast<bool>(_CUB::detail::block_merge_path_compare(keys1, keys2, diagonal, pivot, compare_op));

  last  = left ? pivot : last;
  first = left ? first : pivot + 1;

  // Direction is fixed by the initial comparison. Unsigned offsets use modular
  // subtraction; signed offsets produce -1 for left and 0 for right.
  const auto direction_mask = OffsetT{0} - static_cast<OffsetT>(left);
  const auto available      = left ? pivot - first : last - 1 - pivot;

  constexpr int num_probes = 3;
  for (int probe = 0; probe < num_probes; ++probe)
  {
    const auto distance = static_cast<OffsetT>(16 * (1 << (2 * probe)));
    if (distance > available)
    {
      break;
    }

    const auto index = pivot + ((distance ^ direction_mask) - direction_mask);
    const bool probe_left =
      static_cast<bool>(_CUB::detail::block_merge_path_compare(keys1, keys2, diagonal, index, compare_op));
    last  = probe_left ? index : last;
    first = probe_left ? first : index + 1;
    if (probe_left != left)
    {
      break;
    }
  }
}

//! @brief Finds a stable two-way merge-path intersection near a proportional prediction.
//! @param keys1 Beginning of the first sorted sequence.
//! @param keys2 Beginning of the second sorted sequence.
//! @param count1 Length of the first sequence.
//! @param count2 Length of the second sequence.
//! @param diagonal Number of output keys preceding the intersection.
//! @param compare_op Strict weak ordering shared by both input sequences.
//! @pre Counts and diagonal are nonnegative. The combined count fits in the promoted offset type.
//! @pre The diagonal does not exceed the combined count.
//! @return Number of keys consumed from the first sequence. Equivalent keys from the first sequence precede
//! those from the second.
//!
//! The proportional prediction is useful for short runs drawn from similar distributions. Up to three
//! exponentially spaced probes narrow the interval before CUB's binary search finishes it. For dissimilar
//! distributions, binary search remains correct and the number of additional probes is bounded.
template <typename KeyIt1, typename KeyIt2, typename OffsetT, typename CompareOp>
[[nodiscard]] _CCCL_DEVICE_API OffsetT
block_merge_path(KeyIt1 keys1, KeyIt2 keys2, OffsetT count1, OffsetT count2, OffsetT diagonal, CompareOp compare_op)
{
  static_assert(::cuda::std::__cccl_is_integer_v<OffsetT>);

  const auto a_count            = +count1;
  const auto b_count            = +count2;
  const auto target             = +diagonal;
  using counter_t _CCCL_NODEBUG = decltype(+count1);

  _CCCL_ASSERT(a_count >= 0 && b_count >= 0 && target >= 0, "Merge counts and diagonal must be nonnegative");
  _CCCL_ASSUME(a_count >= 0 && b_count >= 0 && target >= 0);
  _CCCL_ASSERT(a_count <= (::cuda::std::numeric_limits<counter_t>::max)() - b_count, "Combined count must fit");
  _CCCL_ASSUME(a_count <= (::cuda::std::numeric_limits<counter_t>::max)() - b_count);
  _CCCL_ASSERT(target <= a_count + b_count, "Merge diagonal exceeds the combined count");
  _CCCL_ASSUME(target <= a_count + b_count);

  auto first = target < b_count ? counter_t{0} : target - b_count;
  auto last  = ::cuda::min(target, a_count);
  if (first == last)
  {
    return static_cast<OffsetT>(first);
  }

  // Divide before multiplying to keep the prediction finite for wide offsets.
  const float total = static_cast<float>(a_count + b_count);
  _CCCL_ASSERT(::cuda::std::isfinite(total), "Combined count must have a finite float representation");
  const float prediction = ::__fdividef(static_cast<float>(target), total) * static_cast<float>(a_count);
  _CCCL_ASSERT(::cuda::std::isfinite(prediction) && prediction >= 0, "Prediction must be finite and nonnegative");

  // Clamp before converting. Floating-point rounding can exceed the integral range.
  const auto estimate = prediction >= static_cast<float>(last) ? last - 1 : static_cast<counter_t>(prediction);
  const auto pivot    = ::cuda::clamp(estimate, first, last - 1);

  _CUB::detail::block_merge_path_bracket(keys1, keys2, target, pivot, first, last, compare_op);

  const auto span = last - first;
  return static_cast<OffsetT>(
    first + _CUB::MergePath(keys1 + first, keys2 + (target - last), span, span, span, compare_op));
}
} // namespace detail
CUB_NAMESPACE_END
