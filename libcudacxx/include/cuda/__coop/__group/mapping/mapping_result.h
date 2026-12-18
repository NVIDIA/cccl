//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_MAPPING_MAPPING_RESULT_H
#define _CUDA___COOP___GROUP_MAPPING_MAPPING_RESULT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/__group/fwd.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__ptx/instructions/bmsk.h>
#  include <cuda/__ptx/instructions/get_sreg.h>
#  include <cuda/__warp/lane_mask.h>
#  include <cuda/std/__bit/popcount.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

// todo(dabayer): do we want to always use uint32_t for all counts/ranks?

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <::cuda::std::size_t _Count>
[[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::uint32_t __bounded_rank(::cuda::std::uint32_t __rank)
{
  // Assuming the bound would let the compiler remove the rank checks in __check_group_mapping_result.
#  ifndef CCCL_ENABLE_DEVICE_ASSERTIONS
  if constexpr (_Count != ::cuda::std::dynamic_extent && _Count > 0)
  {
    _CCCL_ASSUME(__rank < _Count);
  }
#  endif // !CCCL_ENABLE_DEVICE_ASSERTIONS
  return __rank;
}

template <::cuda::std::size_t _StaticGroupCount, ::cuda::std::size_t _StaticUnitCount>
struct __uniform_static_unit_count;

template <::cuda::std::size_t... _StaticUnitCounts>
struct __static_unit_counts;

template <class _CountsTag,
          bool _IsAlwaysExhaustive,
          bool _IsAlwaysContiguous,
          ::cuda::std::size_t _StaticGroupRank = ::cuda::std::dynamic_extent>
struct __mapping_result;

template <::cuda::std::size_t _StaticGroupCount,
          ::cuda::std::size_t _StaticUnitCount,
          bool _IsAlwaysExhaustive,
          bool _IsAlwaysContiguous,
          ::cuda::std::size_t _StaticGroupRank>
struct __mapping_result<__uniform_static_unit_count<_StaticGroupCount, _StaticUnitCount>,
                        _IsAlwaysExhaustive,
                        _IsAlwaysContiguous,
                        _StaticGroupRank>
{
  static_assert(_StaticGroupRank == ::cuda::std::dynamic_extent || _StaticGroupRank < _StaticGroupCount,
                "group rank out of range");

  ::cuda::std::uint32_t __group_count_{};
  ::cuda::std::uint32_t __group_rank_{};
  ::cuda::std::uint32_t __unit_count_{};
  ::cuda::std::uint32_t __unit_rank_{};
  ::cuda::device::lane_mask __lane_mask_;

  [[nodiscard]] _CCCL_DEVICE_API static constexpr __mapping_result __invalid()
  {
    return {0, 0, 0, __invalid_count_or_rank, ::cuda::device::lane_mask::none()};
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_group_count()
  {
    return _StaticGroupCount;
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::uint32_t group_count() const
  {
    if constexpr (!_IsAlwaysExhaustive)
    {
      _CCCL_ASSERT(is_valid(), "getting group count of thread that is not part of the group is UB");
    }

    if constexpr (_StaticGroupCount != ::cuda::std::dynamic_extent)
    {
      return static_cast<::cuda::std::uint32_t>(_StaticGroupCount);
    }
    else
    {
      return __group_count_;
    }
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_group_rank()
  {
    return _StaticGroupCount == 1 ? 0 : _StaticGroupRank;
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::uint32_t group_rank() const
  {
    if constexpr (!_IsAlwaysExhaustive)
    {
      _CCCL_ASSERT(is_valid(), "getting group rank of thread that is not part of the group is UB");
    }

    if constexpr (static_group_rank() != ::cuda::std::dynamic_extent)
    {
      return static_cast<::cuda::std::uint32_t>(static_group_rank());
    }
    else
    {
      return ::cuda::__coop::__bounded_rank<_StaticGroupCount>(__group_rank_);
    }
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool has_uniform_static_unit_count()
  {
    return true;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_unit_count()
  {
    return _StaticUnitCount;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t
  static_unit_count([[maybe_unused]] ::cuda::std::size_t __i)
  {
    if constexpr (_StaticGroupCount == 0)
    {
      _CCCL_ASSERT(false, "an empty mapping has no valid group index");
    }
    else if constexpr (_StaticGroupCount != ::cuda::std::dynamic_extent)
    {
      _CCCL_ASSERT(__i < _StaticGroupCount, "__i out of range");
    }
    return _StaticUnitCount;
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::uint32_t unit_count() const
  {
    if constexpr (!_IsAlwaysExhaustive)
    {
      _CCCL_ASSERT(is_valid(), "getting unit count of thread that is not part of the group is UB");
    }

    if constexpr (_StaticUnitCount != ::cuda::std::dynamic_extent)
    {
      return static_cast<::cuda::std::uint32_t>(_StaticUnitCount);
    }
    else
    {
      return __unit_count_;
    }
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::uint32_t unit_rank() const
  {
    if constexpr (!_IsAlwaysExhaustive)
    {
      _CCCL_ASSERT(is_valid(), "getting unit rank of thread that is not part of the group is UB");
    }

    if constexpr (_StaticUnitCount == 1)
    {
      return 0;
    }
    else
    {
      return ::cuda::__coop::__bounded_rank<_StaticUnitCount>(__unit_rank_);
    }
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::device::lane_mask lane_mask() const
  {
    if constexpr (!_IsAlwaysExhaustive)
    {
      _CCCL_ASSERT(is_valid(), "getting lane mask of thread that is not part of the group is UB");
    }
    return __lane_mask_;
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr bool is_valid() const
  {
    if constexpr (_IsAlwaysExhaustive)
    {
      return true;
    }
    else
    {
      return __unit_rank_ != __invalid_count_or_rank;
    }
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_exhaustive()
  {
    return _IsAlwaysExhaustive;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return _IsAlwaysContiguous;
  }
};

template <::cuda::std::size_t... _StaticUnitCounts,
          bool _IsAlwaysExhaustive,
          bool _IsAlwaysContiguous,
          ::cuda::std::size_t _StaticGroupRank>
struct __mapping_result<__static_unit_counts<_StaticUnitCounts...>,
                        _IsAlwaysExhaustive,
                        _IsAlwaysContiguous,
                        _StaticGroupRank>
{
  static constexpr ::cuda::std::size_t _StaticGroupCount = sizeof...(_StaticUnitCounts);

  static_assert(_StaticGroupCount > 0, "per-group unit counts require at least one group");
  static_assert(((_StaticUnitCounts != ::cuda::std::dynamic_extent) && ...),
                "per-group unit counts must be statically known");

  ::cuda::std::uint32_t __group_rank_{};
  ::cuda::std::uint32_t __unit_rank_{};
  ::cuda::device::lane_mask __lane_mask_;

  [[nodiscard]] _CCCL_DEVICE_API static constexpr __mapping_result __invalid()
  {
    return {__invalid_count_or_rank, __invalid_count_or_rank, ::cuda::device::lane_mask::none()};
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_group_count()
  {
    return _StaticGroupCount;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t group_count() const
  {
    if constexpr (!_IsAlwaysExhaustive)
    {
      _CCCL_ASSERT(is_valid(), "getting group count of thread that is not part of the group is UB");
    }
    return static_cast<::cuda::std::uint32_t>(_StaticGroupCount);
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_group_rank()
  {
    return _StaticGroupCount == 1 ? 0 : _StaticGroupRank;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t group_rank() const
  {
    if constexpr (!_IsAlwaysExhaustive)
    {
      _CCCL_ASSERT(is_valid(), "getting group rank of thread that is not part of the group is UB");
    }
    if constexpr (static_group_rank() != ::cuda::std::dynamic_extent)
    {
      return static_cast<::cuda::std::uint32_t>(static_group_rank());
    }
    else
    {
      return ::cuda::__coop::__bounded_rank<_StaticGroupCount>(__group_rank_);
    }
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool has_uniform_static_unit_count()
  {
    constexpr auto __first = static_unit_count(0);
    return ((__first == _StaticUnitCounts) && ...);
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_unit_count()
  {
    if constexpr (has_uniform_static_unit_count())
    {
      return static_unit_count(0);
    }
    else
    {
      return ::cuda::std::dynamic_extent;
    }
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_unit_count(::cuda::std::size_t __i)
  {
    _CCCL_ASSERT(__i < _StaticGroupCount, "__i out of range");

    // During constant evaluation, indexing into the array is faster to evaluate, however at runtime, the fold keeps
    // runtime-indexed counts in registers.
    _CCCL_IF_CONSTEVAL
    {
      constexpr ::cuda::std::size_t __counts[]{_StaticUnitCounts...};
      return __counts[__i];
    }
    ::cuda::std::size_t __index  = 0;
    ::cuda::std::size_t __result = 0;
    ((__result = (__i == __index++) ? _StaticUnitCounts : __result), ...);
    return __result;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t unit_count() const
  {
    if constexpr (!_IsAlwaysExhaustive)
    {
      _CCCL_ASSERT(is_valid(), "getting unit count of thread that is not part of the group is UB");
    }
    return static_cast<::cuda::std::uint32_t>(static_unit_count(__group_rank_));
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t unit_rank() const
  {
    if constexpr (!_IsAlwaysExhaustive)
    {
      _CCCL_ASSERT(is_valid(), "getting unit rank of thread that is not part of the group is UB");
    }

    constexpr auto __static_unit_count = static_unit_count();
    return ::cuda::__coop::__bounded_rank<__static_unit_count>(__unit_rank_);
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::device::lane_mask lane_mask() const
  {
    if constexpr (!_IsAlwaysExhaustive)
    {
      _CCCL_ASSERT(is_valid(), "getting lane mask of thread that is not part of the group is UB");
    }
    return __lane_mask_;
  }

  [[nodiscard]] _CCCL_DEVICE_API bool is_valid() const
  {
    if constexpr (_IsAlwaysExhaustive)
    {
      return true;
    }
    else
    {
      return __unit_rank_ != __invalid_count_or_rank;
    }
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_exhaustive()
  {
    return _IsAlwaysExhaustive;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return _IsAlwaysContiguous;
  }
};

// Return the low-bit prefix ending at the set bit with the given rank.
[[nodiscard]] _CCCL_DEVICE_API inline ::cuda::std::uint32_t
__lane_mask_prefix(::cuda::std::uint32_t __mask, ::cuda::std::uint32_t __rank)
{
  auto __prefix = ~::cuda::std::uint32_t{0};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __shift = 16; __shift != 0; __shift /= 2)
  {
    const auto __candidate = __prefix >> __shift;
    const auto __count     = static_cast<::cuda::std::uint32_t>(::cuda::std::popcount(__mask & __candidate));
    __prefix               = (__count > __rank) ? __candidate : __prefix;
  }
  return __prefix;
}

template <class _Unit, class _Bound, bool _IsAlwaysContiguous>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::device::lane_mask __make_lane_mask_for_n(
  ::cuda::device::lane_mask __prev_lane_mask, ::cuda::std::uint32_t __n, ::cuda::std::uint32_t __rank)
{
  using ::cuda::device::lane_mask;

  if constexpr (::cuda::std::is_same_v<_Unit, thread_level>)
  {
    if (_CCCL_IS_CONSTANT_P(__n) && __n == 1)
    {
      return lane_mask::this_lane(); // NOLINT(cccl-avoid-adl)
    }

    if constexpr (::cuda::std::is_same_v<_Bound, warp_level>)
    {
      if constexpr (_IsAlwaysContiguous)
      {
        return lane_mask{::cuda::ptx::bmsk_clamp(::cuda::ptx::get_sreg_laneid() - __rank, __n)};
      }
      else
      {
        if (__n == static_cast<::cuda::std::uint32_t>(::cuda::std::popcount(__prev_lane_mask.value())))
        {
          return __prev_lane_mask;
        }

        const auto __less =
          // NOLINTNEXTLINE(cccl-avoid-adl)
          static_cast<::cuda::std::uint32_t>(::cuda::std::popcount((__prev_lane_mask & lane_mask::all_less()).value()));
        const auto __first_rank   = __less - __rank;
        const auto __last_rank    = __first_rank + __n - 1;
        const auto __first_prefix = ::cuda::__coop::__lane_mask_prefix(__prev_lane_mask.value(), __first_rank);
        const auto __last_prefix  = ::cuda::__coop::__lane_mask_prefix(__prev_lane_mask.value(), __last_rank);
        return lane_mask{__prev_lane_mask.value() & ~(__first_prefix >> 1) & __last_prefix};
      }
    }
    else
    {
      if constexpr (_IsAlwaysContiguous)
      {
        const auto __lane   = ::cuda::ptx::get_sreg_laneid();
        const auto __before = (__rank < __lane) ? __rank : __lane;
        const auto __start  = __lane - __before;
        const auto __count  = __n - (__rank - __before);
        return lane_mask{__prev_lane_mask.value() & ::cuda::ptx::bmsk_clamp(__start, __count)};
      }
      else
      {
        const auto __previous = __prev_lane_mask.value();
        const auto __less =
          // NOLINTNEXTLINE(cccl-avoid-adl)
          static_cast<::cuda::std::uint32_t>(::cuda::std::popcount((__prev_lane_mask & lane_mask::all_less()).value()));
        const auto __greater = static_cast<::cuda::std::uint32_t>(
          ::cuda::std::popcount((__prev_lane_mask & lane_mask::all_greater()).value())); // NOLINT(cccl-avoid-adl)

        if (__less <= __rank && __greater < __n - __rank)
        {
          return __prev_lane_mask;
        }

        const auto __first_rank   = (__less > __rank) ? __less - __rank : 0;
        const auto __after        = __n - __rank - 1;
        const auto __last_rank    = __less + ((__greater < __after) ? __greater : __after);
        const auto __first_prefix = ::cuda::__coop::__lane_mask_prefix(__previous, __first_rank);
        const auto __last_prefix  = ::cuda::__coop::__lane_mask_prefix(__previous, __last_rank);
        return lane_mask{__previous & ~(__first_prefix >> 1) & __last_prefix};
      }
    }
  }
  else
  {
    return lane_mask::all(); // NOLINT(cccl-avoid-adl)
  }
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_MAPPING_MAPPING_RESULT_H
