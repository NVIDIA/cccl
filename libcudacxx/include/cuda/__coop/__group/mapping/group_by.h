//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_MAPPING_GROUP_BY_H
#define _CUDA___COOP___GROUP_MAPPING_GROUP_BY_H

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
#  include <cuda/__coop/__group/mapping/mapping_result.h>
#  include <cuda/__coop/__group/tags.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/std/__bit/popcount.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/__type_traits/integral_constant_like.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/type_identity.h>
#  include <cuda/std/__utility/cmp.h>
#  include <cuda/std/__utility/integer_sequence.h>
#  include <cuda/std/array>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <::cuda::std::size_t _StaticUnitCount, class _PrevMappingResult>
[[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::size_t __group_by_static_group_count()
{
  using ::cuda::std::dynamic_extent;
  if constexpr (_StaticUnitCount == dynamic_extent || _PrevMappingResult::static_group_count() == dynamic_extent)
  {
    return dynamic_extent;
  }
  else if constexpr (!_PrevMappingResult::has_uniform_static_unit_count())
  {
    ::cuda::std::size_t __count = 0;
    for (::cuda::std::size_t __i = 0; __i < _PrevMappingResult::static_group_count(); ++__i)
    {
      __count += _PrevMappingResult::static_unit_count(__i) / _StaticUnitCount;
    }
    return __count;
  }
  else
  {
    constexpr auto __count = _PrevMappingResult::static_unit_count();
    return __count == dynamic_extent
           ? dynamic_extent
           : _PrevMappingResult::static_group_count() * (__count / _StaticUnitCount);
  }
}

template <::cuda::std::size_t _StaticUnitCount, class _PrevMappingResult>
[[nodiscard]] _CCCL_DEVICE_API constexpr bool __group_by_is_always_divisible()
{
  using ::cuda::std::dynamic_extent;
  if constexpr (_StaticUnitCount == dynamic_extent)
  {
    return false;
  }
  else if constexpr (_PrevMappingResult::has_uniform_static_unit_count())
  {
    constexpr auto __count = _PrevMappingResult::static_unit_count();
    return __count != dynamic_extent && __count % _StaticUnitCount == 0;
  }
  else
  {
    for (::cuda::std::size_t __i = 0; __i < _PrevMappingResult::static_group_count(); ++__i)
    {
      if (_PrevMappingResult::static_unit_count(__i) % _StaticUnitCount != 0)
      {
        return false;
      }
    }
    return true;
  }
}

template <::cuda::std::size_t _StaticUnitCount, bool _Exhaustive, class _Unit, class _Bound, class _PrevMappingResult>
_CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto
__group_by_partition(::cuda::std::uint32_t __unit_count, const _PrevMappingResult& __prev)
{
  using ::cuda::std::dynamic_extent;
  using ::cuda::std::uint32_t;

  // NOLINTNEXTLINE(cccl-avoid-adl)
  constexpr bool __divisible = __group_by_is_always_divisible<_StaticUnitCount, _PrevMappingResult>();
  using _MappingResult       = __mapping_result<
    // NOLINTNEXTLINE(cccl-avoid-adl)
    __uniform_static_unit_count<__group_by_static_group_count<_StaticUnitCount, _PrevMappingResult>(), _StaticUnitCount>,
    _Exhaustive || (_PrevMappingResult::is_always_exhaustive() && __divisible),
    _PrevMappingResult::is_always_contiguous()>;

  if constexpr (!_PrevMappingResult::is_always_exhaustive())
  {
    if (!__prev.is_valid())
    {
      return _MappingResult::__invalid();
    }
  }

  const auto __prev_unit_count                    = __prev.unit_count();
  const auto __prev_unit_rank                     = __prev.unit_rank();
  [[maybe_unused]] const auto __groups_per_parent = __prev_unit_count / __unit_count;
  const auto __local_group_rank                   = __prev_unit_rank / __unit_count;

  const auto __prev_group_rank = __prev.group_rank();
  uint32_t __group_count       = 0;
  uint32_t __group_offset      = 0;
  if constexpr (_PrevMappingResult::has_uniform_static_unit_count())
  {
    __group_count  = __prev.group_count() * __groups_per_parent;
    __group_offset = __prev_group_rank * __groups_per_parent;
  }
  else if constexpr (_StaticUnitCount != dynamic_extent)
  {
    // NVCC can fold each prefix into an immediate. Indexing a local offset table would require a stack frame.
    _CCCL_PRAGMA_UNROLL_FULL()
    for (::cuda::std::size_t __i = 0; __i < _PrevMappingResult::static_group_count(); ++__i)
    {
      if (__i == __prev_group_rank)
      {
        __group_offset = __group_count;
      }
      __group_count += static_cast<uint32_t>(_PrevMappingResult::static_unit_count(__i) / _StaticUnitCount);
    }
  }
  else
  {
    for (::cuda::std::size_t __i = 0; __i < _PrevMappingResult::static_group_count(); ++__i)
    {
      const auto __count = static_cast<uint32_t>(_PrevMappingResult::static_unit_count(__i)) / __unit_count;
      __group_count += __count;
      if (__i < __prev_group_rank)
      {
        __group_offset += __count;
      }
    }
  }

  if constexpr (_Exhaustive)
  {
    if constexpr (_StaticUnitCount != dynamic_extent
                  && (!_PrevMappingResult::has_uniform_static_unit_count()
                      || _PrevMappingResult::static_unit_count() != dynamic_extent))
    {
      static_assert(__divisible, "group_by mapping would produce units without a group during exhaustive mapping");
    }
    else
    {
      _CCCL_ASSERT(__prev_unit_count % __unit_count == 0,
                   "group_by mapping would produce units without a group during exhaustive mapping");
    }
  }
  else if constexpr (!__divisible)
  {
    // Divisible parents have no tail. Checking divisibility first keeps register usage down for runtime widths.
    if (__prev_unit_count % __unit_count != 0 && __local_group_rank >= __groups_per_parent)
    {
      return _MappingResult::__invalid();
    }
  }

  const auto __unit_rank = __prev_unit_rank % __unit_count;
  const auto __lane_mask =
    ::cuda::__coop::__make_lane_mask_for_n<_Unit, _Bound, _PrevMappingResult::is_always_contiguous()>(
      __prev.lane_mask(), __unit_count, __unit_rank);
  return _MappingResult{__group_count, __group_offset + __local_group_rank, __unit_count, __unit_rank, __lane_mask};
}

template <class _Int>
[[nodiscard]] _CCCL_DEVICE_API constexpr _Int __group_by_partial_count(_Int __count, _Int __width)
{
  return (__count / __width) + (__count % __width != 0);
}

template <::cuda::std::size_t _Width, class _Prev>
[[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::size_t __group_by_partial_static_group_count()
{
  using ::cuda::std::dynamic_extent;
  if constexpr (_Width == dynamic_extent || _Prev::static_group_count() == dynamic_extent)
  {
    return dynamic_extent;
  }
  else if constexpr (_Prev::has_uniform_static_unit_count())
  {
    constexpr auto __count = _Prev::static_unit_count();
    return __count == dynamic_extent
           ? dynamic_extent
           : _Prev::static_group_count() * ::cuda::__coop::__group_by_partial_count(__count, _Width);
  }
  else
  {
    ::cuda::std::size_t __count = 0;
    for (::cuda::std::size_t __i = 0; __i < _Prev::static_group_count(); ++__i)
    {
      __count += ::cuda::__coop::__group_by_partial_count(_Prev::static_unit_count(__i), _Width);
    }
    return __count;
  }
}

template <::cuda::std::size_t _Width, class _Prev, ::cuda::std::size_t... _Is>
[[nodiscard]] _CCCL_DEVICE_API constexpr auto __group_by_partial_static_result(::cuda::std::index_sequence<_Is...>)
{
  // Compute the output sizes once, rather than rescanning the parent for each tile.
  constexpr auto __counts = [] {
    ::cuda::std::array<::cuda::std::size_t, sizeof...(_Is)> __ret{};
    ::cuda::std::size_t __output_index = 0;
    for (::cuda::std::size_t __i = 0; __i < _Prev::static_group_count(); ++__i)
    {
      auto __remaining = _Prev::static_unit_count(__i);
      while (__remaining != 0)
      {
        const auto __count      = __remaining < _Width ? __remaining : _Width;
        __ret[__output_index++] = __count;
        __remaining -= __count;
      }
    }
    return __ret;
  }();
  using _Result =
    __mapping_result<__static_unit_counts<__counts[_Is]...>, _Prev::is_always_exhaustive(), _Prev::is_always_contiguous()>;
  return ::cuda::std::type_identity<_Result>{};
}

template <::cuda::std::size_t _Width, class _Prev, ::cuda::std::size_t _Groups, ::cuda::std::size_t _Count, bool _Pack>
[[nodiscard]] _CCCL_DEVICE_API constexpr auto __group_by_partial_result_type()
{
  if constexpr (_Pack)
  {
    return ::cuda::__coop::__group_by_partial_static_result<_Width, _Prev>(::cuda::std::make_index_sequence<_Groups>{});
  }
  else
  {
    using _Result = __mapping_result<__uniform_static_unit_count<_Groups, _Count>,
                                     _Prev::is_always_exhaustive(),
                                     _Prev::is_always_contiguous()>;
    return ::cuda::std::type_identity<_Result>{};
  }
}

template <::cuda::std::size_t _StaticUnitCount, class _Unit, class _Bound, class _PrevMappingResult>
[[nodiscard]] _CCCL_DEVICE_API auto
__group_by_partial_partition(::cuda::std::uint32_t __unit_count, const _PrevMappingResult& __prev)
{
  using ::cuda::std::dynamic_extent;
  using ::cuda::std::uint32_t;

  constexpr auto __static_groups =
    ::cuda::__coop::__group_by_partial_static_group_count<_StaticUnitCount, _PrevMappingResult>();
  constexpr bool __divisible = ::cuda::__coop::__group_by_is_always_divisible<_StaticUnitCount, _PrevMappingResult>();
  constexpr auto __static_prev_count = _PrevMappingResult::static_unit_count();
  constexpr auto __static_count =
    __divisible || _StaticUnitCount == 1
      ? _StaticUnitCount
      : (__static_prev_count != dynamic_extent && _StaticUnitCount != dynamic_extent
             && __static_prev_count <= _StaticUnitCount
           ? __static_prev_count
           : dynamic_extent);
  constexpr bool __static_pack =
    __static_groups != dynamic_extent && __static_groups != 0 && __static_count == dynamic_extent;

  // Keep uniform extents where possible. Otherwise preserve the known per-group sizes.
  using _Result =
    typename decltype(::cuda::__coop::__group_by_partial_result_type<_StaticUnitCount,
                                                                     _PrevMappingResult,
                                                                     __static_groups,
                                                                     __static_count,
                                                                     __static_pack>())::type;

  if constexpr (!_PrevMappingResult::is_always_exhaustive())
  {
    if (!__prev.is_valid())
    {
      return _Result::__invalid();
    }
  }

  const auto __prev_unit_count  = __prev.unit_count();
  const auto __prev_unit_rank   = __prev.unit_rank();
  const auto __local_group_rank = __prev_unit_rank / __unit_count;
  const auto __prev_group_rank  = __prev.group_rank();
  uint32_t __group_count        = 0;
  uint32_t __group_offset       = 0;
  if constexpr (_PrevMappingResult::has_uniform_static_unit_count())
  {
    const auto __groups_per_parent = ::cuda::__coop::__group_by_partial_count(__prev_unit_count, __unit_count);
    __group_count                  = __prev.group_count() * __groups_per_parent;
    __group_offset                 = __prev_group_rank * __groups_per_parent;
  }
  else if constexpr (_StaticUnitCount != dynamic_extent)
  {
    // As in the complete-tile mapping, constant prefixes can be folded into immediates.
    _CCCL_PRAGMA_UNROLL_FULL()
    for (::cuda::std::size_t __i = 0; __i < _PrevMappingResult::static_group_count(); ++__i)
    {
      if (__i == __prev_group_rank)
      {
        __group_offset = __group_count;
      }
      __group_count += static_cast<uint32_t>(
        ::cuda::__coop::__group_by_partial_count(_PrevMappingResult::static_unit_count(__i), _StaticUnitCount));
    }
  }
  else
  {
    for (::cuda::std::size_t __i = 0; __i < _PrevMappingResult::static_group_count(); ++__i)
    {
      const auto __count = ::cuda::__coop::__group_by_partial_count(
        static_cast<uint32_t>(_PrevMappingResult::static_unit_count(__i)), __unit_count);
      if (__i < __prev_group_rank)
      {
        __group_offset += __count;
      }
      __group_count += __count;
    }
  }

  const auto __unit_rank    = __prev_unit_rank % __unit_count;
  const auto __remaining    = __prev_unit_count - (__local_group_rank * __unit_count);
  const auto __actual_count = __remaining < __unit_count ? __remaining : __unit_count;
  const auto __lane_mask =
    ::cuda::__coop::__make_lane_mask_for_n<_Unit, _Bound, _PrevMappingResult::is_always_contiguous()>(
      __prev.lane_mask(), __actual_count, __unit_rank);
  if constexpr (__static_pack)
  {
    (void) __group_count;
    return _Result{__group_offset + __local_group_rank, __unit_rank, __lane_mask};
  }
  else
  {
    return _Result{__group_count, __group_offset + __local_group_rank, __actual_count, __unit_rank, __lane_mask};
  }
}

template <::cuda::std::size_t _StaticUnitCount,
          bool _Exhaustive,
          bool _KeepPartial,
          class _Unit,
          class _ParentGroup,
          class _PrevMappingResult>
_CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto __group_by_map(
  ::cuda::std::uint32_t __unit_count, const _Unit&, const _ParentGroup& __parent, const _PrevMappingResult& __prev)
{
  using _Bound = typename _ParentGroup::boundary_level;
  using ::cuda::std::uint32_t;

  auto __result = [&] {
    if constexpr (_KeepPartial)
    {
      if constexpr (::cuda::__coop::__group_by_is_always_divisible<_StaticUnitCount, _PrevMappingResult>())
      {
        // No tail is possible. Preserve any exclusions from the previous mapping.
        return ::cuda::__coop::__group_by_partition<_StaticUnitCount, false, _Unit, _Bound>(__unit_count, __prev);
      }
      else
      {
        return ::cuda::__coop::__group_by_partial_partition<_StaticUnitCount, _Unit, _Bound>(__unit_count, __prev);
      }
    }
    else
    {
      return ::cuda::__coop::__group_by_partition<_StaticUnitCount, _Exhaustive, _Unit, _Bound>(__unit_count, __prev);
    }
  }();

  if constexpr (_PrevMappingResult::has_uniform_static_unit_count()
                && _PrevMappingResult::static_unit_count() == ::cuda::std::dynamic_extent
                && _PrevMappingResult::static_group_count() != 1)
  {
    static_assert(::cuda::std::is_same_v<_Unit, thread_level> && ::cuda::std::is_same_v<_Bound, warp_level>,
                  "group_by with multiple runtime-sized groups requires threads within a warp");

    // Excluded threads must also participate in the parent-wide ballot.
    const auto __leaders = ::__ballot_sync(
      __parent.__mapping_result().lane_mask().value(), __result.is_valid() && __result.unit_rank() == 0);
    if (__result.is_valid())
    {
      // The trailing zeros in the group's mask are the lanes below its first member.
      const auto __mask               = __result.lane_mask().value();
      const auto __lanes_before_group = ~__mask & (__mask - 1u);
      __result.__group_count_         = static_cast<uint32_t>(::cuda::std::popcount(__leaders));
      __result.__group_rank_          = static_cast<uint32_t>(::cuda::std::popcount(__leaders & __lanes_before_group));
    }
  }
  return __result;
}

template <::cuda::std::size_t _StaticUnitCount, bool _KeepPartial>
class group_by
{
  static_assert(_StaticUnitCount != 0, "_StaticUnitCount must not be zero");
  static_assert(::cuda::std::in_range<::cuda::std::uint32_t>(_StaticUnitCount),
                "_StaticUnitCount must be within uint32_t range");

public:
  _CCCL_DEVICE_API explicit constexpr group_by(unsigned __unit_count)
  {
    _CCCL_ASSERT(__unit_count == _StaticUnitCount, "__unit_count must match the static _StaticUnitCount");
  }

  _CCCL_TEMPLATE(bool _Keep = _KeepPartial)
  _CCCL_REQUIRES(_Keep)
  _CCCL_DEVICE_API explicit constexpr group_by(unsigned __unit_count, keep_partial_t)
      : group_by(__unit_count)
  {}

  template <class _Unit, class _ParentGroup, class _PrevMappingResult>
  _CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto
  map(const _Unit& __unit, const _ParentGroup& __parent, const _PrevMappingResult& __prev) const
  {
    return ::cuda::__coop::__group_by_map<_StaticUnitCount, true, _KeepPartial>(
      _StaticUnitCount, __unit, __parent, __prev);
  }

  template <class _Unit, class _ParentGroup, class _PrevMappingResult>
  _CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto map(
    const non_exhaustive_t&, const _Unit& __unit, const _ParentGroup& __parent, const _PrevMappingResult& __prev) const
  {
    return ::cuda::__coop::__group_by_map<_StaticUnitCount, false, _KeepPartial>(
      _StaticUnitCount, __unit, __parent, __prev);
  }
};

template <bool _KeepPartial>
class group_by<::cuda::std::dynamic_extent, _KeepPartial>
{
  ::cuda::std::uint32_t __unit_count_;

public:
  _CCCL_DEVICE_API explicit constexpr group_by(::cuda::std::uint32_t __unit_count)
      : __unit_count_{__unit_count}
  {
    _CCCL_ASSERT(__unit_count > 0, "__unit_count must be greater than 0");
  }

  _CCCL_TEMPLATE(bool _Keep = _KeepPartial)
  _CCCL_REQUIRES(_Keep)
  _CCCL_DEVICE_API explicit constexpr group_by(::cuda::std::uint32_t __unit_count, keep_partial_t)
      : group_by(__unit_count)
  {}

  template <class _Unit, class _ParentGroup, class _PrevMappingResult>
  _CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto
  map(const _Unit& __unit, const _ParentGroup& __parent, const _PrevMappingResult& __prev) const
  {
    return ::cuda::__coop::__group_by_map<::cuda::std::dynamic_extent, true, _KeepPartial>(
      __unit_count_, __unit, __parent, __prev);
  }

  template <class _Unit, class _ParentGroup, class _PrevMappingResult>
  _CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto map(
    const non_exhaustive_t&, const _Unit& __unit, const _ParentGroup& __parent, const _PrevMappingResult& __prev) const
  {
    return ::cuda::__coop::__group_by_map<::cuda::std::dynamic_extent, false, _KeepPartial>(
      __unit_count_, __unit, __parent, __prev);
  }
};

template <class _Tp>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES group_by(_Tp) -> group_by<::cuda::std::__maybe_static_ext<_Tp>>;

template <class _Tp>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES group_by(_Tp, keep_partial_t) -> group_by<::cuda::std::__maybe_static_ext<_Tp>, true>;

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_MAPPING_GROUP_BY_H
