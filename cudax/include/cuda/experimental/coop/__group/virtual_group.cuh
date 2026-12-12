//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_COOP___GROUP_VIRTUAL_GROUP_CUH
#define _CUDA_EXPERIMENTAL_COOP___GROUP_VIRTUAL_GROUP_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__warp/lane_mask.h>
#include <cuda/hierarchy>
#include <cuda/std/__bit/popcount.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__type_traits/is_integer.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/cstdint>

#include <cuda/experimental/coop/__group/concepts.cuh>
#include <cuda/experimental/coop/__group/dispatch.cuh>
#include <cuda/experimental/coop/__group/fwd.cuh>
#include <cuda/experimental/coop/__group/group_view.cuh>
#include <cuda/experimental/coop/__group/mapping/mapping_result.cuh>
#include <cuda/experimental/coop/__group/queries.cuh>
#include <cuda/experimental/coop/__group/traits.cuh>

#include <cuda/std/__cccl/prologue.h>

#ifndef _CCCL_DOXYGEN_INVOKED

namespace cuda::experimental::coop
{
template <class _Unit, class _ParentGroup>
[[nodiscard]] _CCCL_DEVICE_API constexpr auto __make_init_group_mapping_result(const _ParentGroup& __parent_group)
{
  using _ParentMappingResult = typename _ParentGroup::__mapping_result_type;
  using _InitMappingResult   = __mapping_result<
    __uniform_static_unit_count<1, ::cuda::experimental::coop::__static_count_query_group<_Unit, _ParentGroup>()>,
    /*initial is always exhaustive*/ true,
    _ParentMappingResult::is_always_contiguous()>;

  return _InitMappingResult{
    /*initial group count*/ 1,
    /*initial group rank*/ 0,
    ::cuda::experimental::coop::__count_query_group<::cuda::std::uint32_t, _Unit>(__parent_group),
    ::cuda::experimental::coop::__rank_query_group<::cuda::std::uint32_t, _Unit>(__parent_group),
    __parent_group.__mapping_result().lane_mask()};
}

template <class _Unit, class _MappingResult>
_CCCL_DEVICE_API void __check_group_mapping_result(const _MappingResult& __mapping_result)
{
  _CCCL_ASSERT(__mapping_result.group_rank() < __mapping_result.group_count(), "invalid group rank");
  _CCCL_ASSERT(__mapping_result.unit_rank() < __mapping_result.unit_count(), "invalid unit rank");

  if constexpr (::cuda::std::is_same_v<_Unit, thread_level>)
  {
    _CCCL_ASSERT(
      (__mapping_result.lane_mask() & ::cuda::device::lane_mask::this_lane()) != ::cuda::device::lane_mask::none(),
      "invalid lane mask - this lane must be contained in the lane mask");
    _CCCL_ASSERT(static_cast<::cuda::std::uint32_t>(::cuda::std::popcount(__mapping_result.lane_mask().value()))
                   <= __mapping_result.unit_count(),
                 "invalid lane mask - too many lanes are set in the lane mask");
  }
  else
  {
    _CCCL_ASSERT(__mapping_result.lane_mask() == ::cuda::device::lane_mask::all(),
                 "invalid lane mask - must be equal to cuda::device::lane_mask::all() when _Unit is not "
                 "cuda::thread_level");
  }
}

template <class _Unit, class _ParentGroup, class _Mapping>
[[nodiscard]] _CCCL_DEVICE_API constexpr auto
__do_group_mapping(const _Unit& __unit, const _ParentGroup& __parent, _Mapping&& __mapping)
{
  const auto __init_mapping_result = ::cuda::experimental::coop::__make_init_group_mapping_result<_Unit>(__parent);
  const auto __mapping_result      = __mapping.map(__unit, __parent, __init_mapping_result);
  _CCCL_ASSERT(__mapping_result.is_valid(), "every unit must have an assigned group");
  ::cuda::experimental::coop::__check_group_mapping_result<_Unit>(__mapping_result);
  return __mapping_result;
}

template <class _Unit, class _ParentGroup, class _Mapping>
[[nodiscard]] _CCCL_DEVICE_API constexpr auto __do_group_mapping(
  const non_exhaustive_t& __non_exhaustive, const _Unit& __unit, const _ParentGroup& __parent, _Mapping&& __mapping)
{
  const auto __init_mapping_result = ::cuda::experimental::coop::__make_init_group_mapping_result<_Unit>(__parent);
  const auto __mapping_result      = __mapping.map(__non_exhaustive, __unit, __parent, __init_mapping_result);
  if (__mapping_result.is_valid())
  {
    ::cuda::experimental::coop::__check_group_mapping_result<_Unit>(__mapping_result);
  }
  return __mapping_result;
}

template <class... _Args>
using __group_mapping_result_t _CCCL_NODEBUG =
  decltype(::cuda::experimental::coop::__do_group_mapping(::cuda::std::declval<_Args>()...));

template <class _Unit, class _ParentGroup, class _MappingResult>
class virtual_group
{
  static_assert(__is_hierarchy_level_v<_Unit>);
  static_assert(group<_ParentGroup>);
  static_assert(::cuda::std::is_same_v<_ParentGroup, __viewed_group_t<_ParentGroup>>,
                "the parent group must not be a group_view");
  static_assert(__unit_same_as_or_below_v<_Unit, typename _ParentGroup::unit_level>,
                "unit_level must be same as or below _ParentGroup's unit_level");

  using _Hierarchy _CCCL_NODEBUG            = typename _ParentGroup::hierarchy_type;
  using _ParentMappingResult _CCCL_NODEBUG  = typename _ParentGroup::__mapping_result_type;
  using _SynchronizerInstance _CCCL_NODEBUG = typename _ParentGroup::__synchronizer_instance_type;
  static_assert(__group_mapping_result<_MappingResult>);

  _Hierarchy __hier_;
  _MappingResult __mapping_result_;
  _SynchronizerInstance __synchronizer_instance_;

public:
  using unit_level                                 = _Unit;
  using boundary_level                             = typename _ParentGroup::boundary_level;
  using hierarchy_type                             = _Hierarchy;
  using __mapping_result_type _CCCL_NODEBUG        = _MappingResult;
  using __synchronizer_instance_type _CCCL_NODEBUG = _SynchronizerInstance;
  using arrival_token                              = typename _ParentGroup::arrival_token;

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool provides_arrive_wait()
  {
    return _SynchronizerInstance::provides_arrive_wait();
  }

  _CCCL_TEMPLATE(class _Mapping)
  _CCCL_REQUIRES(::cuda::std::is_same_v<_MappingResult, __group_mapping_result_t<_Unit, _ParentGroup, _Mapping>>)
  _CCCL_DEVICE_API explicit virtual_group(
    const _Unit& __unit, const _ParentGroup& __parent _CCCL_LIFETIMEBOUND, _Mapping&& __mapping)
      : __hier_{__parent.hierarchy()}
      , __mapping_result_{::cuda::experimental::coop::__do_group_mapping(
          __unit, __parent, ::cuda::std::forward<_Mapping>(__mapping))}
      , __synchronizer_instance_{__parent.__synchronizer_instance()}
  {
    _CCCL_ASSERT(__mapping_result_.is_valid(), "virtual_group requires all units to be part of the group");
  }

  _CCCL_TEMPLATE(class _ParentUnit, class _ParentMappingResult, class _Mapping)
  _CCCL_REQUIRES(::cuda::std::is_same_v<
                 _MappingResult,
                 __group_mapping_result_t<_Unit, group_view<_ParentUnit, _ParentGroup, _ParentMappingResult>, _Mapping>>)
  _CCCL_DEVICE_API explicit virtual_group(const _Unit& __unit,
                                          const group_view<_ParentUnit, _ParentGroup, _ParentMappingResult>& __parent,
                                          _Mapping&& __mapping)
      : __hier_{__parent.hierarchy()}
      , __mapping_result_{::cuda::experimental::coop::__do_group_mapping(
          __unit, __parent, ::cuda::std::forward<_Mapping>(__mapping))}
      , __synchronizer_instance_{__parent.__synchronizer_instance()}
  {
    _CCCL_ASSERT(__mapping_result_.is_valid(), "virtual_group requires all units to be part of the group");
  }

  // Groups can't be copied, moved nor assigned.
  virtual_group(const virtual_group&)            = delete;
  virtual_group(virtual_group&&)                 = delete;
  virtual_group& operator=(const virtual_group&) = delete;
  virtual_group& operator=(virtual_group&&)      = delete;

  template <class _Fn>
  _CCCL_DEVICE_API decltype(auto) dispatch(const by_group_rank_t& __tag, _Fn&& __fn) const
  {
    return ::cuda::experimental::coop::__dispatch(*this, __tag, ::cuda::std::forward<_Fn>(__fn));
  }

  template <class _Fn>
  _CCCL_DEVICE_API decltype(auto) dispatch(const by_unit_count_t& __tag, _Fn&& __fn) const
  {
    return ::cuda::experimental::coop::__dispatch(*this, __tag, ::cuda::std::forward<_Fn>(__fn));
  }

  [[nodiscard]] _CCCL_DEVICE_API const hierarchy_type& hierarchy() const _CCCL_LIFETIMEBOUND
  {
    return __hier_;
  }

  [[nodiscard]] _CCCL_DEVICE_API const _MappingResult& __mapping_result() const _CCCL_LIFETIMEBOUND
  {
    return __mapping_result_;
  }

  [[nodiscard]] _CCCL_DEVICE_API const _SynchronizerInstance& __synchronizer_instance() const _CCCL_LIFETIMEBOUND
  {
    return __synchronizer_instance_;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return _MappingResult::is_always_contiguous();
  }

  _CCCL_DEVICE_API void sync() const
  {
    // We can skip mapping result validity check, because virtual_group requires all units to be part of a group.
    __synchronizer_instance_.do_sync(__hier_);
  }

  _CCCL_DEVICE_API void sync(const aligned_t&) const
  {
    // We can skip mapping result validity check, because virtual_group requires all units to be part of a group.
    __synchronizer_instance_.do_sync_aligned(__hier_);
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  _CCCL_DEVICE_API void arrive_only() const
  {
    __synchronizer_instance_.do_arrive_only(__hier_);
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  _CCCL_DEVICE_API void arrive_only(const aligned_t&) const
  {
    __synchronizer_instance_.do_arrive_only_aligned(__hier_);
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  [[nodiscard]] _CCCL_DEVICE_API typename _SynchronizerInstance2::arrival_token arrive() const
  {
    return __synchronizer_instance_.do_arrive(__hier_);
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  [[nodiscard]] _CCCL_DEVICE_API typename _SynchronizerInstance2::arrival_token arrive(const aligned_t&) const
  {
    return __synchronizer_instance_.do_arrive_aligned(__hier_);
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  _CCCL_DEVICE_API void wait(typename _SynchronizerInstance2::arrival_token&& __tok) const
  {
    __synchronizer_instance_.do_wait(__hier_, ::cuda::std::move(__tok));
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  _CCCL_DEVICE_API void wait(const aligned_t&, typename _SynchronizerInstance2::arrival_token&& __tok) const
  {
    __synchronizer_instance_.do_wait_aligned(__hier_, ::cuda::std::move(__tok));
  }

  _CCCL_TEMPLATE(class _Arg)
  _CCCL_REQUIRES(__is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_count(const _Arg&)
  {
    return _MappingResult::static_group_count();
  }

  _CCCL_TEMPLATE(class _Tp, class _QueryMappingResult, class _Arg)
  _CCCL_REQUIRES(__is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr _Tp
  __count_as_impl(const _QueryMappingResult& __mapping_result, const _Hierarchy&, const _Arg&)
  {
    // We can skip mapping result validity check, because virtual_group requires all units to be part of a group.
    return static_cast<_Tp>(__mapping_result.group_count());
  }

  _CCCL_TEMPLATE(class _Tp, class _Arg)
  _CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp> _CCCL_AND __is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API constexpr _Tp count_as(const _Arg& __parent) const
  {
    return __count_as_impl<_Tp>(__mapping_result_, __hier_, __parent);
  }

  _CCCL_TEMPLATE(class _Arg)
  _CCCL_REQUIRES(__is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API constexpr auto count(const _Arg& __parent) const
  {
    return __count_as_impl<typename boundary_level::__product_type>(__mapping_result_, __hier_, __parent);
  }

  //! @brief Returns the group rank within the parent known at compile time, or @c cuda::std::dynamic_extent.
  _CCCL_TEMPLATE(class _Arg)
  _CCCL_REQUIRES(__is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_rank(const _Arg&)
  {
    return _MappingResult::static_group_rank();
  }

  _CCCL_TEMPLATE(class _Tp, class _QueryMappingResult, class _Arg)
  _CCCL_REQUIRES(__is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr _Tp
  __rank_as_impl(const _QueryMappingResult& __mapping_result, const _Hierarchy&, const _Arg&)
  {
    // We can skip mapping result validity check, because virtual_group requires all units to be part of a group.
    return static_cast<_Tp>(__mapping_result.group_rank());
  }

  _CCCL_TEMPLATE(class _Tp, class _Arg)
  _CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp> _CCCL_AND __is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API _Tp rank_as(const _Arg& __parent) const
  {
    return __rank_as_impl<_Tp>(__mapping_result_, __hier_, __parent);
  }

  _CCCL_TEMPLATE(class _Arg)
  _CCCL_REQUIRES(__is_parent_group_query_v<_Arg, _ParentGroup>)
  [[nodiscard]] _CCCL_DEVICE_API typename boundary_level::__product_type rank(const _Arg& __parent) const
  {
    return __rank_as_impl<typename boundary_level::__product_type>(__mapping_result_, __hier_, __parent);
  }
};

_CCCL_TEMPLATE(class _Unit,
               class _ParentGroup,
               class _Mapping,
               class _MappingResult = __group_mapping_result_t<_Unit, _ParentGroup, _Mapping>)
_CCCL_REQUIRES(__is_hierarchy_level_v<_Unit> _CCCL_AND group<_ParentGroup> _CCCL_AND
                 __unit_same_as_or_below_v<_Unit, typename _ParentGroup::unit_level>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES virtual_group(const _Unit&, const _ParentGroup&, _Mapping&&)
  -> virtual_group<_Unit, _ParentGroup, _MappingResult>;

_CCCL_TEMPLATE(class _Unit,
               class _ParentUnit,
               class _ParentGroup,
               class _ParentMappingResult,
               class _Mapping,
               class _MappingResult =
                 __group_mapping_result_t<_Unit, group_view<_ParentUnit, _ParentGroup, _ParentMappingResult>, _Mapping>)
_CCCL_REQUIRES(__is_hierarchy_level_v<_Unit> _CCCL_AND __unit_same_as_or_below_v<_Unit, _ParentUnit>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES
virtual_group(const _Unit&, const group_view<_ParentUnit, _ParentGroup, _ParentMappingResult>&, _Mapping&&)
  -> virtual_group<_Unit, _ParentGroup, _MappingResult>;
} // namespace cuda::experimental::coop

#endif // !_CCCL_DOXYGEN_INVOKED

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_COOP___GROUP_VIRTUAL_GROUP_CUH
