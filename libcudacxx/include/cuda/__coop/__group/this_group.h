//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_THIS_GROUP_H
#define _CUDA___COOP___GROUP_THIS_GROUP_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/__group/dispatch.h>
#  include <cuda/__coop/__group/fwd.h>
#  include <cuda/__coop/__group/group_view.h> // IWYU pragma: keep
#  include <cuda/__coop/__group/reconstruct_hierarchy.h>
#  include <cuda/__coop/__group/synchronizer/level_synchronizer.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__hierarchy/queries/count.h>
#  include <cuda/__hierarchy/queries/rank.h>
#  include <cuda/__hierarchy/traits.h>
#  include <cuda/__warp/lane_mask.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/__type_traits/always_false.h>
#  include <cuda/std/__type_traits/is_integer.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/type_identity.h>
#  include <cuda/std/__utility/forward.h>
#  include <cuda/std/__utility/move.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <class _Level>
struct __this_mapping_result
{
  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_group_count()
  {
    return 1;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t group_count() const
  {
    return 1;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_group_rank()
  {
    return 0;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t group_rank() const
  {
    return 0;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool has_uniform_static_unit_count()
  {
    return true;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_unit_count()
  {
    return 1;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t
  static_unit_count([[maybe_unused]] ::cuda::std::size_t __i)
  {
    _CCCL_ASSERT(__i < static_group_count(), "__i out of range");
    return 1;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t unit_count() const
  {
    return 1;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t unit_rank() const
  {
    return 0;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::device::lane_mask lane_mask() const
  {
    if constexpr (::cuda::std::is_same_v<_Level, thread_level>)
    {
      return ::cuda::device::lane_mask::this_lane();
    }
    else
    {
      return ::cuda::device::lane_mask::all();
    }
  }

  [[nodiscard]] _CCCL_DEVICE_API bool is_valid() const
  {
    return true;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_exhaustive()
  {
    return true;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return true;
  }
};

template <class _Level, class _Hierarchy>
class __this_group_base
{
  static_assert(__is_hierarchy_level_v<_Level>);
  static_assert(__is_hierarchy_v<_Hierarchy>);

  using _MappingResult _CCCL_NODEBUG        = __this_mapping_result<_Level>;
  using _SynchronizerInstance _CCCL_NODEBUG = level_synchronizer::__synchronizer_instance<_Level>;

  _MappingResult __mapping_result_{};
  _SynchronizerInstance __synchronizer_instance_{};

public:
  using unit_level                                 = _Level;
  using boundary_level                             = _Level;
  using __mapping_result_type _CCCL_NODEBUG        = _MappingResult;
  using __synchronizer_instance_type _CCCL_NODEBUG = _SynchronizerInstance;
  using hierarchy_type                             = _Hierarchy;
  using arrival_token                              = typename _SynchronizerInstance::arrival_token;

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool provides_arrive_wait()
  {
    return _SynchronizerInstance::provides_arrive_wait();
  }

  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(__is_hierarchy_type_of_v<_Hierarchy, _HierarchyLike>)
  _CCCL_DEVICE_API __this_group_base(const _HierarchyLike&) {}

  // Groups can't be copied, moved nor assigned.
  __this_group_base(const __this_group_base&)            = delete;
  __this_group_base(__this_group_base&&)                 = delete;
  __this_group_base& operator=(const __this_group_base&) = delete;
  __this_group_base& operator=(__this_group_base&&)      = delete;

  template <class _Fn>
  _CCCL_DEVICE_API decltype(auto) dispatch(const by_group_rank_t& __tag, _Fn&& __fn) const
  {
    return ::cuda::__coop::__dispatch(*this, __tag, ::cuda::std::forward<_Fn>(__fn));
  }

  template <class _Fn>
  _CCCL_DEVICE_API decltype(auto) dispatch(const by_unit_count_t& __tag, _Fn&& __fn) const
  {
    return ::cuda::__coop::__dispatch(*this, __tag, ::cuda::std::forward<_Fn>(__fn));
  }

  [[nodiscard]] _CCCL_DEVICE_API hierarchy_type hierarchy() const
  {
    return ::cuda::__coop::__reconstruct_hierarchy(::cuda::std::type_identity<hierarchy_type>{});
  }

  // todo(dabayer): Do we want to expose mapping result getter?
  [[nodiscard]] _CCCL_DEVICE_API const __mapping_result_type& __mapping_result() const _CCCL_LIFETIMEBOUND
  {
    return __mapping_result_;
  }

  [[nodiscard]] _CCCL_DEVICE_API const _SynchronizerInstance& __synchronizer_instance() const _CCCL_LIFETIMEBOUND
  {
    return __synchronizer_instance_;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return __mapping_result_type::is_always_contiguous();
  }

  _CCCL_DEVICE_API void sync() const
  {
    __synchronizer_instance_.do_sync(hierarchy());
  }

  _CCCL_DEVICE_API void sync(const aligned_t&) const
  {
    __synchronizer_instance_.do_sync_aligned(hierarchy());
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  [[nodiscard]] _CCCL_DEVICE_API typename _SynchronizerInstance2::arrival_token arrive() const
  {
    return __synchronizer_instance_.do_arrive(hierarchy());
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  [[nodiscard]] _CCCL_DEVICE_API typename _SynchronizerInstance2::arrival_token arrive(const aligned_t&) const
  {
    return __synchronizer_instance_.do_arrive_aligned(hierarchy());
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  _CCCL_DEVICE_API void wait(typename _SynchronizerInstance2::arrival_token&& __tok) const
  {
    __synchronizer_instance_.do_wait(hierarchy(), ::cuda::std::move(__tok));
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  _CCCL_DEVICE_API void wait(const aligned_t&, typename _SynchronizerInstance2::arrival_token&& __tok) const
  {
    __synchronizer_instance_.do_wait_aligned(hierarchy(), ::cuda::std::move(__tok));
  }

  _CCCL_TEMPLATE(class _InLevel)
  _CCCL_REQUIRES(__is_hierarchy_level_v<_InLevel>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_count(const _InLevel&)
  {
    if constexpr (::cuda::std::is_same_v<_InLevel, _Level>)
    {
      return 1;
    }
    else
    {
      return ::cuda::__static_count_query<_Level, _InLevel, _Hierarchy>();
    }
  }

  template <class _Tp, class _MappingResult, class _InLevel>
  [[nodiscard]] _CCCL_DEVICE_API static constexpr _Tp __count_as_impl(const _MappingResult&, const _InLevel&)
  {
    if constexpr (::cuda::std::is_same_v<_InLevel, _Level>)
    {
      return _Tp{1};
    }
    else
    {
      return ::cuda::__count_query<_Level, _InLevel>::template __call<_Tp>(
        ::cuda::__coop::__reconstruct_hierarchy(::cuda::std::type_identity<_Hierarchy>{}));
    }
  }

  _CCCL_TEMPLATE(class _Tp, class _InLevel)
  _CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp> _CCCL_AND __is_hierarchy_level_v<_InLevel>)
  [[nodiscard]] _CCCL_DEVICE_API constexpr _Tp count_as(const _InLevel& __in_level) const
  {
    return __count_as_impl<_Tp>(__mapping_result_, __in_level);
  }

  _CCCL_TEMPLATE(class _InLevel)
  _CCCL_REQUIRES(__is_hierarchy_level_v<_InLevel>)
  [[nodiscard]] _CCCL_DEVICE_API constexpr auto count(const _InLevel& __in_level) const
  {
    return __count_as_impl<typename _InLevel::__product_type>(__mapping_result_, __in_level);
  }

  //! @brief Returns the group rank within the level known at compile time, or @c cuda::std::dynamic_extent.
  _CCCL_TEMPLATE(class _InLevel)
  _CCCL_REQUIRES(__is_hierarchy_level_v<_InLevel>)
  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_rank(const _InLevel&)
  {
    return static_count(_InLevel{}) == 1 ? 0 : ::cuda::std::dynamic_extent;
  }

  template <class _Tp, class _MappingResult, class _InLevel>
  [[nodiscard]] _CCCL_DEVICE_API static _Tp __rank_as_impl(const _MappingResult&, const _InLevel&)
  {
    if constexpr (::cuda::std::is_same_v<_InLevel, _Level>)
    {
      return _Tp{0};
    }
    else
    {
      return ::cuda::__rank_query<_Level, _InLevel>::template __call<_Tp>(
        ::cuda::__coop::__reconstruct_hierarchy(::cuda::std::type_identity<_Hierarchy>{}));
    }
  }

  _CCCL_TEMPLATE(class _Tp, class _InLevel)
  _CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp> _CCCL_AND __is_hierarchy_level_v<_InLevel>)
  [[nodiscard]] _CCCL_DEVICE_API _Tp rank_as(const _InLevel& __in_level) const
  {
    return __rank_as_impl<_Tp>(__mapping_result_, __in_level);
  }

  _CCCL_TEMPLATE(class _InLevel)
  _CCCL_REQUIRES(__is_hierarchy_level_v<_InLevel>)
  [[nodiscard]] _CCCL_DEVICE_API typename _InLevel::__product_type rank(const _InLevel& __in_level) const
  {
    return __rank_as_impl<typename _InLevel::__product_type>(__mapping_result_, __in_level);
  }
};

template <class _Hierarchy>
class this_thread : public __this_group_base<thread_level, _Hierarchy>
{
  using __base_type _CCCL_NODEBUG = __this_group_base<thread_level, _Hierarchy>;

public:
  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(__is_hierarchy_type_of_v<_Hierarchy, _HierarchyLike>)
  _CCCL_DEVICE_API this_thread(const _HierarchyLike& __hier_like)
      : __base_type{__hier_like}
  {}
};

_CCCL_TEMPLATE(class _Hierarchy)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_Hierarchy>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_thread(const _Hierarchy&) -> this_thread<__hierarchy_type_of<_Hierarchy>>;

template <class _Hierarchy>
class this_warp : public __this_group_base<warp_level, _Hierarchy>
{
  using __base_type _CCCL_NODEBUG = __this_group_base<warp_level, _Hierarchy>;

public:
  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(__is_hierarchy_type_of_v<_Hierarchy, _HierarchyLike>)
  _CCCL_DEVICE_API this_warp(const _HierarchyLike& __hier_like)
      : __base_type{__hier_like}
  {}
};

_CCCL_TEMPLATE(class _Hierarchy)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_Hierarchy>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_warp(const _Hierarchy&) -> this_warp<__hierarchy_type_of<_Hierarchy>>;

template <class _Hierarchy>
class this_block : public __this_group_base<block_level, _Hierarchy>
{
  using __base_type _CCCL_NODEBUG = __this_group_base<block_level, _Hierarchy>;

public:
  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(__is_hierarchy_type_of_v<_Hierarchy, _HierarchyLike>)
  _CCCL_DEVICE_API this_block(const _HierarchyLike& __hier_like)
      : __base_type{__hier_like}
  {}
};

_CCCL_TEMPLATE(class _Hierarchy)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_Hierarchy>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_block(const _Hierarchy&) -> this_block<__hierarchy_type_of<_Hierarchy>>;

template <class _Hierarchy>
class this_cluster : public __this_group_base<cluster_level, _Hierarchy>
{
  using __base_type _CCCL_NODEBUG = __this_group_base<cluster_level, _Hierarchy>;

public:
  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(__is_hierarchy_type_of_v<_Hierarchy, _HierarchyLike>)
  _CCCL_DEVICE_API this_cluster(const _HierarchyLike& __hier_like)
      : __base_type{__hier_like}
  {}
};

_CCCL_TEMPLATE(class _Hierarchy)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_Hierarchy>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_cluster(const _Hierarchy&) -> this_cluster<__hierarchy_type_of<_Hierarchy>>;

template <class _Hierarchy>
class this_grid : public __this_group_base<grid_level, _Hierarchy>
{
  using __base_type _CCCL_NODEBUG = __this_group_base<grid_level, _Hierarchy>;

public:
  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(__is_hierarchy_type_of_v<_Hierarchy, _HierarchyLike>)
  _CCCL_DEVICE_API this_grid(const _HierarchyLike& __hier_like)
      : __base_type{__hier_like}
  {}
};

_CCCL_TEMPLATE(class _Hierarchy)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_Hierarchy>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_grid(const _Hierarchy&) -> this_grid<__hierarchy_type_of<_Hierarchy>>;

_CCCL_TEMPLATE(class _Level, class _HierarchyLike)
_CCCL_REQUIRES(__is_hierarchy_level_v<_Level> _CCCL_AND __is_or_has_hierarchy_member_v<_HierarchyLike>)
_CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto make_this_group(const _Level&, const _HierarchyLike& __hier_like)
{
  if constexpr (::cuda::std::is_same_v<_Level, thread_level>)
  {
    return this_thread{__hier_like};
  }
  else if constexpr (::cuda::std::is_same_v<_Level, warp_level>)
  {
    return this_warp{__hier_like};
  }
  else if constexpr (::cuda::std::is_same_v<_Level, block_level>)
  {
    return this_block{__hier_like};
  }
  else if constexpr (::cuda::std::is_same_v<_Level, cluster_level>)
  {
    return this_cluster{__hier_like};
  }
  else if constexpr (::cuda::std::is_same_v<_Level, grid_level>)
  {
    return this_grid{__hier_like};
  }
  else
  {
    static_assert(::cuda::std::__always_false_v<_Level>, "unknown _Level");
  }
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_THIS_GROUP_H
