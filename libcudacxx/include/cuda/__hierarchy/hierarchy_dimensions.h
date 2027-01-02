//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___HIERARCHY_HIERARCHY_DIMENSIONS_H
#define _CUDA___HIERARCHY_HIERARCHY_DIMENSIONS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_HAS_CTK()

#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/__hierarchy/level_dimensions.h> // IWYU pragma: keep
#  include <cuda/__hierarchy/traits.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__tuple_dir/apply.h>
#  include <cuda/std/__tuple_dir/get.h>
#  include <cuda/std/__tuple_dir/tuple.h>
#  include <cuda/std/__tuple_dir/tuple_cat.h>
#  include <cuda/std/__tuple_dir/tuple_indices.h>
#  include <cuda/std/__tuple_dir/tuple_leaf.h>
#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/__type_traits/fold.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/is_void.h>
#  include <cuda/std/__type_traits/type_list.h>
#  include <cuda/std/__utility/integer_sequence.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

namespace __detail
{
template <typename _Level>
[[nodiscard]] _CCCL_API constexpr auto __as_level(_Level __lvl) noexcept -> _Level
{
  return __lvl;
}

template <typename _LevelFn>
[[nodiscard]] _CCCL_API constexpr auto __as_level(_LevelFn* __fn) noexcept -> decltype(__fn())
{
  return {};
}

template <class _Unit, class _Level, class...>
inline constexpr bool __can_stack = __can_rhs_stack_on_lhs<_Unit, _Level>;

template <class _Unit, class _Upper, class _Lower, class... _Rest>
inline constexpr bool __can_stack<_Unit, _Upper, _Lower, _Rest...> =
  __can_rhs_stack_on_lhs<_Lower, _Upper> && __can_stack<_Unit, _Lower, _Rest...>;

template <class _Unit, class _Bottom>
using __hierarchy_unit_t _CCCL_NODEBUG =
  ::cuda::std::conditional_t<::cuda::std::is_void_v<_Unit>, __default_unit_below<_Bottom>, _Unit>;

// Reverse the prefix directly to avoid building a tuple of references.
template <class _Unit, class... _Prefix, class _First, class... _Rest>
[[nodiscard]] _CCCL_API constexpr auto
__reverse_hierarchy(const _Prefix&... __prefix, const _First& __first, const _Rest&... __rest) noexcept
{
  if constexpr (sizeof...(_Rest) == 0)
  {
    return hierarchy<_Unit, _First, _Prefix...>{__first, __prefix...};
  }
  else
  {
    return ::cuda::__detail::__reverse_hierarchy<_Unit, _First, _Prefix...>(__first, __prefix..., __rest...);
  }
}

template <class _Unit, class _First, class... _Rest>
[[nodiscard]] _CCCL_API constexpr auto __make_hierarchy(const _First& __first, const _Rest&... __rest) noexcept
{
  static_assert(__is_hierarchy_level_desc_v<_First> && (__is_hierarchy_level_desc_v<_Rest> && ...),
                "make_hierarchy requires a hierarchy level descriptor for each level");

  using _Bottom _CCCL_NODEBUG =
    ::cuda::std::__type_index_c<sizeof...(_Rest), __level_type_of<_First>, __level_type_of<_Rest>...>;
  using _ActualUnit _CCCL_NODEBUG = __hierarchy_unit_t<_Unit, _Bottom>;

  if constexpr (sizeof...(_Rest) == 0 || __can_stack<_ActualUnit, __level_type_of<_First>, __level_type_of<_Rest>...>)
  {
    return hierarchy<_ActualUnit, _First, _Rest...>{__first, __rest...};
  }
  else
  {
    using _ReverseUnit _CCCL_NODEBUG = __hierarchy_unit_t<_Unit, __level_type_of<_First>>;
    return ::cuda::__detail::__reverse_hierarchy<_ReverseUnit, _First>(__first, __rest...);
  }
}

template <::cuda::std::size_t _Index, class _Desc>
[[nodiscard]] _CCCL_API constexpr const _Desc&
__get_desc(const ::cuda::std::__tuple_leaf<_Index, _Desc>& __leaf) noexcept
{
  return __leaf.__get();
}

template <class _Unit, class... _Levels>
[[nodiscard]] _CCCL_API constexpr auto __from_levels(const _Levels&... __levels) noexcept
{
  return hierarchy<_Unit, _Levels...>{__levels...};
}

// Join a prefix of one hierarchy and a suffix of another, skipping any overlap.
template <class _Unit, class _Upper, class _Lower, ::cuda::std::size_t... _Is, ::cuda::std::size_t... _Js>
[[nodiscard]] _CCCL_API constexpr auto __join_hierarchies(
  const _Upper& __upper,
  const _Lower& __lower,
  ::cuda::std::__tuple_indices<_Is...>,
  ::cuda::std::__tuple_indices<_Js...>)
{
  return ::cuda::__detail::__from_levels<_Unit>(
    ::cuda::__detail::__get_desc<_Is>(__upper)..., ::cuda::__detail::__get_desc<_Js>(__lower)...);
}
} // namespace __detail

// Artificial empty hierarchy to make it possible for the config type to be
// empty, seems easier than checking everywhere in hierarchy APIs if its not
// empty. Any usage of an empty hierarchy other than combine should lead to an
// error anyway
struct __empty_hierarchy
{
  template <class _Other>
  [[nodiscard]] _CCCL_API _Other combine(const _Other& __other) const
  {
    return __other;
  }
};

/**
 * @brief Type representing a hierarchy of CUDA threads
 *
 * This type combines a number of hierarchy_level_desc objects to represent
 * dimensions of a (possibly partial) hierarchy of CUDA threads. It supports
 * accessing individual levels or queries combining dimensions of multiple
 * levels. This type should not be created directly and make_hierarchy function
 * should be used instead. For every level, the unit for its dimensions is
 * implied by the next level in the hierarchy, except for the last type, for
 * which its the BottomUnit template argument. In case the BottomUnit type is
 * thread_level, the hierarchy is considered complete and there exist an alias
 * template for it named hierarchy, that only takes the Levels...
 * template argument.
 *
 * @par Snippet
 * @code
 * #include <cudax/hierarchy_dimensions.cuh>
 *
 * auto hierarchy = make_hierarchy(grid_dims(256), block_dims<8, 8, 8>());
 * assert(hierarchy.level(grid).dims.x == 256);
 * static_assert(hierarchy.count(thread, block) == 8 * 8 * 8);
 * @endcode
 * @par
 *
 * @tparam BottomUnit
 *   Type indicating what is the unit of the last level in the hierarchy
 *
 * @tparam Levels
 *   Template parameter pack with the types of levels in the hierarchy, must be
 *   hierarchy_level_desc instances or types derived from it
 */
template <class _BottomUnit, class... _LevelDescs>
class hierarchy
{
  static_assert(__is_hierarchy_level_v<_BottomUnit>, "The bottom unit must be a hierarchy level");
  static_assert(__detail::__can_stack<_BottomUnit, typename _LevelDescs::level_type...>,
                "Provided levels can't create a valid hierarchy when stacked in the provided order or reversed");

  template <class, class...>
  friend class hierarchy;

  using _Indices _CCCL_NODEBUG = ::cuda::std::__make_tuple_indices_t<sizeof...(_LevelDescs)>;
  using _BottomLevel _CCCL_NODEBUG =
    ::cuda::std::__type_index_c<sizeof...(_LevelDescs) - 1, typename _LevelDescs::level_type...>;

  // Keep the storage layout of cuda::std::tuple without instantiating its converting constructors.
  ::cuda::std::__tuple_impl<_Indices, _LevelDescs...> __descs_;

  template <::cuda::std::size_t... _Is>
  [[nodiscard]] _CCCL_API constexpr bool
  __equal(const hierarchy& __other, ::cuda::std::__tuple_indices<_Is...>) const noexcept
  {
    return ((::cuda::__detail::__get_desc<_Is>(__descs_) == ::cuda::__detail::__get_desc<_Is>(__other.__descs_))
            && ...);
  }

  template <class _Unit, ::cuda::std::size_t... _Is>
  [[nodiscard]] _CCCL_API constexpr auto __fragment(::cuda::std::__tuple_indices<_Is...>) const noexcept
  {
    return ::cuda::__detail::__from_levels<_Unit>(::cuda::__detail::__get_desc<_Is>(__descs_)...);
  }

  // A custom level may occur more than once. Start the search at the beginning of the requested range.
  template <class _Level>
  [[nodiscard]] _CCCL_API static constexpr ::cuda::std::size_t __find_level(::cuda::std::size_t __first = 0) noexcept
  {
    constexpr bool __matches[] = {::cuda::std::is_same_v<_Level, typename _LevelDescs::level_type>...};

    while (__first < sizeof...(_LevelDescs) && !__matches[__first])
    {
      ++__first;
    }
    return __first;
  }

#  if !_CCCL_CUDA_COMPILER(NVRTC)
  template <class _Desc, ::cuda::std::size_t... _Is>
  [[nodiscard]] _CCCL_API constexpr auto __add_level(const _Desc& __desc, ::cuda::std::__tuple_indices<_Is...>) const
  {
    using _Level _CCCL_NODEBUG = __level_type_of<_Desc>;

    if constexpr (__detail::__can_rhs_stack_on_lhs<top_level_type, _Level>)
    {
      return hierarchy<_BottomUnit, _Desc, _LevelDescs...>{__desc, ::cuda::__detail::__get_desc<_Is>(__descs_)...};
    }
    else
    {
      static_assert(__detail::__can_rhs_stack_on_lhs<_Level, _BottomLevel>,
                    "Not supported order of levels in hierarchy");
      return hierarchy<__detail::__default_unit_below<_Level>, _LevelDescs..., _Desc>{
        ::cuda::__detail::__get_desc<_Is>(__descs_)..., __desc};
    }
  }
#  endif // !_CCCL_CUDA_COMPILER(NVRTC)

public:
  template <class _Level>
  static constexpr auto __level_idx =
    ::cuda::std::__find_exactly_one_t<_Level, typename _LevelDescs::level_type...>::value;

  using bottom_unit_type = _BottomUnit;
  using top_level_type   = ::cuda::std::__type_index_c<0, typename _LevelDescs::level_type...>;

  template <class _Level>
  using level_desc_type = ::cuda::std::__type_index_c<__level_idx<_Level>, _LevelDescs...>;

  template <class _Level>
  [[nodiscard]] _CCCL_API static constexpr bool has_level(const _Level& = _Level{}) noexcept
  {
    return (::cuda::std::is_same_v<_Level, typename _LevelDescs::level_type> || ...);
  }

  _CCCL_API constexpr hierarchy(const _LevelDescs&... __lds) noexcept
      : __descs_(::cuda::std::__tuple_variadic_constructor_tag{}, __lds...)
  {}

  _CCCL_TEMPLATE(class _BottomUnit2 = _BottomUnit)
  _CCCL_REQUIRES((!::cuda::std::is_void_v<_BottomUnit2>) )
  _CCCL_API constexpr hierarchy(const _BottomUnit2&, const _LevelDescs&... __lds) noexcept
      : __descs_(::cuda::std::__tuple_variadic_constructor_tag{}, __lds...)
  {}

  _CCCL_API constexpr hierarchy(const ::cuda::std::tuple<_LevelDescs...>& __lds) noexcept
      : __descs_(__lds.__base())
  {}

  _CCCL_TEMPLATE(class _BottomUnit2 = _BottomUnit)
  _CCCL_REQUIRES((!::cuda::std::is_void_v<_BottomUnit2>) )
  _CCCL_API constexpr hierarchy(const _BottomUnit2&, const ::cuda::std::tuple<_LevelDescs...>& __lds) noexcept
      : __descs_(__lds.__base())
  {}

  [[nodiscard]] _CCCL_API friend constexpr bool operator==(const hierarchy& __lhs, const hierarchy& __rhs) noexcept
  {
    return __lhs.__equal(__rhs, _Indices{});
  }

  [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const hierarchy& __lhs, const hierarchy& __rhs) noexcept
  {
    return !__lhs.__equal(__rhs, _Indices{});
  }

  /**
   * @brief Get a fragment of this hierarchy
   *
   * This member function can be used to get a fragment of the hierarchy its
   * called on. It returns a hierarchy that includes levels starting
   * with the level specified in Level and ending with a level before Unit.
   * Toegether with hierarchy_add_level function it can be used to create a new
   * hierarchy that is a modification of an existing hierarchy.
   * @par Snippet
   * @code
   * #include <cudax/hierarchy_dimensions.cuh>
   *
   * auto hierarchy = make_hierarchy(grid_dims(256), cluster_dims<4>(),
   * block_dims<8, 8, 8>()); auto fragment = hierarchy.fragment(block, grid);
   * auto new_hierarchy = hierarchy_add_level(fragment, block_dims<128>());
   * static_assert(new_hierarchy.count(thread, block) == 128);
   * @endcode
   * @par
   *
   * @tparam Unit
   *   Type indicating what should be the unit of the resulting fragment
   *
   * @tparam Level
   *   Type indicating what should be the top most level of the resulting
   * fragment
   */
  template <typename _Unit, typename _Level>
  _CCCL_API constexpr auto fragment(const _Unit& = _Unit(), const _Level& = _Level()) const noexcept
  {
    static_assert(hierarchy::has_level<_Level>(), "The hierarchy must contain the fragment's top level");
    static_assert(__has_bottom_unit_or_level_v<_Unit, hierarchy>,
                  "The fragment's unit must be a level in the hierarchy or its bottom unit");
    static_assert(__detail::__legal_unit_for_level<_Unit, _Level>,
                  "The fragment's unit must be valid below its top level");

    constexpr auto __first = __find_level<_Level>();
    constexpr auto __last  = __find_level<_Unit>(__first);
    static_assert(__first < __last, "A hierarchy fragment must contain at least one level");

    return __fragment<_Unit>(::cuda::std::__make_tuple_indices_t<__last, __first>{});
  }

  /**
   * @brief Returns level description associated with a specified hierarchy
   * level in this hierarchy.
   *
   * This function returns a copy of the object associated with the specified
   * level, that was passed into the hierarchy on its creation. Level need to be
   * levels present in this hierarchy.
   *
   * @par Snippet
   * @code
   * #include <cudax/hierarchy_dimensions.cuh>
   *
   * using namespace cuda;
   *
   * auto hierarchy = make_hierarchy(grid_dims(256), cluster_dims<4>(),
   * block_dims<8, 8, 8>());
   * static_assert(decltype(hierarchy.level(cluster).dims)::static_extent(0) ==
   * 4);
   * @endcode
   * @par
   *
   * @tparam Level
   *  Specifies the requested level
   */
  template <typename _Level>
  [[nodiscard]] _CCCL_API constexpr const level_desc_type<_Level>& level(const _Level&) const noexcept
  {
    static_assert(hierarchy::has_level<_Level>(), "The hierarchy must contain the requested level");
    return ::cuda::__detail::__get_desc<__level_idx<_Level>>(__descs_);
  }

  //! @brief Returns a new hierarchy with combined levels of this and the other
  //! supplied hierarchy
  //!
  //! This function combines this hierarchy with the supplied hierarchy, the
  //! resulting hierarchy holds levels present in both hierarchies. In case of
  //! overlap of levels this hierarchy is prioritized, so the result always
  //! holds all levels from this hierarchy and non-overlapping levels from the
  //! other hierarchy.
  //!
  //! @param __other The other hierarchy to be combined with this hierarchy
  //!
  //! @return Hierarchy holding the combined levels from both hierarchies
  template <class _OtherUnit, class... _OtherLevels>
  [[nodiscard]] _CCCL_API constexpr auto combine(const hierarchy<_OtherUnit, _OtherLevels...>& __other) const
  {
    using _OtherHierarchy _CCCL_NODEBUG   = hierarchy<_OtherUnit, _OtherLevels...>;
    using _OtherTopLevel _CCCL_NODEBUG    = typename _OtherHierarchy::top_level_type;
    using _OtherBottomLevel _CCCL_NODEBUG = typename _OtherHierarchy::_BottomLevel;

    if constexpr (__detail::__can_rhs_stack_on_lhs<_OtherTopLevel, _BottomLevel>)
    {
      // The other hierarchy starts immediately below this one.
      return ::cuda::__detail::__join_hierarchies<_OtherUnit>(
        __descs_, __other.__descs_, _Indices{}, typename _OtherHierarchy::_Indices{});
    }
    else if constexpr (_OtherHierarchy::template has_level<_BottomLevel>()
                       && (!_OtherHierarchy::template has_level<top_level_type>()
                           || ::cuda::std::is_same_v<top_level_type, _OtherTopLevel>) )
    {
      // Keep this hierarchy and append the other levels below the overlap.
      static_assert(__detail::__legal_unit_for_level<_OtherUnit, _BottomLevel>,
                    "The other hierarchy's bottom unit must be valid below this hierarchy's lowest level");

      constexpr auto __offset = _OtherHierarchy::template __find_level<_BottomLevel>() + 1;
      return ::cuda::__detail::__join_hierarchies<_OtherUnit>(
        __descs_,
        __other.__descs_,
        _Indices{},
        ::cuda::std::__make_tuple_indices_t<sizeof...(_OtherLevels), __offset>{});
    }
    else if constexpr (__detail::__can_rhs_stack_on_lhs<top_level_type, _OtherBottomLevel>)
    {
      return ::cuda::__detail::__join_hierarchies<_BottomUnit>(
        __other.__descs_, __descs_, typename _OtherHierarchy::_Indices{}, _Indices{});
    }
    else
    {
      // Prepend only the other levels above the overlap.
      static_assert(hierarchy::has_level<_OtherBottomLevel>()
                      && (!_OtherHierarchy::template has_level<_BottomLevel>()
                          || ::cuda::std::is_same_v<_BottomLevel, _OtherBottomLevel>),
                    "Can't combine the hierarchies");
      static_assert(__detail::__legal_unit_for_level<top_level_type, _OtherTopLevel>,
                    "This hierarchy's top level must be valid below the other hierarchy's top level");

      constexpr auto __count = _OtherHierarchy::template __find_level<top_level_type>();
      return ::cuda::__detail::__join_hierarchies<_BottomUnit>(
        __other.__descs_, __descs_, ::cuda::std::__make_tuple_indices_t<__count>{}, _Indices{});
    }
  }

#  ifndef _CCCL_DOXYGEN_INVOKED // Do not document
  [[nodiscard]] _CCCL_API constexpr hierarchy combine([[maybe_unused]] __empty_hierarchy __empty) const
  {
    return *this;
  }
#  endif // _CCCL_DOXYGEN_INVOKED

#  if !_CCCL_CUDA_COMPILER(NVRTC)
  template <class _NewLevel, class _Unit, class... _LevelDescs2>
  friend
    _CCCL_API constexpr auto hierarchy_add_level(const hierarchy<_Unit, _LevelDescs2...>& hierarchy, _NewLevel __lnew);
#  endif // !_CCCL_CUDA_COMPILER(NVRTC)
};

_CCCL_TEMPLATE(class... _LevelDescs)
_CCCL_REQUIRES(::cuda::std::__fold_and_v<__is_hierarchy_level_desc_v<_LevelDescs>...>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES hierarchy(const _LevelDescs&...)
  -> hierarchy<__detail::__default_unit_below<
                 ::cuda::std::__type_index_c<sizeof...(_LevelDescs) - 1, __level_type_of<_LevelDescs>...>>,
               _LevelDescs...>;

_CCCL_TEMPLATE(class _BottomUnit, class... _LevelDescs)
_CCCL_REQUIRES(
  __is_hierarchy_level_v<_BottomUnit> _CCCL_AND ::cuda::std::__fold_and_v<__is_hierarchy_level_desc_v<_LevelDescs>...>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES hierarchy(const _BottomUnit&, const _LevelDescs&...)
  -> hierarchy<_BottomUnit, _LevelDescs...>;

_CCCL_TEMPLATE(class... _LevelDescs)
_CCCL_REQUIRES(::cuda::std::__fold_and_v<__is_hierarchy_level_desc_v<_LevelDescs>...>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES hierarchy(const ::cuda::std::tuple<_LevelDescs...>&)
  -> hierarchy<__detail::__default_unit_below<
                 ::cuda::std::__type_index_c<sizeof...(_LevelDescs) - 1, __level_type_of<_LevelDescs>...>>,
               _LevelDescs...>;

_CCCL_TEMPLATE(class _BottomUnit, class... _LevelDescs)
_CCCL_REQUIRES(
  __is_hierarchy_level_v<_BottomUnit> _CCCL_AND ::cuda::std::__fold_and_v<__is_hierarchy_level_desc_v<_LevelDescs>...>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES hierarchy(const _BottomUnit&, const ::cuda::std::tuple<_LevelDescs...>&)
  -> hierarchy<_BottomUnit, _LevelDescs...>;

#  if !_CCCL_CUDA_COMPILER(NVRTC)

// TODO consider having LUnit optional argument for template argument deduction
/**
 * @brief Creates a hierarchy from passed in levels.
 *
 * This function takes any number of hierarchy_level_desc or derived objects
 * and creates a hierarchy out of them. Levels need to be in ascending
 * or descending order and the lowest level needs to be valid for thread_level
 * unit.
 *
 * @par Snippet
 * @code
 * #include <cudax/hierarchy_dimensions.cuh>
 *
 * using namespace cuda;
 *
 * auto hierarchy1 = make_hierarchy(grid_dims(256), cluster_dims<4>(),
 * block_dims<8, 8, 8>()); auto hierarchy2 = make_hierarchy(block_dims<8, 8,
 * 8>(), cluster_dims<4>(), grid_dims(256));
 * static_assert(cuda::std::is_same_v<decltype(hierarchy1),
 * decltype(hierarchy2)>);
 * @endcode
 * @par
 */
template <class _LUnit = void, class _L1, class... _LevelDescs>
_CCCL_API constexpr auto make_hierarchy(_L1 __l1, _LevelDescs... __ls) noexcept
{
  return ::cuda::__detail::__make_hierarchy<_LUnit>(
    ::cuda::__detail::__as_level(__l1), ::cuda::__detail::__as_level(__ls)...);
}

/**
 * @brief Add a level to a hierarchy
 *
 * This function returns a new hierarchy, that is a copy of the supplied
 * hierarchy with the supplied level added to it. This function will examine the
 * supplied level and add it either at the top or at the bottom of the
 * hierarchy, depending on what levels above and below it are valid for it.
 *
 * @par Snippet
 * @code
 * #include <cudax/hierarchy_dimensions.cuh>
 *
 * using namespace cuda;
 *
 * auto partial1 = make_hierarchy<block_level>(grid_dims(256),
 * cluster_dims<4>()); auto hierarchy1 = hierarchy_add_level(partial1,
 * block_dims<8, 8, 8>()); auto partial2 =
 * make_hierarchy<thread_level>(block_dims<8, 8, 8>(), cluster_dims<4>()); auto
 * hierarchy2 = hierarchy_add_level(partial2, grid_dims(256));
 * static_assert(cuda::std::is_same_v<decltype(hierarchy1),
 * decltype(hierarchy2)>);
 * @endcode
 * @par
 */
template <class _NewLevel, class _Unit, class... _LevelDescs>
_CCCL_API constexpr auto hierarchy_add_level(const hierarchy<_Unit, _LevelDescs...>& __hierarchy, _NewLevel __lnew)
{
  return __hierarchy.__add_level(
    ::cuda::__detail::__as_level(__lnew), typename hierarchy<_Unit, _LevelDescs...>::_Indices{});
}
#  endif // !_CCCL_CUDA_COMPILER(NVRTC)

_CCCL_END_NAMESPACE_CUDA

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK()

#endif // _CUDA___HIERARCHY_HIERARCHY_DIMENSIONS_H
