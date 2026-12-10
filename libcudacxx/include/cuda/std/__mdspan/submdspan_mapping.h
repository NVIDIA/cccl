//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___MDSPAN_SUBMDSPAN_MAPPING_H
#define _CUDA_STD___MDSPAN_SUBMDSPAN_MAPPING_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/mdspan.h>
#include <cuda/std/__mdspan/concepts.h>
#include <cuda/std/__mdspan/layout_left.h>
#include <cuda/std/__mdspan/layout_right.h>
#include <cuda/std/__mdspan/layout_stride.h>
#include <cuda/std/__mdspan/mdspan.h>
#include <cuda/std/__mdspan/submdspan_extents.h>
#include <cuda/std/__mdspan/submdspan_helper.h>
#include <cuda/std/__type_traits/integral_constant_like.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/make_unsigned.h>
#include <cuda/std/__type_traits/remove_cv.h>
#include <cuda/std/__type_traits/type_list.h>
#include <cuda/std/__utility/integer_sequence.h>
#include <cuda/std/array>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// [mdspan.sub.map]

// [mdspan.submdspan.submdspan.mapping.result]
template <class _LayoutMapping>
struct submdspan_mapping_result
{
  static_assert(__mdspan_detail::__layout_mapping_req<_LayoutMapping>,
                "[mdspan.submdspan.submdspan.mapping.result] shall meet the layout mapping requirements");

  _CCCL_NO_UNIQUE_ADDRESS _LayoutMapping mapping{};
  size_t offset{};
};

// [mdspan.sub.map.common]
// mdspan.sub.map.common-2
template <class _Extents, class... _Slices>
_CCCL_CONCEPT __matching_number_of_slices = sizeof...(_Slices) == _Extents::rank();

template <size_t _SliceIndex, class _LayoutMapping, class... _Slices>
[[nodiscard]] _CCCL_API constexpr auto
__get_submdspan_strides(const _LayoutMapping& __mapping, _Slices... __slices) noexcept
{
  using _SliceType = __get_slice_type<_SliceIndex, _Slices...>;
  using _Extents   = typename _LayoutMapping::extents_type;
  using _IndexType = typename _Extents::index_type;
  if constexpr (__is_strided_slice<remove_cv_t<_SliceType>>)
  {
    _SliceType& __slice     = ::cuda::std::__get_slice_at<_SliceIndex>(__slices...);
    using __unsigned_stride = make_unsigned_t<typename _SliceType::stride_type>;
    using __unsigned_extent = make_unsigned_t<typename _SliceType::extent_type>;
    return static_cast<_IndexType>(
      __mapping.stride(_SliceIndex)
      * (static_cast<__unsigned_stride>(__slice.stride) < static_cast<__unsigned_extent>(__slice.extent)
           ? ::cuda::std::__de_ice(__slice.stride)
           : 1));
  }
  else
  {
    return static_cast<_IndexType>(__mapping.stride(_SliceIndex));
  }
}

template <class _LayoutMapping, class... _Slices, size_t... _SliceIndices>
[[nodiscard]] _CCCL_API constexpr auto
__submdspan_strides(index_sequence<_SliceIndices...>, const _LayoutMapping& __mapping, _Slices... __slices) noexcept
{
  using _Extents    = typename _LayoutMapping::extents_type;
  using _IndexType  = typename _Extents::index_type;
  using _SubExtents = __get_subextents_t<_Extents, _Slices...>;
  return array<_IndexType, _SubExtents::rank()>{
    ::cuda::std::__get_submdspan_strides<_SliceIndices>(__mapping, __slices...)...};
}

_CCCL_TEMPLATE(class _LayoutMapping, class... _Slices)
_CCCL_REQUIRES(__matching_number_of_slices<typename _LayoutMapping::extents_type, _Slices...>)
[[nodiscard]] _CCCL_API constexpr auto __submdspan_strides(const _LayoutMapping& __mapping, _Slices... __slices)
{
  using _Extents                = typename _LayoutMapping::extents_type;
  using _IndexType              = typename _Extents::index_type;
  const auto __filtered_indices = ::cuda::std::__filter_slices_convertible_to_index<_IndexType, _Slices...>(
    index_sequence<>{}, ::cuda::std::index_sequence_for<_Slices...>());
  return ::cuda::std::__submdspan_strides(__filtered_indices, __mapping, __slices...);
}

#if _CCCL_COMPILER(GCC, <, 11)
// GCC 10 rejects __submdspan_offset as a constant expression when this pack expansion shares a
// function with the pack expansion that calls the layout mapping. Keep the two expansions apart.
template <class _IndexType, size_t... _SliceIndices, class... _Slices>
[[nodiscard]] _CCCL_API constexpr array<_IndexType, sizeof...(_SliceIndices)>
__submdspan_slice_offsets(index_sequence<_SliceIndices...>, _Slices... __slices)
{
  return {::cuda::std::__first_extent_from_slice<_IndexType, _SliceIndices>(__slices...)...};
}
#endif // _CCCL_COMPILER(GCC, <, 11)

// [mdspan.sub.map.common-8]
template <class _LayoutMapping, class... _Slices, size_t... _SliceIndices>
[[nodiscard]] _CCCL_API constexpr size_t
__submdspan_offset(index_sequence<_SliceIndices...>, const _LayoutMapping& __mapping, _Slices... __slices)
{
  using _Extents   = typename _LayoutMapping::extents_type;
  using _IndexType = typename _Extents::index_type;
  // If first_<index_type, k>(slices...)
  const array<_IndexType, _Extents::rank()> __offsets =
#if _CCCL_COMPILER(GCC, <, 11)
    ::cuda::std::__submdspan_slice_offsets<_IndexType>(index_sequence<_SliceIndices...>{}, __slices...);
#else // ^^^ _CCCL_COMPILER(GCC, <, 11) ^^^ / vvv !_CCCL_COMPILER(GCC, <, 11) vvv
    {::cuda::std::__first_extent_from_slice<_IndexType, _SliceIndices>(__slices...)...};
#endif // !_CCCL_COMPILER(GCC, <, 11)

  using _SubExtents = __get_subextents_t<_Extents, _Slices...>;
  for (size_t __index = 0; __index != _SubExtents::rank(); ++__index)
  {
    // If first_<index_type, k>(slices...) equals extents().extent(k) for any rank index k of extents()
    if (__offsets[__index] == __mapping.extents().extent(__index))
    {
      // then let offset be a value of type size_t equal to (*this).required_span_size()
      return static_cast<size_t>(__mapping.required_span_size());
    }
  }
  // Otherwise, let offset be a value of type size_t equal to (*this)(first_<index_type, P>(slices...)...).
  return static_cast<size_t>(__mapping(__offsets[_SliceIndices]...));
}

_CCCL_TEMPLATE(class _LayoutMapping, class... _Slices)
_CCCL_REQUIRES(__matching_number_of_slices<typename _LayoutMapping::extents_type, _Slices...>)
[[nodiscard]] _CCCL_API constexpr size_t __submdspan_offset(const _LayoutMapping& __mapping, _Slices... __slices)
{
  return ::cuda::std::__submdspan_offset(::cuda::std::index_sequence_for<_Slices...>(), __mapping, __slices...);
}

// [mdspan.sub.map.common-9]
// [mdspan.sub.map.common-9.1]
template <class _SliceType>
_CCCL_CONCEPT __is_strided_slice_stride_of_one = _CCCL_REQUIRES_EXPR((_SliceType))(
  requires(__is_strided_slice<remove_cv_t<_SliceType>>),
  requires(__integral_constant_like<typename _SliceType::stride_type>),
  requires(_SliceType::stride_type::value == 1));

template <class _LayoutMapping, class _SliceType>
_CCCL_API constexpr bool __is_unit_stride_slice()
{
  // [mdspan.sub.map.common-9.1]
  // NOLINTBEGIN(bugprone-branch-clone)
  if constexpr (__is_strided_slice_stride_of_one<_SliceType>)
  {
    return true;
  }
  // [mdspan.sub.map.common-9.2]
  else if constexpr (__index_pair_like<_SliceType, typename _LayoutMapping::index_type>)
  {
    return true;
  }
  // [mdspan.sub.map.common-9.3]
  else
  {
    return is_convertible_v<_SliceType, full_extent_t>;
  }
  // NOLINTEND(bugprone-branch-clone)
}

template <size_t _Offset, class _Indices, class... _Slices>
inline constexpr bool __all_slices_are_full_extent_v = false;

template <size_t _Offset, size_t... _Indices, class... _Slices>
inline constexpr bool __all_slices_are_full_extent_v<_Offset, index_sequence<_Indices...>, _Slices...> =
  (is_convertible_v<__type_index_c<_Offset + _Indices, _Slices...>, full_extent_t> && ...);

// [mdspan.sub.map.left]
// submdspan_mapping_result{layout_left::mapping(sub_ext), offset}, if SubExtents::rank() == 0 is true;
template <class _LayoutMapping, class _SubExtents, class... _Slices>
_CCCL_API constexpr bool __can_layout_left()
{
  // [mdspan.sub.map.left-1.2]
  constexpr auto __sub_rank = _SubExtents::rank();
  if constexpr (__sub_rank == 0)
  {
    return true;
  }
  // [mdspan.sub.map.left-1.3.2]
  // for k equal to SubExtents::rank() - 1, SliceSpecifiers...[k] is a unit-stride slice type;
  else if constexpr (::cuda::std::__is_unit_stride_slice<_LayoutMapping, __type_index_c<__sub_rank - 1, _Slices...>>())
  { // [mdspan.sub.map.left-1.3.1]
    // for each k in the range [0, SubExtents::rank() - 1), SliceSpecifiers...[k] denotes full_extent_t;
    return __all_slices_are_full_extent_v<0, make_index_sequence<__sub_rank - 1>, _Slices...>;
  }
  else
  {
    return false;
  }
}

_CCCL_TEMPLATE(class _Extents, class... _Slices)
_CCCL_REQUIRES(__matching_number_of_slices<_Extents, _Slices...>)
[[nodiscard]] _CCCL_API constexpr auto
__submdspan_mapping_impl(const typename layout_left::mapping<_Extents>& __mapping, _Slices... __slices)
{
  if constexpr (_Extents::rank() == 0)
  { // [mdspan.sub.map.left-1.1]
    // submdspan_mapping_result{*this, 0}, if Extents::rank() == 0 is true;
    return submdspan_mapping_result{__mapping, 0};
  }
  else
  {
    using _SubExtents    = __get_subextents_t<_Extents, _Slices...>;
    const auto __sub_ext = ::cuda::std::submdspan_extents(__mapping.extents(), __slices...);
    const auto __offset  = ::cuda::std::__submdspan_offset(__mapping, __slices...);
    if constexpr (::cuda::std::__can_layout_left<typename layout_left::mapping<_Extents>, _SubExtents, _Slices...>())
    { // [mdspan.sub.map.left-1.2]
      // [mdspan.sub.map.left-1.3]
      // otherwise, submdspan_mapping_result{layout_left::mapping(sub_ext), offset}
      using __sub_mapping_t = layout_left::template mapping<_SubExtents>;
      return submdspan_mapping_result<__sub_mapping_t>{__sub_mapping_t{__sub_ext}, __offset};
    }
    // [mdspan.sub.map.left-1.4]
    // TODO: Implement padded layouts
    else
    { // [mdspan.sub.map.left-1.5]
      // otherwise, submdspan_mapping_result{layout_stride::mapping(sub_ext, sub_strides), offset}
      using __sub_mapping_t    = layout_stride::template mapping<_SubExtents>;
      const auto __sub_strides = ::cuda::std::__submdspan_strides(__mapping, __slices...);
      return submdspan_mapping_result<__sub_mapping_t>{__sub_mapping_t{__sub_ext, __sub_strides}, __offset};
    }
  }
}

// [mdspan.sub.map.right]
template <class _LayoutMapping, class _SubExtents, class... _Slices>
_CCCL_API constexpr bool __can_layout_right()
{
  using _Extents                         = typename _LayoutMapping::extents_type;
  [[maybe_unused]] constexpr auto __rank = _Extents::rank();
  constexpr auto __sub_rank              = _SubExtents::rank();
  if constexpr (__sub_rank == 0)
  { // [mdspan.sub.map.right-1.2]
    // submdspan_mapping_result{layout_right::mapping(sub_ext), offset}, if SubExtents::rank() == 0 is true;
    return true;
  }
  // [mdspan.sub.map.right-1.3.2]
  // for k equal to rank_ - SubExtents::rank(), SliceSpecifiers...[k] is a unit-stride slice type;
  else if constexpr (::cuda::std::__is_unit_stride_slice<_LayoutMapping,
                                                         __type_index_c<__rank - __sub_rank, _Slices...>>())
  { // [mdspan.sub.map.right-1.3.1]
    // for each k in the range [rank_ - SubExtents::rank() + 1, rank_), SliceSpecifiers...[k] denotes
    // full_extent_t;
    return __all_slices_are_full_extent_v<__rank - __sub_rank + 1, make_index_sequence<__sub_rank - 1>, _Slices...>;
  }
  else
  {
    return false;
  }
}

_CCCL_TEMPLATE(class _Extents, class... _Slices)
_CCCL_REQUIRES(__matching_number_of_slices<_Extents, _Slices...>)
[[nodiscard]] _CCCL_API constexpr auto
__submdspan_mapping_impl(const typename layout_right::mapping<_Extents>& __mapping, _Slices... __slices)
{
  if constexpr (_Extents::rank() == 0)
  { // [mdspan.sub.map.right-1.1]
    // submdspan_mapping_result{*this, 0}, if Extents::rank() == 0 is true;
    return submdspan_mapping_result{__mapping, 0};
  }
  else
  {
    using _SubExtents    = __get_subextents_t<_Extents, _Slices...>;
    const auto __sub_ext = ::cuda::std::submdspan_extents(__mapping.extents(), __slices...);
    const auto __offset  = ::cuda::std::__submdspan_offset(__mapping, __slices...);
    if constexpr (::cuda::std::__can_layout_right<typename layout_right::mapping<_Extents>, _SubExtents, _Slices...>())
    { // [mdspan.sub.map.right-1.2]
      // [mdspan.sub.map.right-1.3]
      // otherwise, submdspan_mapping_result{layout_right::mapping(sub_ext), offset}
      using __sub_mapping_t = layout_right::template mapping<_SubExtents>;
      return submdspan_mapping_result<__sub_mapping_t>{__sub_mapping_t{__sub_ext}, __offset};
    }
    // [mdspan.sub.map.right-1.4]
    // TODO: Implement padded layouts
    else
    { // [mdspan.sub.map.right-1.5]
      // otherwise, submdspan_mapping_result{layout_stride::mapping(sub_ext, sub_strides), offset
      using __sub_mapping_t    = layout_stride::template mapping<_SubExtents>;
      const auto __sub_strides = ::cuda::std::__submdspan_strides(__mapping, __slices...);
      return submdspan_mapping_result<__sub_mapping_t>{__sub_mapping_t{__sub_ext, __sub_strides}, __offset};
    }
  }
}

_CCCL_TEMPLATE(class _Extents, class... _Slices)
_CCCL_REQUIRES(__matching_number_of_slices<_Extents, _Slices...>)
[[nodiscard]] _CCCL_API constexpr auto
__submdspan_mapping_impl(const typename layout_stride::mapping<_Extents>& __mapping, _Slices... __slices)
{
  if constexpr (_Extents::rank() == 0)
  { // [mdspan.sub.map.stride-1.1]
    // submdspan_mapping_result{*this, 0}, if Extents::rank() == 0 is true;
    return submdspan_mapping_result{__mapping, 0};
  }
  else
  { // [mdspan.sub.map.stride-1.2]
    // otherwise, submdspan_mapping_result{layout_stride::mapping(sub_ext, sub_strides), offset}
    using _SubExtents        = __get_subextents_t<_Extents, _Slices...>;
    using __sub_mapping_t    = layout_stride::template mapping<_SubExtents>;
    const auto __sub_ext     = ::cuda::std::submdspan_extents(__mapping.extents(), __slices...);
    const auto __offset      = ::cuda::std::__submdspan_offset(__mapping, __slices...);
    const auto __sub_strides = ::cuda::std::__submdspan_strides(__mapping, __slices...);
    return submdspan_mapping_result<__sub_mapping_t>{__sub_mapping_t{__sub_ext, __sub_strides}, __offset};
  }
}

_CCCL_TEMPLATE(class _LayoutMapping, class... _Slices)
_CCCL_REQUIRES(__matching_number_of_slices<typename _LayoutMapping::extents_type, _Slices...>)
[[nodiscard]] _CCCL_API constexpr auto submdspan_mapping(const _LayoutMapping& __mapping, _Slices... __slices)
{
  return ::cuda::std::__submdspan_mapping_impl(__mapping, __slices...);
}

// [mdspan.sub.sub]
template <class _LayoutMapping, class... _Slices>
_CCCL_CONCEPT __can_submdspan_mapping =
  _CCCL_REQUIRES_EXPR((_LayoutMapping, variadic _Slices), const _LayoutMapping& __mapping, _Slices... __slices)(
    (::cuda::std::submdspan_mapping(__mapping, __slices...)));

_CCCL_TEMPLATE(class _Tp, class _Extents, class _Layout, class _Accessor, class... _Slices)
_CCCL_REQUIRES(__matching_number_of_slices<_Extents, _Slices...> _CCCL_AND
                 __can_submdspan_mapping<typename _Layout::template mapping<_Extents>, _Slices...>)
[[nodiscard]] _CCCL_API constexpr auto
submdspan(const mdspan<_Tp, _Extents, _Layout, _Accessor>& __src, _Slices... __slices)
{
  auto __sub_map_result = ::cuda::std::submdspan_mapping(__src.mapping(), __slices...);
  return mdspan(__src.accessor().offset(__src.data_handle(), __sub_map_result.offset),
                __sub_map_result.mapping,
                typename _Accessor::offset_policy(__src.accessor()));
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___MDSPAN_SUBMDSPAN_MAPPING_H
