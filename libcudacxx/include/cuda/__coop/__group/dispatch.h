//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_DISPATCH_H
#define _CUDA___COOP___GROUP_DISPATCH_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__cmath/ceil_div.h>
#  include <cuda/__coop/__group/fwd.h>
#  include <cuda/__coop/__group/mapping/mapping_result.h>
#  include <cuda/__coop/__group/tags.h>
#  include <cuda/__coop/__group/traits.h>
#  include <cuda/__type_traits/is_specialization_of.h>
#  include <cuda/std/__bit/integral.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/type_identity.h>
#  include <cuda/std/__utility/forward.h>
#  include <cuda/std/array>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <class _Group,
          class _MappingResult = typename _Group::__mapping_result_type,
          class _Instance      = typename _Group::__synchronizer_instance_type>
using __dispatch_view_t _CCCL_NODEBUG =
  group_view<typename _Group::unit_level, __viewed_group_t<_Group>, _MappingResult, _Instance>;

template <class _MappingResult, ::cuda::std::size_t _Count, ::cuda::std::size_t _Rank>
using __dispatch_mapping_t _CCCL_NODEBUG =
  __mapping_result<__uniform_static_unit_count<_MappingResult::static_group_count(), _Count>,
                   _MappingResult::is_always_exhaustive(),
                   _MappingResult::is_always_contiguous(),
                   _Rank>;

template <::cuda::std::size_t _FirstRank, bool _IsUnique = true, class _Group>
_CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto __specialize_synchronizer(const _Group& __group)
{
  using _Owner           = __viewed_group_t<_Group>;
  using _Instance        = typename _Group::__synchronizer_instance_type;
  const auto& __instance = __group.__synchronizer_instance();

  // A virtual group's rank and size describe a subgroup of the actual participants.
  if constexpr (!_Instance::provides_specialization() || ::cuda::__is_specialization_of_v<_Owner, virtual_group>)
  {
    return __instance;
  }
  else
  {
    // Read the count in the owner's units (e.g. warps for a thread view).
    // If several ranks share that count, the barrier ID stays dynamic.
    using _Mapping         = typename _Owner::__mapping_result_type;
    constexpr auto __count = _Mapping::static_unit_count(_FirstRank);
    constexpr auto __rank  = _IsUnique ? _FirstRank : ::cuda::std::dynamic_extent;
    using _OwnerMapping    = __dispatch_mapping_t<_Mapping, __count, __rank>;

    decltype(auto) __specialized = __instance.specialize(::cuda::std::type_identity<_OwnerMapping>{});
    using _Specialized           = decltype(__specialized);
    static_assert(::cuda::std::is_same_v<typename _Specialized::arrival_token, typename _Instance::arrival_token>,
                  "specialization must preserve the arrival token type");
    static_assert(_Specialized::provides_arrive_wait() == _Instance::provides_arrive_wait(),
                  "specialization must preserve arrive/wait support");
    return __specialized;
  }
}

template <::cuda::std::size_t _Count,
          ::cuda::std::size_t _Rank = ::cuda::std::dynamic_extent,
          class _Group,
          class _Instance>
_CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto __make_dispatch_view(const _Group& __group, const _Instance& __instance)
{
  using _ViewMapping    = __dispatch_mapping_t<typename _Group::__mapping_result_type, _Count, _Rank>;
  const auto& __mapping = __group.__mapping_result();
  return __dispatch_view_t<_Group, _ViewMapping, _Instance>{
    __private_tag{},
    _ViewMapping{__mapping.group_count(),
                 __mapping.group_rank(),
                 __mapping.unit_count(),
                 __mapping.unit_rank(),
                 __mapping.lane_mask()},
    __instance};
}

struct __dispatch_unit_counts_entry
{
  ::cuda::std::size_t __count;
  ::cuda::std::size_t __first_rank;
  bool __is_unique;
};

// Number distinct unit counts in order of first appearance so equal-sized groups dispatch to the same callback.
template <class _MappingResult>
struct __dispatch_unit_counts
{
  ::cuda::std::size_t __size_ = 0;
  __dispatch_unit_counts_entry __entries_[_MappingResult::static_group_count()]{};
  ::cuda::std::uint32_t __indices_[_MappingResult::static_group_count()]{};

  _CCCL_DEVICE_API constexpr __dispatch_unit_counts() noexcept
  {
    for (::cuda::std::size_t __rank = 0; __rank < _MappingResult::static_group_count(); ++__rank)
    {
      const auto __count            = _MappingResult::static_unit_count(__rank);
      ::cuda::std::uint32_t __index = 0;

      while (__index < __size_ && __entries_[__index].__count != __count)
      {
        ++__index;
      }
      if (__index == __size_)
      {
        __entries_[__size_++] = {__count, __rank, true};
      }
      else
      {
        __entries_[__index].__is_unique = false;
      }
      __indices_[__rank] = __index;
    }
  }

  template <unsigned _Bits>
  [[nodiscard]] _CCCL_DEVICE_API constexpr auto __pack_indices() const noexcept
  {
    constexpr auto __per_word = 32 / _Bits;
    constexpr auto __nwords   = ::cuda::ceil_div(_MappingResult::static_group_count(), __per_word);
    ::cuda::std::array<::cuda::std::uint32_t, __nwords> __words{};
    for (::cuda::std::size_t __i = 0; __i < _MappingResult::static_group_count(); ++__i)
    {
      __words[__i / __per_word] |= __indices_[__i] << ((__i % __per_word) * _Bits);
    }
    return __words;
  }
};

template <::cuda::std::size_t _Rank, class _Group, class _Fn>
_CCCL_DEVICE_API decltype(auto) __dispatch_case(by_group_rank_t, const _Group& __group, _Fn&& __fn)
{
  constexpr auto __count = _Group::__mapping_result_type::static_unit_count(_Rank);
  const auto __instance  = ::cuda::__coop::__specialize_synchronizer<_Rank>(__group);
  return ::cuda::std::forward<_Fn>(__fn)(::cuda::__coop::__make_dispatch_view<__count, _Rank>(__group, __instance));
}

template <::cuda::std::size_t _Index, class _Group, class _Fn>
_CCCL_DEVICE_API decltype(auto) __dispatch_case(by_unit_count_t, const _Group& __group, _Fn&& __fn)
{
  constexpr __dispatch_unit_counts<typename _Group::__mapping_result_type> __cases{};
  constexpr auto __entry = __cases.__entries_[_Index];
  const auto __instance = ::cuda::__coop::__specialize_synchronizer<__entry.__first_rank, __entry.__is_unique>(__group);
  return ::cuda::std::forward<_Fn>(__fn)(::cuda::__coop::__make_dispatch_view<__entry.__count>(__group, __instance));
}

template <::cuda::std::size_t _Index, ::cuda::std::size_t _Size>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t
__dispatch_case(const ::cuda::std::array<::cuda::std::uint32_t, _Size>& __words) noexcept
{
  return __words[_Index];
}

// Select the case for the runtime index. The conditional operator
// preserves references and void results, and applies the usual conversions between different result types.
template <::cuda::std::size_t _First, ::cuda::std::size_t _Last, class... _Args>
_CCCL_DEVICE_API decltype(auto) __dispatch_index(::cuda::std::uint32_t __index, _Args&&... __args)
{
  if constexpr (_Last - _First == 1)
  {
    return ::cuda::__coop::__dispatch_case<_First>(::cuda::std::forward<_Args>(__args)...);
  }
  else
  {
    constexpr auto __mid = _First + ((_Last - _First) / 2);
    return __index < __mid
           ? ::cuda::__coop::__dispatch_index<_First, __mid>(__index, ::cuda::std::forward<_Args>(__args)...)
           : ::cuda::__coop::__dispatch_index<__mid, _Last>(__index, ::cuda::std::forward<_Args>(__args)...);
  }
}

template <class _Group, class _Fn>
_CCCL_DEVICE_API decltype(auto) __dispatch(const _Group& __group, by_group_rank_t __policy, _Fn&& __fn)
{
  using _MappingResult         = typename _Group::__mapping_result_type;
  constexpr auto __group_count = _MappingResult::static_group_count();
  constexpr auto __rank        = _MappingResult::static_group_rank();

  if constexpr (__rank != ::cuda::std::dynamic_extent && !_MappingResult::has_uniform_static_unit_count())
  {
    return ::cuda::__coop::__dispatch_case<__rank>(__policy, __group, ::cuda::std::forward<_Fn>(__fn));
  }
  else if constexpr (__rank != ::cuda::std::dynamic_extent || __group_count == 0
                     || __group_count == ::cuda::std::dynamic_extent)
  {
    return ::cuda::std::forward<_Fn>(__fn)(__dispatch_view_t<_Group>{__group});
  }
  else
  {
    return ::cuda::__coop::__dispatch_index<0, __group_count>(
      __group.__mapping_result().group_rank(), __policy, __group, ::cuda::std::forward<_Fn>(__fn));
  }
}

// Pack case indices into immediate words so looking up a rank needs no per-mapping device table.
template <class _MappingResult>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t __unit_count_index(::cuda::std::uint32_t __rank) noexcept
{
  constexpr __dispatch_unit_counts<_MappingResult> __cases{};

  if constexpr (__cases.__size_ == _MappingResult::static_group_count())
  {
    return __rank;
  }
  else
  {
    constexpr auto __bits     = ::cuda::std::bit_ceil<unsigned>(::cuda::std::bit_width(__cases.__size_ - 1));
    constexpr auto __per_word = 32 / __bits;
    constexpr auto __words    = __cases.template __pack_indices<__bits>();
    const auto __word         = ::cuda::__coop::__dispatch_index<0, __words.size()>(__rank / __per_word, __words);
    return (__word >> ((__rank % __per_word) * __bits)) & (~::cuda::std::uint32_t{0} >> (32 - __bits));
  }
}

template <class _Group, class _Fn>
_CCCL_DEVICE_API decltype(auto) __dispatch(const _Group& __group, by_unit_count_t __policy, _Fn&& __fn)
{
  using _MappingResult = typename _Group::__mapping_result_type;

  if constexpr (_MappingResult::has_uniform_static_unit_count())
  {
    return ::cuda::std::forward<_Fn>(__fn)(__dispatch_view_t<_Group>{__group});
  }
  else if constexpr (_MappingResult::static_group_rank() != ::cuda::std::dynamic_extent)
  {
    return ::cuda::__coop::__dispatch(__group, by_group_rank, ::cuda::std::forward<_Fn>(__fn));
  }
  else
  {
    constexpr __dispatch_unit_counts<_MappingResult> __cases{};

    const auto __rank  = __group.__mapping_result().group_rank();
    const auto __index = ::cuda::__coop::__unit_count_index<_MappingResult>(__rank);

    return ::cuda::__coop::__dispatch_index<0, __cases.__size_>(
      __index, __policy, __group, ::cuda::std::forward<_Fn>(__fn));
  }
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_DISPATCH_H
