//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_FWD_H
#define _CUDA___COOP___GROUP_FWD_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

// groups

template <class _Level, class _Hierarchy>
class __this_group_base;

template <class _Hierarchy>
class this_thread;

template <class _Hierarchy>
class this_warp;

template <class _Hierarchy>
class this_block;

template <class _Hierarchy>
class this_cluster;

template <class _Hierarchy>
class this_grid;

template <class _Unit, class _ParentGroup, class _MappingResult, class _SynchronizerInstance>
class generic_group;

template <class _Unit, class _ParentGroup, class _MappingResult, class _SynchronizerInstance>
class virtual_group;

template <class _Hierarchy>
class coalesced_group;

template <class _Unit, class _Group, class _MappingResult, class _SynchronizerInstance>
class group_view;

// mappings

template <class _Fn>
class binary_partition;

template <::cuda::std::size_t _StaticUnitCount, bool _KeepPartial = false>
class group_by;

template <class _RangeView>
class group_as;

class identity_mapping;

template <class _Fn>
class labeled_partition;

template <::cuda::std::size_t _StaticUnitCount = ::cuda::std::dynamic_extent>
class take;

// synchronizers

template <class _RangeView>
class barrier_synchronizer;

template <class _RangeView>
class interwarp_synchronizer;

class lane_synchronizer;

class level_synchronizer;

// traits

template <class _Tp>
inline constexpr bool __is_this_group_v = false;
template <class _Hierarchy>
inline constexpr bool __is_this_group_v<this_thread<_Hierarchy>> = true;
template <class _Hierarchy>
inline constexpr bool __is_this_group_v<this_warp<_Hierarchy>> = true;
template <class _Hierarchy>
inline constexpr bool __is_this_group_v<this_block<_Hierarchy>> = true;
template <class _Hierarchy>
inline constexpr bool __is_this_group_v<this_cluster<_Hierarchy>> = true;
template <class _Hierarchy>
inline constexpr bool __is_this_group_v<this_grid<_Hierarchy>> = true;

template <class _Tp>
inline constexpr bool __is_group_mapping_v = false;
template <class _Fn>
inline constexpr bool __is_group_mapping_v<binary_partition<_Fn>> = true;
template <::cuda::std::size_t _StaticUnitCount, bool _KeepPartial>
inline constexpr bool __is_group_mapping_v<group_by<_StaticUnitCount, _KeepPartial>> = true;
template <class _RangeView>
inline constexpr bool __is_group_mapping_v<group_as<_RangeView>> = true;
template <>
inline constexpr bool __is_group_mapping_v<identity_mapping> = true;
template <class _Fn>
inline constexpr bool __is_group_mapping_v<labeled_partition<_Fn>> = true;
template <::cuda::std::size_t _StaticUnitCount>
inline constexpr bool __is_group_mapping_v<take<_StaticUnitCount>> = true;

// tags

struct aligned_t;
struct by_group_rank_t;
struct by_unit_count_t;
struct keep_partial_t;
struct non_exhaustive_t;
struct parent_group_t;
struct __private_tag;

// arrival tokens
struct _CCCL_TYPE_VISIBILITY_DEFAULT disabled_arrival_token;

inline constexpr ::cuda::std::uint32_t __invalid_count_or_rank = 0xffff'ffff;

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_FWD_H
