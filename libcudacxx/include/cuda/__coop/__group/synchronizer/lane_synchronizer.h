//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_SYNCHRONIZER_LANE_SYNCHRONIZER_H
#define _CUDA___COOP___GROUP_SYNCHRONIZER_LANE_SYNCHRONIZER_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/__group/concepts.h>
#  include <cuda/__coop/__group/fwd.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__warp/lane_mask.h>
#  include <cuda/std/__bit/popcount.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

class lane_synchronizer
{
public:
  struct __synchronizer_instance
  {
    using arrival_token _CCCL_NODEBUG = disabled_arrival_token;

    ::cuda::device::lane_mask __lane_mask_;

    [[nodiscard]] _CCCL_DEVICE_API static constexpr bool provides_arrive_wait()
    {
      return false;
    }

    [[nodiscard]] _CCCL_DEVICE_API static constexpr bool provides_specialization()
    {
      return false;
    }

    template <class _Hierarchy>
    _CCCL_DEVICE_API void do_sync(const _Hierarchy&) const
    {
      ::__syncwarp(__lane_mask_.value());
    }

    template <class _Hierarchy>
    _CCCL_DEVICE_API void do_sync_aligned(const _Hierarchy&) const
    {
      ::__syncwarp(__lane_mask_.value());
    }

    template <class _MappingResult, class _Hierarchy>
    _CCCL_DEVICE_API void deinit(const _MappingResult&, const _Hierarchy&)
    {}
  };

  _CCCL_HIDE_FROM_ABI explicit lane_synchronizer() = default;

  template <class _Unit, class _ParentGroup, class _MappingResult>
  [[nodiscard]] _CCCL_DEVICE_API __synchronizer_instance
  make_instance(const _Unit&, const _ParentGroup&, const _MappingResult& __mapping_result) const
  {
    static_assert(::cuda::std::is_same_v<_Unit, thread_level>, "_Unit must be cuda::thread_level");
    static_assert(__group_mapping_result<_MappingResult>);
    if (__mapping_result.is_valid())
    {
      _CCCL_ASSERT(static_cast<::cuda::std::uint32_t>(::cuda::std::popcount(__mapping_result.lane_mask().value()))
                     == __mapping_result.unit_count(),
                   "lane_synchronizer can only synchronize units within the same warp");
    }
    return {__mapping_result.is_valid() ? __mapping_result.lane_mask() : ::cuda::device::lane_mask::none()};
  }
};

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_SYNCHRONIZER_LANE_SYNCHRONIZER_H
