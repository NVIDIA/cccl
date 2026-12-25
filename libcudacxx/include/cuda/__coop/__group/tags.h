//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_TAGS_H
#define _CUDA___COOP___GROUP_TAGS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

struct _CCCL_TYPE_VISIBILITY_DEFAULT aligned_t
{
  _CCCL_HIDE_FROM_ABI explicit aligned_t() = default;
};

_CCCL_GLOBAL_CONSTANT aligned_t aligned{};

struct _CCCL_TYPE_VISIBILITY_DEFAULT by_group_rank_t
{
  _CCCL_HIDE_FROM_ABI explicit by_group_rank_t() = default;
};

_CCCL_GLOBAL_CONSTANT by_group_rank_t by_group_rank{};

struct _CCCL_TYPE_VISIBILITY_DEFAULT by_unit_count_t
{
  _CCCL_HIDE_FROM_ABI explicit by_unit_count_t() = default;
};

_CCCL_GLOBAL_CONSTANT by_unit_count_t by_unit_count{};

struct _CCCL_TYPE_VISIBILITY_DEFAULT keep_partial_t
{
  _CCCL_HIDE_FROM_ABI explicit keep_partial_t() = default;
};

_CCCL_GLOBAL_CONSTANT keep_partial_t keep_partial{};

struct _CCCL_TYPE_VISIBILITY_DEFAULT non_exhaustive_t
{
  _CCCL_HIDE_FROM_ABI explicit non_exhaustive_t() = default;
};

_CCCL_DEVICE constexpr non_exhaustive_t non_exhaustive;

struct _CCCL_TYPE_VISIBILITY_DEFAULT parent_group_t
{
  _CCCL_HIDE_FROM_ABI explicit parent_group_t() = default;
};

_CCCL_GLOBAL_CONSTANT parent_group_t parent_group{};

struct __private_tag
{
  _CCCL_HIDE_FROM_ABI explicit __private_tag() = default;
};

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_TAGS_H
