//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_COOP___GROUP_FWD_CUH
#define _CUDA_EXPERIMENTAL_COOP___GROUP_FWD_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if __has_include(<cooperative_groups.h>) && !defined(_CUDAX_DISABLE_CG_INTEROP)
#  define _CCCL_HAS_COOPERATIVE_GROUPS() 1
#else // ^^^ has cooperative groups ^^^ / vvv no cooperative groups vvv
#  define _CCCL_HAS_COOPERATIVE_GROUPS() 0
#endif // ^^^ no cooperative groups ^^^

#include <cuda/__coop/__group/fwd.h>

#if _CCCL_HAS_COOPERATIVE_GROUPS()
// We don't need to include the whole <cooperative_groups.h> header, we can just forward declare the CG group classes in
// the CG namespace. However, the CG namespace is versioned, so we still need to include the minimal header.
#  include <cooperative_groups/details/info.h>
#endif // _CCCL_HAS_COOPERATIVE_GROUPS()

#include <cuda/std/__cccl/prologue.h>

#ifndef _CCCL_DOXYGEN_INVOKED

namespace cuda::experimental::coop
{
// Import libcu++ cooperative APIs.
using namespace ::cuda::__coop;
} // namespace cuda::experimental::coop

#  if _CCCL_HAS_COOPERATIVE_GROUPS()
_CG_BEGIN_NAMESPACE

class thread_group;
class grid_group;
#    ifdef _CG_HAS_CLUSTER_GROUP
class cluster_group;
#    endif // _CG_HAS_CLUSTER_GROUP
class thread_block;
class coalesced_group;
template <unsigned _Size, typename _ParentT>
class thread_block_tile;

_CG_END_NAMESPACE
#  endif // _CCCL_HAS_COOPERATIVE_GROUPS()

#endif // !_CCCL_DOXYGEN_INVOKED

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_COOP___GROUP_FWD_CUH
