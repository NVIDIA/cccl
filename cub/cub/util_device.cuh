// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2020, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

//! \file
//! Properties of a given CUDA device and the corresponding PTX bundle.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/bulk_copy.cuh>
#include <cub/detail/chained_policy.cuh>
#include <cub/detail/current_device.cuh>
#include <cub/detail/detect_cuda_runtime.cuh>
#include <cub/detail/device_count.cuh>
#include <cub/detail/has_uva.cuh>
#include <cub/detail/max_sm_occupancy.cuh>
#include <cub/detail/per_device_attribute_cache.cuh>
#include <cub/detail/policy_wrapper.cuh>
#include <cub/detail/ptx_version.cuh>
#include <cub/detail/sm_version.cuh>
#include <cub/detail/sync_stream.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_macro.cuh> // suppresses kernel visibility warnings
#include <cub/util_namespace.cuh>

#include <cuda/__cmath/round_up.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/type_identity.h>

// for backward compatibility
#include <cub/util_policy_wrapper_t.cuh> // IWYU pragma: export
#include <cub/util_temporary_storage.cuh> // IWYU pragma: export

#include <cuda/__device/compute_capability.h>
#include <cuda/__memory/is_valid_alignment.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cassert>

#include <nv/target>

#if _CCCL_HAS_CONCEPTS()
#  include <cuda/std/__concepts/regular.h>
#  include <cuda/std/__concepts/same_as.h>
#endif // _CCCL_HAS_CONCEPTS()

CUB_NAMESPACE_BEGIN

namespace detail
{
#if _CCCL_HAS_CONCEPTS()
// TODO(bgruber): should we either drop the Policy template argument or rename it to policy_selector_for?
template <typename T, typename Policy>
concept policy_selector = requires(T pol_sel, ::cuda::compute_capability cc) {
  requires ::cuda::std::regular<Policy>;
  { pol_sel(cc) } -> _CCCL_CONCEPT_VSTD::same_as<Policy>;
  // we cannot reliably check whether pol_sel(cc) is a constant expression, since it sometimes depends on the data
  // member values whether it can be constant evaluated (e.g., a default constructed reduce::policy_selector will lead
  // to a division by zero when evaluated)
};
#endif // _CCCL_HAS_CONCEPTS()
} // namespace detail

CUB_NAMESPACE_END
