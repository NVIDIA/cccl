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

#include <cub/detail/bulk_copy.cuh> // IWYU pragma: export
#include <cub/detail/chained_policy.cuh> // IWYU pragma: export
#include <cub/detail/current_device.cuh> // IWYU pragma: export
#include <cub/detail/device_count.cuh> // IWYU pragma: export
#include <cub/detail/has_uva.cuh> // IWYU pragma: export
#include <cub/detail/max_sm_occupancy.cuh> // IWYU pragma: export
#include <cub/detail/per_device_attribute_cache.cuh> // IWYU pragma: export
#include <cub/detail/policy_selector_concept.cuh> // IWYU pragma: export
#include <cub/detail/policy_wrapper.cuh> // IWYU pragma: export
#include <cub/detail/ptx_version.cuh> // IWYU pragma: export
#include <cub/detail/sm_version.cuh> // IWYU pragma: export
#include <cub/detail/sync_stream.cuh> // IWYU pragma: export

// for backward compatibility
#include <cub/util_policy_wrapper_t.cuh> // IWYU pragma: export
#include <cub/util_temporary_storage.cuh> // IWYU pragma: export
