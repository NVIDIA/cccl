//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef TEST_SUPPORT_TEST_DEVICE_RESOURCE_H
#define TEST_SUPPORT_TEST_DEVICE_RESOURCE_H

#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/memory_resource>

// The default device memory pool requires stream-ordered memory pools, which are not supported on all devices, so
// fall back to managed memory there instead of skipping the test.
inline cuda::mr::any_resource<cuda::mr::device_accessible> get_device_resource(cuda::device_ref device = {0})
{
  if (cuda::device_attributes::memory_pools_supported(device))
  {
    return cuda::device_default_memory_pool(device);
  }
  return cuda::mr::synchronous_resource_adapter<cuda::mr::legacy_managed_memory_resource>{
    cuda::mr::legacy_managed_memory_resource{cudaMemAttachGlobal, device}};
}

#endif // TEST_SUPPORT_TEST_DEVICE_RESOURCE_H
