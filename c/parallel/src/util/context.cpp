//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include "context.h"

#include "errors.h"

scoped_context::scoped_context()
{
  CUcontext context = nullptr;
  check(cuCtxGetCurrent(&context));
  if (context == nullptr)
  {
    check(cuDevicePrimaryCtxRetain(&context, default_device));
    const auto status = cuCtxPushCurrent(context);
    if (status != CUDA_SUCCESS)
    {
      (void) cuDevicePrimaryCtxRelease(default_device);
      check(status);
    }
    pushed = true;
  }
}

CUresult scoped_context::close() noexcept
{
  if (!pushed)
  {
    return CUDA_SUCCESS;
  }
  pushed = false;
  CUcontext context;
  const auto pop     = cuCtxPopCurrent(&context);
  const auto release = cuDevicePrimaryCtxRelease(default_device);
  return pop == CUDA_SUCCESS ? release : pop;
}

scoped_context::~scoped_context()
{
  (void) close();
}
