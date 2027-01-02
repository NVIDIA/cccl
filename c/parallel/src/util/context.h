//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cuda.h>

// Borrow the caller's context, or temporarily use the primary context of device 0.
class scoped_context
{
public:
  scoped_context();
  scoped_context(const scoped_context&)            = delete;
  scoped_context& operator=(const scoped_context&) = delete;
  ~scoped_context();

  CUresult close() noexcept;

private:
  static constexpr CUdevice default_device = 0;
  bool pushed                              = false;
};
