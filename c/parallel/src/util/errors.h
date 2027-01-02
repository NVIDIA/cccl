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

#include <stdexcept>
#include <string>

#include <cuda.h>
#include <nvrtc.h>

#include <nvrtc/nvjitlink_helper.h>

struct nvrtc_error : std::runtime_error
{
  nvrtcResult result;

  explicit nvrtc_error(nvrtcResult result)
      : std::runtime_error(std::string("NVRTC error: ") + nvrtcGetErrorString(result))
      , result(result)
  {}
};

void check(nvrtcResult result);
void check(CUresult result);
void check(nvJitLinkResult result);
