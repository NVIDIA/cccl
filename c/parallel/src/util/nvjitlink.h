//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cccl/c/types.h>
#include <nvrtc/nvjitlink_helper.h>
#include <util/errors.h>

// Only the final-link caller knows whether the host will query any variables.
// Probe the loaded linker, which can be older than the headers used at build time.
[[nodiscard]] inline nvJitLinkHandle
nvjitlink_create(uint32_t count, const char** options, cccl_host_variable_access_t host_variable_access)
{
  const bool prune = host_variable_access == CCCL_HOST_VARIABLE_ACCESS_NONE;
  std::vector<const char*> requested;
  requested.reserve(count + 1);
  if (prune)
  {
    requested.push_back("-optimize-unused-variables");
  }
  requested.insert(requested.end(), options, options + count);

  // Some CUDA 12 linkers crash in Destroy if an option is rejected after
  // parsing -lto. Keep it last so failed handles can be released before retry.
  const auto lto = std::find(requested.begin(), requested.end(), std::string_view{"-lto"});
  if (lto != requested.end())
  {
    std::rotate(lto, lto + 1, requested.end());
  }

  nvJitLinkHandle handle{};
  const auto create = [&](uint32_t n, const char** opts) {
    const auto result = nvJitLinkCreate(&handle, n, opts);
    if (result != NVJITLINK_SUCCESS && handle)
    {
      check(nvJitLinkDestroy(&handle));
    }
    return result;
  };

  auto result = create(count + prune, requested.data());
  if (prune && result == NVJITLINK_ERROR_UNRECOGNIZED_OPTION)
  {
    // Drop only the optional flag. An invalid required option still fails.
    result = create(count, requested.data() + 1);
  }
  check(result);
  return handle;
}

// Links LTO-IR blobs via nvJitLink → returns SASS cubin (PTX fallback if SASS unavailable).
// Caller owns the returned buffer.
[[nodiscard]] inline std::pair<std::unique_ptr<char[]>, size_t> nvjitlink_link(
  const void** blobs,
  const size_t* sizes,
  size_t num,
  int cc_major,
  int cc_minor,
  cccl_host_variable_access_t host_variable_access = CCCL_HOST_VARIABLE_ACCESS_ALL)
{
  const std::string arch = std::format("-arch=sm_{}{}", cc_major, cc_minor);
  const char* lopts[]    = {"-lto", arch.c_str()};

  nvJitLinkHandle h = nvjitlink_create(2, lopts, host_variable_access);

  auto cleanup = [&]() {
    if (h)
    {
      nvJitLinkDestroy(&h);
      h = nullptr;
    }
  };

  try
  {
    for (size_t i = 0; i < num; ++i)
    {
      if (blobs[i] && sizes[i] > 0)
      {
        check(nvJitLinkAddData(h, NVJITLINK_INPUT_ANY, blobs[i], sizes[i], "serialization_input"));
      }
    }

    auto rc = nvJitLinkComplete(h);

    size_t log_size = 0;
    check(nvJitLinkGetErrorLogSize(h, &log_size));
    if (log_size > 1)
    {
      auto log = std::make_unique<char[]>(log_size);
      check(nvJitLinkGetErrorLog(h, log.get()));
      fprintf(stderr, "%s\n", log.get());
    }
    check(rc);

    size_t cubin_size = 0;
    bool use_ptx      = (nvJitLinkGetLinkedCubinSize(h, &cubin_size) != NVJITLINK_SUCCESS);
    if (use_ptx)
    {
      check(nvJitLinkGetLinkedPtxSize(h, &cubin_size));
    }
    auto cubin = std::make_unique<char[]>(cubin_size);
    if (use_ptx)
    {
      check(nvJitLinkGetLinkedPtx(h, cubin.get()));
    }
    else
    {
      check(nvJitLinkGetLinkedCubin(h, cubin.get()));
    }

    cleanup();
    return {std::move(cubin), cubin_size};
  }
  catch (...)
  {
    cleanup();
    throw;
  }
}
