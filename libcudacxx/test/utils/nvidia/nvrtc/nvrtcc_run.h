//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cstddef>
#include <cstdio>
#include <fstream>
#include <ios>
#include <iterator>
#include <regex>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>

#include "nvrtcc_common.h"

struct ExecutionConfig
{
  RunConfig rc;
  std::vector<std::string> builds;
};

static ExecutionConfig load_execution_config_from_file(const std::string& file)
{
  std::vector<std::string> builds;
  auto config = load_input_file(file);
  std::regex config_regex("^ *- *'(.*gpu)'$");

  fprintf(stderr, "Builds found: \r\n");

  size_t line_begin = 0;
  size_t line_end   = config.find('\n');
  while (line_end != std::string::npos)
  {
    // Match any line with a .gpu file
    // std::regex cannot handle multiline, so we need to make sure that's not included
    std::string line(config.begin() + line_begin, config.begin() + line_end);
    std::smatch match;
    std::regex_match(line, match, config_regex);

    if (match.size())
    {
      builds.emplace_back(match[1].str());
    }

    line_begin = line_end + 1;
    line_end   = config.find('\n', line_begin);
  }

  return {parse_run_config(config), builds};
}

static void load_and_run_gpu_code(const std::string inputFile, const RunConfig& rc)
{
  std::ifstream istr(inputFile, std::ios::binary);
  assert(!!istr);

  std::vector<char> code(std::istreambuf_iterator<char>{istr}, std::istreambuf_iterator<char>{});
  istr.close();

  CUdevice cuDevice;
  CUcontext context;
  CUmodule module;
  CUfunction kernel;

  CUDA_SAFE_CALL(cuInit(0));
  CUDA_SAFE_CALL(cuDeviceGet(&cuDevice, 0));
  CUDA_SAFE_CALL(cuDevicePrimaryCtxRetain(&context, cuDevice));
  CUDA_SAFE_CALL(cuCtxSetCurrent(context));
  CUDA_SAFE_CALL(cuModuleLoadDataEx(&module, code.data(), 0, 0, 0));
  CUDA_SAFE_CALL(cuModuleGetFunction(&kernel, module, "main_kernel"));

  // Like the launch of the nvcc tests, a test that sets cuda_cluster_size runs as one cluster of that many blocks
  CUlaunchAttribute cluster{};
  cluster.id                 = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
  cluster.value.clusterDim.x = static_cast<unsigned int>(rc.clusterSize);
  cluster.value.clusterDim.y = 1;
  cluster.value.clusterDim.z = 1;

  CUlaunchConfig config{};
  config.gridDimX       = static_cast<unsigned int>(rc.clusterSize);
  config.gridDimY       = 1;
  config.gridDimZ       = 1;
  config.blockDimX      = static_cast<unsigned int>(rc.threadCount);
  config.blockDimY      = 1;
  config.blockDimZ      = 1;
  config.sharedMemBytes = static_cast<unsigned int>(rc.shmemSize);
  config.attrs          = &cluster;
  config.numAttrs       = rc.clusterSize > 1 ? 1 : 0;
  CUDA_SAFE_CALL(cuLaunchKernelEx(&config, kernel, nullptr, nullptr));

  CUDA_API_CALL(cudaGetLastError());
  CUDA_API_CALL(cudaDeviceSynchronize());

  CUDA_SAFE_CALL(cuModuleUnload(module));
}
