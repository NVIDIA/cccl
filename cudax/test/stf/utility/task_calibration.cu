//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/stf.cuh>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>

#include <stdlib.h> // NOLINT(modernize-deprecated-headers)

using namespace cuda::experimental::stf;

__global__ void mark(int* result)
{
  *result = 42;
}

// Neither operation has a single stream interval that can be timed now.
// The CSV check below rejects any additional rows.
void test_skipped_samples()
{
  int* result = nullptr;
  cuda_safe_call(cudaMalloc(&result, sizeof(int)));
  {
    stream_ctx ctx;
    auto t = ctx.task(exec_place::repeat(exec_place::current_device(), 2));
    t.set_symbol("grid");
    t->*[=](stream_task<>& active) {
      mark<<<1, 1, 0, active.get_stream(1)>>>(result);
    };
    ctx.finalize();
  }

  cudaStream_t stream;
  cuda_safe_call(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cuda_safe_call(cudaMemsetAsync(result, 0, sizeof(int), stream));
  cuda_safe_call(cudaStreamSynchronize(stream));
  cuda_safe_call(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
  {
    stream_ctx ctx(stream);
    auto t = ctx.task();
    t.set_symbol("captured");
    t->*[=](cudaStream_t s) {
      mark<<<1, 1, 0, s>>>(result);
    };
    ctx.finalize();
  }
  cudaGraph_t graph;
  cuda_safe_call(cudaStreamEndCapture(stream, &graph));
  cudaGraphExec_t executable;
  cuda_safe_call(cudaGraphInstantiate(&executable, graph, 0));
  cuda_safe_call(cudaGraphLaunch(executable, stream));
  cuda_safe_call(cudaStreamSynchronize(stream));
  int host = 0;
  cuda_safe_call(cudaMemcpy(&host, result, sizeof(int), cudaMemcpyDeviceToHost));
  EXPECT(host == 42);
  cuda_safe_call(cudaGraphExecDestroy(executable));
  cuda_safe_call(cudaGraphDestroy(graph));
  cuda_safe_call(cudaStreamDestroy(stream));
  cuda_safe_call(cudaFree(result));
}

int main()
{
  static const auto filename = "task-calibration-" + std::to_string(std::random_device{}()) + ".csv";
#if _CCCL_COMPILER(MSVC)
  EXPECT(_putenv_s("CUDASTF_CALIBRATION_FILE", filename.c_str()) == 0);
#else
  EXPECT(setenv("CUDASTF_CALIBRATION_FILE", filename.c_str(), 1) == 0);
#endif

  // Register before the first task so the statistics singleton writes the file first.
  const auto check_csv = [] {
    std::ifstream file(filename);
    std::string row;
    std::getline(file, row);
    EXPECT(row == "task,size,num_calls,mean,stddev");
    bool typed   = false;
    bool untyped = false;
    while (std::getline(file, row))
    {
      if (row.rfind("typed,2,2,", 0) == 0)
      {
        EXPECT(!typed);
        typed = true;
      }
      else
      {
        EXPECT(row.rfind("untyped,5,1,", 0) == 0);
        EXPECT(!untyped);
        untyped = true;
      }
    }
    EXPECT(typed);
    EXPECT(untyped);
    file.close();
    EXPECT(std::remove(filename.c_str()) == 0);
  };
  EXPECT(std::atexit(check_csv) == 0);

  stream_ctx ctx;
  auto a = ctx.logical_data(shape_of<slice<char>>(2));
  auto b = ctx.logical_data(shape_of<slice<char>>(3));
  for (int i = 0; i < 2; ++i)
  {
    ctx.task(a.write()).set_symbol("typed")->*[](cudaStream_t, auto) {};
  }
  auto t = ctx.task();
  t.set_symbol("untyped");
  t.add_deps(a.read(), b.write());
  t->*[](cudaStream_t) {};
  ctx.finalize();
  test_skipped_samples();
}
