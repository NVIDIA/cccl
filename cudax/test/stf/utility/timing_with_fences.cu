//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/stf.cuh>

#include <string>

using namespace cuda::experimental::stf;

static __global__ void cuda_sleep_kernel(long long int clock_cnt)
{
  const long long int start_clock = clock64();
  long long int clock_offset      = 0;
  while (clock_offset < clock_cnt)
  {
    clock_offset = clock64() - start_clock;
  }
}

void cuda_sleep(double ms, cudaStream_t stream)
{
  int device;
  cuda_safe_call(cudaGetDevice(&device));

  // cudaDevAttrClockRate: Peak clock frequency in kilohertz;
  int clock_rate;
  cuda_safe_call(cudaDeviceGetAttribute(&clock_rate, cudaDevAttrClockRate, device));

  const long long int clock_cnt = (long long int) (ms * clock_rate);
  cuda_sleep_kernel<<<1, 1, 0, stream>>>(clock_cnt);
}

template <typename Ctx_t>
void run(int NTASKS, int ms)
{
  Ctx_t ctx;

  int dummy[1];
  auto handle = ctx.logical_data(dummy);

  cudaEvent_t start;
  cudaEvent_t stop;
  cuda_safe_call(cudaEventCreate(&start));
  cuda_safe_call(cudaEventCreate(&stop));

  // warm-up
  ctx.task(handle.rw())->*[ms](cudaStream_t stream, auto) {
    cuda_sleep(ms, stream);
  };

  cuda_safe_call(cudaEventRecord(start, ctx.fence()));

  for (int iter = 0; iter < NTASKS; iter++)
  {
    ctx.task(handle.rw())->*[ms](cudaStream_t stream, auto) {
      cuda_sleep(ms, stream);
    };
  }

  cuda_safe_call(cudaEventRecord(stop, ctx.fence()));

  ctx.finalize();

  [[maybe_unused]] float elapsed;
  // finalize() does not wait for work recorded in a stream returned by fence().
  cuda_safe_call(cudaEventSynchronize(stop));
  cuda_safe_call(cudaEventElapsedTime(&elapsed, start, stop));

  [[maybe_unused]] const float expected = 1.0f * static_cast<float>(NTASKS) * static_cast<float>(ms);

  /* We cannot really expect this measurement to be accurate because the
   * thread(s) executing the code might be preempted on a system with a high load
   * (as during unit tests). So the best we can expect is that the elapsed time
   * is larger than the sleep time, but event the timer on the GPU is not
   * perfectly accurate so we do not make any strict assumptions about the
   * test, and just keep this test to demonstrate how to use the mechanisms,
   * and ensure they are functional . */
  // EXPECT(elapsed >= expected);
}

int main(int argc, char** argv) // NOLINT(misc-const-correctness)
{
  int NTASKS = 25;
  int ms     = 200;

  if (argc > 1)
  {
    NTASKS = ::std::stoi(argv[1]);
  }

  if (argc > 2)
  {
    ms = ::std::stoi(argv[2]);
  }

  run<context>(NTASKS, ms);
  run<stream_ctx>(NTASKS, ms);
  run<graph_ctx>(NTASKS, ms);
}
