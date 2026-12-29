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

#include <cassert>
#include <cstddef>
#include <vector>

#include <cuda.h>

using namespace cuda::experimental::stf;

// Green contexts are only supported since CUDA 12.4
#if _CCCL_CTK_AT_LEAST(12, 4)
__global__ void axpy(double a, slice<const double> x, slice<double> y)
{
  const int tid      = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  const int nthreads = static_cast<int>(gridDim.x * blockDim.x);

  const size_t n = x.extent(0);
  for (int ind = tid; ind < n; ind += nthreads)
  {
    y(ind) += a * x(ind);
  }
}

void debug_info(cudaStream_t stream, CUgreenCtx g_ctx)
{
  // Get the green context associated to that CUDA stream
  CUgreenCtx stream_cugc;
  cuda_safe_call(cuStreamGetGreenCtx(CUstream(stream), &stream_cugc));
  assert(stream_cugc != nullptr);

  CUcontext stream_green_primary;
  CUcontext place_green_primary;

  unsigned long long stream_ctxId;
  unsigned long long place_ctxId;

  // Convert green contexts to primary contexts and get their ID
  cuda_safe_call(cuCtxFromGreenCtx(&stream_green_primary, stream_cugc));
  cuda_safe_call(cuCtxGetId(stream_green_primary, &stream_ctxId));

  cuda_safe_call(cuCtxFromGreenCtx(&place_green_primary, g_ctx));
  cuda_safe_call(cuCtxGetId(place_green_primary, &place_ctxId));

  // Make sure the stream belongs to the same green context as the execution place
  EXPECT(stream_ctxId == place_ctxId);
}
#endif // _CCCL_CTK_AT_LEAST(12, 4)

int main()
{
#if _CCCL_CTK_BELOW(12, 4)
  fprintf(stderr, "Green contexts are not supported by this version of CUDA: skipping test.\n");
  return 0;
#else // ^^^ _CCCL_CTK_BELOW(12, 4) ^^^ / vvv _CCCL_CTK_AT_LEAST(12, 4) vvv
  int ndevs;
  const int num_sms = 8;
  cuda_safe_call(cudaGetDeviceCount(&ndevs));

  stream_ctx ctx;

  const int NITER = 8;
  const int n     = 16 * 1024 * 1024;

  std::vector<double> X(n);
  std::vector<double> Y(n);

  for (int ind = 0; ind < n; ind++)
  {
    X[ind] = 1.0 * ind;
    Y[ind] = (2.0 * ind) - 3.0;
  }

  auto handle_X       = ctx.logical_data(make_slice(X.data(), n));
  const auto handle_Y = ctx.logical_data(make_slice(Y.data(), n));

  std::vector<exec_place> exec_places;

  // The green_context_helper class automates the creation of green context views
  std::vector<green_context_helper> gc(ndevs);
  for (int devid = 0; devid < ndevs; devid++)
  {
    gc[devid] = green_context_helper(num_sms, devid);

    auto& g_ctx    = gc[devid];
    const auto cnt = g_ctx.get_count();
    for (size_t i = 0; i < cnt; i++)
    {
      exec_places.push_back(exec_place::green_ctx(g_ctx.get_view(i)));
    }
  }

  const auto where = make_grid(exec_places);

  for (int iter = 0; iter < NITER; iter++)
  {
    ctx.parallel_for(blocked_partition(), where, handle_X.shape(), handle_X.rw(), handle_Y.read())
        ->*[] __device__(size_t i, auto x, auto y) {
              x(i) += y(i);
            };
  }

  ctx.finalize();
#endif // ^^^ _CCCL_CTK_AT_LEAST(12, 4) ^^^
}
