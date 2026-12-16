//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/__stf/graph/graph_ctx.cuh>
#include <cuda/experimental/__stf/internal/slice.cuh>
#include <cuda/experimental/__stf/internal/stf_places_into_stf_core.cuh>
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <cstddef>
#include <iostream>
// #include <cuda/experimental/__stf/graph/interfaces/slice.cuh>

using namespace cuda::experimental::stf;

template <typename T>
__global__ void axpy(int N, T a, const T* x, T* y)
{
  const int tid      = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  const int nthreads = static_cast<int>(gridDim.x * blockDim.x);

  for (int ind = tid; ind < N; ind += nthreads)
  {
    y[ind] += a * x[ind];
  }
}

template <typename T>
__global__ void setup_vectors(int N, T* x, T* y, T* z)
{
  const int tid      = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  const int nthreads = static_cast<int>(gridDim.x * blockDim.x);

  for (int ind = tid; ind < N; ind += nthreads)
  {
    x[ind] = 1.0 * ind;
    y[ind] = (2.0 * ind) - 3.0;
    z[ind] = (7.0 * ind) + 6.0;
  }
}

int main(int argc, char** argv) // NOLINT(misc-const-correctness)
{
  graph_ctx ctx;
  const int N        = 12;
  const double alpha = 2.0;

  double* dX;
  double* dY;
  double* dZ;

  cuda_safe_call(cudaMalloc(reinterpret_cast<void**>(&dX), N * sizeof(double)));
  cuda_safe_call(cudaMalloc(reinterpret_cast<void**>(&dY), N * sizeof(double)));
  cuda_safe_call(cudaMalloc(reinterpret_cast<void**>(&dZ), N * sizeof(double)));

  // Use a kernel to setup values
  setup_vectors<<<16, 16>>>(N, dX, dY, dZ);
  cuda_safe_call(cudaDeviceSynchronize());

  // We here provide device addresses and memory node 1 (which is assumed to
  // be device 0)
  const auto handle_X = ctx.logical_data(make_slice(dX, N), data_place::device(0));
  auto handle_Y       = ctx.logical_data(make_slice(dY, N), data_place::device(0));
  auto handle_Z       = ctx.logical_data(make_slice(dZ, N), data_place::device(0));

  // Y = Y + alpha X
  ctx.task(handle_X.read(), handle_Y.rw())->*[&](cudaStream_t stream, auto sX, auto sY) {
    axpy<<<16, 16, 0, stream>>>(N, alpha, sX.data_handle(), sY.data_handle());
  };

  // Z = Z + alpha X
  ctx.task(handle_X.read(), handle_Z.rw())->*[&](cudaStream_t stream, auto sX, auto sZ) {
    axpy<<<16, 16, 0, stream>>>(N, alpha, sX.data_handle(), sZ.data_handle());
  };

  // Z = Z + alpha Y
  ctx.task(handle_Y.read(), handle_Z.rw())->*[&](cudaStream_t stream, auto sY, auto sZ) {
    axpy<<<16, 16, 0, stream>>>(N, alpha, sY.data_handle(), sZ.data_handle());
  };

  ctx.host_launch(handle_X.read(), handle_Y.read(), handle_Z.read())->*[&](auto hX, auto hY, auto hZ) {
    for (size_t ind = 0; ind < N; ind++)
    {
      // X unchanged
      EXPECT(fabs(hX(ind) - (1.0 * ind)) < 0.00001);
      // Y = Y + alpha X
      EXPECT(fabs(hY(ind) - (-3.0 + (ind * (2.0 + alpha)))) < 0.00001);
      // Z = Z + alpha (X + alpha Y)
      EXPECT(fabs(hZ(ind) - ((6.0 - (3 * alpha)) + (ind * (7.0 + (3 * alpha) + (alpha * alpha))))) < 0.00001);
    }
  };

  ctx.submit();

  if (argc > 1)
  {
    std::cout << "Generating DOT output in " << argv[1] << '\n';
    ctx.print_to_dot(argv[1]);
  }

  ctx.finalize();
}
