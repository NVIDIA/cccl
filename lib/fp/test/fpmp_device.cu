// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Usage test of a device archive of <cuda/fpmp>.
//
//  The program is compiled with CCCL_FPMP_LIB=1 and linked with one device
//  archive, the way a user does it: the kernel and the host code below call
//  the entry points of that archive. It checks a few results that need the
//  extended precision, in the kernel and in host code; the unit tests of
//  <cuda/fpmp> cover the arithmetic itself.
//
//  Exit code 77 tells CTest that the test was skipped: there is no device. A
//  device that cannot run code of the architectures of this build fails the
//  test.
//
//===----------------------------------------------------------------------===//

#include <cuda/fpmp>

#include <cmath>
#include <cstdio>

#if CCCL_FPMP_LIB != 1
#  error "This test is compiled with CCCL_FPMP_LIB=1."
#endif

static constexpr int skipped = 77;

// x^2 + x - 6 for x = 2 + 2^-70 is 2^-68 + 2^-70 + 2^-140: a double sees zero,
// fp64mp2 keeps the first two terms.
__host__ __device__ double polynomial(const cuda::fp64mp2& x)
{
  return static_cast<double>(x * x + x - cuda::fp64mp2(6.0));
}

// sqrt(x)^2 - x: zero to the precision of fp64mp2.
__host__ __device__ double sqrt_residual(const cuda::fp64mp2& x)
{
  const cuda::fp64mp2 r = sqrt(x);
  return static_cast<double>(r * r - x);
}

__global__ void kernel(const cuda::fp64mp2* x, cuda::fp32mp2* sum, double* out)
{
  out[0] = polynomial(*x);
  out[1] = sqrt_residual(*x);
  atomicAdd(sum, cuda::fp32mp2(0x1p-40));
  out[2] = static_cast<double>(*sum - cuda::fp32mp2(1.0));
}

static bool check(const char* where, double poly, double residual)
{
  const bool passed = poly == 0x1.4p-68 && std::fabs(residual) < 0x1p-95;
  std::printf("%-6s polynomial %a, sqrt residual %a: %s\n", where, poly, residual, passed ? "ok" : "FAILED");
  return passed;
}

int main()
{
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
  {
    std::printf("skipped: no CUDA device\n");
    return skipped;
  }

  cuda::fp64mp2* x   = nullptr;
  cuda::fp32mp2* sum = nullptr;
  double* out        = nullptr;
  if (cudaMallocManaged(&x, sizeof(*x)) != cudaSuccess || cudaMallocManaged(&sum, sizeof(*sum)) != cudaSuccess
      || cudaMallocManaged(&out, 3 * sizeof(*out)) != cudaSuccess)
  {
    std::printf("FAILED: cudaMallocManaged: %s\n", cudaGetErrorString(cudaGetLastError()));
    return 1;
  }
  *x   = cuda::fp64mp2(2.0) + cuda::fp64mp2(0x1p-70);
  *sum = cuda::fp32mp2(1.0);

  kernel<<<1, 1>>>(x, sum, out);
  cudaError_t status = cudaGetLastError();
  if (status == cudaSuccess)
  {
    status = cudaDeviceSynchronize();
  }
  if (status != cudaSuccess)
  {
    cudaDeviceProp device{};
    cudaGetDeviceProperties(&device, 0);
    std::printf("FAILED: %s. Device 0 is sm_%d%d; it must run code of the CMAKE_CUDA_ARCHITECTURES of this build.\n",
                cudaGetErrorString(status),
                device.major,
                device.minor);
    return 1;
  }

  bool passed = check("device", out[0], out[1]);
  passed      = check("host", polynomial(*x), sqrt_residual(*x)) && passed;

  const bool atomic_passed = out[2] == 0x1p-40;
  std::printf("device atomicAdd of fp32mp2 %a: %s\n", out[2], atomic_passed ? "ok" : "FAILED");
  return passed && atomic_passed ? 0 : 1;
}
