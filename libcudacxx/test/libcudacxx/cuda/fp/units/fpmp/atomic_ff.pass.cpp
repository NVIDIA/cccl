// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// UNSUPPORTED: enable-tile
// error: atomic operations are unsupported in tile code
// UNSUPPORTED: nvrtc
// note: the host half of this test allocates and launches through the host-side CUDA API,
// which is not available in NVRTC's device-only translation unit

//===----------------------------------------------------------------------===//
//
//  Unit test: atomicAdd / atomicSub on fp32mp2 (float-float).
//
//  Device-only test (multi-block atomics). Two checks:
//    - Atomicity: every thread does atomicAdd(1.0) then atomicSub(1.0); with
//      correct atomics the shared accumulator cancels back to ~0.
//    - Accuracy: many threads accumulate a small value and the result is compared
//      against the analytic sum within a relative tolerance.
//
//  The grid-wide accumulation is verified on the host after the kernels finish;
//  a host-only build (no CUDA) compiles the device work out.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/fpmp>
#include <cuda/launch>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/span>
#include <cuda/stream>

#include <nv/target>

// Type alias for the multi-precision floating-point type.
using ffloat = cuda::fp32mp2;

#if _CCCL_CUDA_COMPILATION()
// Each thread adds then subtracts 1.0; the accumulator must cancel to ~0.
__global__ void test_atomicity_kernel(unsigned int* idx, ffloat* res)
{
  ffloat val(1.0f);
  atomicAdd(idx, 1u);
  atomicAdd(res, val);
  atomicSub(res, val);
}

__global__ void test_atomicAdd_accuracy_kernel(ffloat* res, float value_to_add)
{
  ffloat val(value_to_add);
  atomicAdd(res, val);
}

__global__ void test_atomicSub_accuracy_kernel(ffloat* res, float value_to_sub)
{
  ffloat val(value_to_sub);
  atomicSub(res, val);
}

constexpr int num_threads = 512;
constexpr int num_blocks  = 4;

void run_atomicity()
{
  const cuda::device_ref device{0};
  const cuda::stream stream{device};

  auto d_idx = cuda::make_device_buffer<unsigned int>(stream, device, 1, cuda::no_init);
  auto d_res = cuda::make_device_buffer<ffloat>(stream, device, 1, cuda::no_init);

  unsigned int h_idx = 0;
  ffloat h_res(0.0f);
  cuda::copy_bytes(stream, cuda::std::span<const unsigned int, 1>{&h_idx, 1}, d_idx);
  cuda::copy_bytes(stream, cuda::std::span<const ffloat, 1>{&h_res, 1}, d_res);

  cuda::launch(stream,
               cuda::make_config(cuda::grid_dims<num_blocks>(), cuda::block_dims<num_threads>()),
               test_atomicity_kernel,
               d_idx.data(),
               d_res.data());

  cuda::copy_bytes(stream, d_idx, cuda::std::span<unsigned int, 1>{&h_idx, 1});
  cuda::copy_bytes(stream, d_res, cuda::std::span<ffloat, 1>{&h_res, 1});
  stream.sync();

  const double result = static_cast<double>(h_res);

  // All threads participated and add/sub cancelled to ~0.
  assert(h_idx == static_cast<unsigned int>(num_threads * num_blocks));
  assert(::cuda::std::fabs(result) < 1e-6);
}

void run_accuracy()
{
  const int total_threads = num_threads * num_blocks;

  const cuda::device_ref device{0};
  const cuda::stream stream{device};
  const auto config = cuda::make_config(cuda::grid_dims<num_blocks>(), cuda::block_dims<num_threads>());

  // Test 1: add a small value from all threads.
  {
    auto d_res = cuda::make_device_buffer<ffloat>(stream, device, 1, cuda::no_init);
    ffloat h_res(0.0f);
    cuda::copy_bytes(stream, cuda::std::span<const ffloat, 1>{&h_res, 1}, d_res);

    const float value_to_add = 0.1f;
    cuda::launch(stream, config, test_atomicAdd_accuracy_kernel, d_res.data(), value_to_add);
    cuda::copy_bytes(stream, d_res, cuda::std::span<ffloat, 1>{&h_res, 1});
    stream.sync();

    const double result    = static_cast<double>(h_res);
    const double expected  = static_cast<double>(value_to_add) * total_threads;
    const double rel_error = ::cuda::std::fabs(result - expected) / expected;
    assert(rel_error <= 1e-5);
  }

  // Test 2: add then subtract the same value (start at 100.0).
  {
    auto d_res = cuda::make_device_buffer<ffloat>(stream, device, 1, cuda::no_init);
    ffloat h_res(100.0f);
    cuda::copy_bytes(stream, cuda::std::span<const ffloat, 1>{&h_res, 1}, d_res);

    const float value = 0.5f;
    cuda::launch(stream, config, test_atomicAdd_accuracy_kernel, d_res.data(), value);
    cuda::launch(stream, config, test_atomicSub_accuracy_kernel, d_res.data(), value);
    cuda::copy_bytes(stream, d_res, cuda::std::span<ffloat, 1>{&h_res, 1});
    stream.sync();

    const double result    = static_cast<double>(h_res);
    const double expected  = 100.0;
    const double rel_error = ::cuda::std::fabs(result - expected) / expected;
    assert(rel_error <= 1e-5);
  }

  // Test 3: subtract a value from all threads (start at 1000.0).
  {
    auto d_res = cuda::make_device_buffer<ffloat>(stream, device, 1, cuda::no_init);
    ffloat h_res(1000.0f);
    cuda::copy_bytes(stream, cuda::std::span<const ffloat, 1>{&h_res, 1}, d_res);

    const float value_to_sub = 0.25f;
    cuda::launch(stream, config, test_atomicSub_accuracy_kernel, d_res.data(), value_to_sub);
    cuda::copy_bytes(stream, d_res, cuda::std::span<ffloat, 1>{&h_res, 1});
    stream.sync();

    const double result    = static_cast<double>(h_res);
    const double expected  = 1000.0 - (static_cast<double>(value_to_sub) * total_threads);
    const double rel_error = ::cuda::std::fabs(result - expected) / expected;
    assert(rel_error <= 1e-5);
  }
}
#endif // _CCCL_CUDA_COMPILATION()

int main(int, char**)
{
#if _CCCL_CUDA_COMPILATION()
  // force_include.h makes this main __host__ __device__ and runs it twice: on the host,
  // then inside a kernel. Only the host run can launch kernels and allocate device memory,
  // so NV_IS_HOST selects the driver of the test, not the code under test -- the atomics
  // themselves run on the GPU.
  //
  // The device buffers come from the default device memory pool, which requires stream-ordered
  // memory pools. Those are not supported on all devices, so the test is skipped without them.
  NV_IF_TARGET(NV_IS_HOST, (if (cuda::device_attributes::memory_pools_supported(cuda::device_ref{0})) {
                 run_atomicity();
                 run_accuracy();
               }))
#endif // _CCCL_CUDA_COMPILATION()
  return 0;
}
