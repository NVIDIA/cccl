//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: nvrtc

#include <cuda/std/cassert>
#include <cuda/stream>

#include <nv/target>

#include <atomic>
#include <chrono>
#include <thread>

#include "test_macros.h"

_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG

void CUDART_CB callback(cudaStream_t, cudaError_t, void* flag)
{
  std::chrono::milliseconds sleep_duration{1000};
  std::this_thread::sleep_for(sleep_duration);
  assert(!reinterpret_cast<std::atomic_flag*>(flag)->test_and_set());
}

void test_wait(cuda::stream_ref& ref)
{
#if TEST_HAS_EXCEPTIONS()
  try
  {
    ref.wait();
  }
  catch (...)
  {
    assert(false && "Should not have thrown");
  }
#else
  ref.wait();
#endif // TEST_HAS_EXCEPTIONS()
}

bool test()
{
  cudaStream_t stream;
  assert(cudaStreamCreate(&stream) == cudaSuccess);
  std::atomic_flag flag = ATOMIC_FLAG_INIT;
  assert(cudaStreamAddCallback(stream, callback, &flag, 0) == cudaSuccess);
  cuda::stream_ref ref{stream};
  test_wait(ref);
  assert(flag.test_and_set());
  assert(cudaStreamDestroy(stream) == cudaSuccess);

  return true;
}

int main(int argc, char** argv)
{
  NV_IF_TARGET(NV_IS_HOST, (test();))
  return 0;
}
