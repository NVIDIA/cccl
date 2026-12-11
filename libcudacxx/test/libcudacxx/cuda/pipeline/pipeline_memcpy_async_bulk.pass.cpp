//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: pre-sm-70

// UNSUPPORTED: force-tile
// error: asm statement unsupported in tile mode

// Tests cuda::memcpy_async with a block-scope cuda::pipeline in shared memory and 16-byte aligned copies from global to
// shared memory. On SM90+ those copies use cp.async.bulk (TMA) and complete on the stage barriers of the pipeline.

#include <cuda/pipeline>

#include <cooperative_groups.h>

#include "test_macros.h"

// Suppress warning about pipeline_shared_state in shared memory
TEST_NV_DIAG_SUPPRESS(static_var_with_dynamic_init)

static constexpr int num_threads = 128;
static constexpr int num_stages  = 2;
static constexpr int num_batches = 7;
static constexpr int batch_len   = 4 * num_threads; // each thread owns 16 bytes of a batch
alignas(128) TEST_GLOBAL_VARIABLE int gmem_buffer[num_batches * batch_len];

using pipeline_state = cuda::pipeline_shared_state<cuda::thread_scope_block, num_stages>;

enum class copy_kind
{
  block_group, // one cooperative copy of the whole batch by the thread block
  per_thread, // each producer thread copies its own part of the batch
};

TEST_DEVICE_FUNC void produce(
  cuda::pipeline<cuda::thread_scope_block>& pipe, int* smem, int batch, copy_kind kind, int producer_rank, int producers)
{
  const int* src = gmem_buffer + batch * batch_len;
  pipe.producer_acquire();
  if (kind == copy_kind::block_group)
  {
    const auto fulfillment = cuda::memcpy_async(
      cooperative_groups::this_thread_block(), smem, src, cuda::aligned_size_t<16>(sizeof(int) * batch_len), pipe);
    NV_IF_TARGET(NV_PROVIDES_SM_80, (assert(fulfillment == cuda::async_contract_fulfillment::async);))
    unused(fulfillment);
  }
  else
  {
    const int len    = batch_len / producers;
    const int offset = producer_rank * len;
    const auto fulfillment =
      cuda::memcpy_async(smem + offset, src + offset, cuda::aligned_size_t<16>(sizeof(int) * len), pipe);
    NV_IF_TARGET(NV_PROVIDES_SM_80, (assert(fulfillment == cuda::async_contract_fulfillment::async);))
    unused(fulfillment);
  }
  pipe.producer_commit();
}

TEST_DEVICE_FUNC void consume(cuda::pipeline<cuda::thread_scope_block>& pipe, const int* smem, int batch)
{
  pipe.consumer_wait();
  for (int i = threadIdx.x; i < batch_len; i += blockDim.x)
  {
    assert(smem[i] == batch * batch_len + i);
  }
  pipe.consumer_release();
}

// All threads are producers and consumers
TEST_DEVICE_FUNC __noinline__ void test_unified(copy_kind kind)
{
  alignas(16) __shared__ int smem_buffer[num_stages][batch_len];
#if _CCCL_CUDA_COMPILER(CLANG)
  alignas(pipeline_state) __shared__ char state_data[sizeof(pipeline_state)];
  pipeline_state& state = reinterpret_cast<pipeline_state&>(state_data);
#else // ^^^ _CCCL_CUDA_COMPILER(CLANG) ^^^ / vvv !_CCCL_CUDA_COMPILER(CLANG)
  __shared__ pipeline_state state;
#endif // !_CCCL_CUDA_COMPILER(CLANG)

  auto group = cooperative_groups::this_thread_block();
  auto pipe  = cuda::make_pipeline(group, &state);

  for (int compute = 0, fetch = 0; compute < num_batches; ++compute)
  {
    for (; fetch < num_batches && fetch < compute + num_stages; ++fetch)
    {
      produce(pipe, smem_buffer[fetch % num_stages], fetch, kind, threadIdx.x, blockDim.x);
    }
    consume(pipe, smem_buffer[compute % num_stages], compute);
  }
  pipe.quit();
  group.sync();
}

// The first warp produces, the remaining threads consume
TEST_DEVICE_FUNC __noinline__ void test_partitioned()
{
  alignas(16) __shared__ int smem_buffer[num_stages][batch_len];
#if _CCCL_CUDA_COMPILER(CLANG)
  alignas(pipeline_state) __shared__ char state_data[sizeof(pipeline_state)];
  pipeline_state& state = reinterpret_cast<pipeline_state&>(state_data);
#else // ^^^ _CCCL_CUDA_COMPILER(CLANG) ^^^ / vvv !_CCCL_CUDA_COMPILER(CLANG)
  __shared__ pipeline_state state;
#endif // !_CCCL_CUDA_COMPILER(CLANG)

  auto group             = cooperative_groups::this_thread_block();
  const bool is_producer = threadIdx.x < 32;
  auto pipe =
    cuda::make_pipeline(group, &state, is_producer ? cuda::pipeline_role::producer : cuda::pipeline_role::consumer);

  for (int batch = 0; batch < num_batches; ++batch)
  {
    if (is_producer)
    {
      produce(pipe, smem_buffer[batch % num_stages], batch, copy_kind::per_thread, threadIdx.x, 32);
    }
    else
    {
      consume(pipe, smem_buffer[batch % num_stages], batch);
    }
  }
  pipe.quit();
  group.sync();
}

TEST_DEVICE_FUNC void test()
{
  for (int i = threadIdx.x; i < num_batches * batch_len; i += blockDim.x)
  {
    gmem_buffer[i] = i;
  }
  // Ensure that writes to global memory are visible to others, including those in the async proxy.
  __threadfence();
  __syncthreads();

  test_unified(copy_kind::block_group);
  test_unified(copy_kind::per_thread);
  test_partitioned();
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (cuda_thread_count = num_threads;));
  NV_DISPATCH_TARGET(NV_IS_DEVICE, (test();));
  return 0;
}
