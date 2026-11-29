//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 * @brief Raw allocations served by a context's allocators: context::allocate
 *        and stackable_ctx::allocate
 */

#include <cuda/experimental/stf.cuh>

#include <stdexcept>

using namespace cuda::experimental::stf;

namespace
{
constexpr size_t N = 1024;

// The block is usable once the context's fence stream has caught up
template <typename Ctx>
void check_device_block(Ctx& ctx, void* p)
{
  cuda_safe_call(cudaStreamSynchronize(ctx.fence()));
  char src[N];
  char dst[N];
  for (size_t i = 0; i < N; i++)
  {
    src[i] = static_cast<char>(i);
    dst[i] = 0;
  }
  cuda_safe_call(cudaMemcpy(p, src, N, cudaMemcpyHostToDevice));
  cuda_safe_call(cudaMemcpy(dst, p, N, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < N; i++)
  {
    EXPECT(dst[i] == src[i]);
  }
}

template <typename Ctx>
void test_stream_context()
{
  Ctx ctx;
  for (bool cached : {false, true})
  {
    void* p = ctx.allocate(N, cached);
    EXPECT(p != nullptr);
    check_device_block(ctx, p);
    ctx.deallocate(p, N, cached);

    // an explicit data place: device 0, then the host
    void* d = ctx.allocate(N, cached, data_place::device(0));
    check_device_block(ctx, d);
    ctx.deallocate(d, N, cached, data_place::device(0));

    void* h = ctx.allocate(N, cached, data_place::host());
    EXPECT(h != nullptr);
    cuda_safe_call(cudaStreamSynchronize(ctx.fence()));
    static_cast<char*>(h)[N - 1] = 42;
    ctx.deallocate(h, N, cached, data_place::host());
  }

  // the cached allocator recycles a freed block
  void* a = ctx.allocate(N, true);
  ctx.deallocate(a, N, true);
  void* b = ctx.allocate(N, true);
  EXPECT(b == a);
  ctx.deallocate(b, N, true);

  ctx.finalize();
}

// The graph backend's allocator records allocation nodes: it cannot serve a
// raw allocation, and says so.
void test_graph_context_refuses()
{
  graph_ctx ctx;
  bool refused = false;
  try
  {
    (void) ctx.allocate(N);
  }
  catch (const ::std::invalid_argument&)
  {
    refused = true;
  }
  EXPECT(refused);
  ctx.finalize();
}

void test_stackable()
{
  char X[N];
  for (size_t i = 0; i < N; i++)
  {
    X[i] = 0;
  }

  {
    stackable_ctx sctx;

    // at the root: the root context's allocators
    void* r = sctx.allocate(N);
    EXPECT(r != nullptr);
    sctx.deallocate(r, N);

    auto lX = sctx.logical_data(X);

    sctx.push();
    {
      // A library's temporary: allocated while the scope records (outside the
      // capture), used by the scope's tasks, freed before the graph has run.
      void* scratch = sctx.allocate(N);
      EXPECT(scratch != nullptr);

      sctx.task(lX.write())->*[scratch](cudaStream_t s, auto) {
        cuda_safe_call(cudaMemsetAsync(scratch, 7, N, s));
      };
      sctx.task(lX.rw())->*[scratch](cudaStream_t s, auto x) {
        cuda_safe_call(cudaMemcpyAsync(x.data_handle(), scratch, N, cudaMemcpyDeviceToDevice, s));
      };

      // deferred to the pop by the scope's uncached allocator
      sctx.deallocate(scratch, N);
    }
    sctx.pop();

    sctx.finalize();
  }

  for (size_t i = 0; i < N; i++)
  {
    EXPECT(X[i] == 7);
  }
}
} // namespace

int main()
{
  test_stream_context<stream_ctx>();
  test_stream_context<context>();
  test_graph_context_refuses();
  test_stackable();
}
