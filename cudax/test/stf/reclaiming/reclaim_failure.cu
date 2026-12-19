//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// A host exception during reclaim must not escape a partially acquired task.
#include <cuda/std/__exception/exception_macros.h>

#include <cuda/experimental/__stf/allocators/uncached_allocator.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>

#include <csignal>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <memory>
#include <new>

using namespace cuda::experimental::stf;

namespace
{
volatile std::sig_atomic_t injected = 0;

struct fail_reclaim : uncached_block_allocator
{
  bool refuse = false;

  void* allocate(backend_ctx_untyped& ctx, const data_place& place, std::ptrdiff_t& size, event_list& prereqs) override
  {
    if (refuse)
    {
      size = -size;
      return nullptr;
    }
    return ctx.get_uncached_allocator().allocate(ctx, place, size, prereqs);
  }

  void deallocate(backend_ctx_untyped&, const data_place&, event_list&, void*, size_t) override
  {
    // Inject the failure inside reclaim without exhausting host memory.
    injected = 1;
    _CCCL_THROW(std::bad_alloc);
  }
};
} // namespace

int main()
{
#if _CCCL_HAS_EXCEPTIONS()
  stream_ctx ctx;
  int host       = 0;
  const auto gpu = exec_place::device(0);
  auto x         = ctx.logical_data(make_slice(&host, 1));
  auto y         = ctx.logical_data(shape_of<slice<int>>(1));
  auto allocator = std::make_shared<fail_reclaim>();
  x.set_allocator(block_allocator_untyped(ctx, allocator));
  y.set_allocator(block_allocator_untyped(ctx, allocator));
  ctx.task(gpu, x.read())->*[](cudaStream_t, auto) {};

  // An uncaught exception must not pass the test via terminate's default abort.
  std::set_terminate([] {
    std::_Exit(EXIT_FAILURE);
  });
  std::signal(SIGABRT, [](int) {
    std::_Exit(injected ? EXIT_SUCCESS : EXIT_FAILURE);
  });
  allocator->refuse = true;
  ctx.task(gpu, y.write())->*[](cudaStream_t, auto) {};
  std::_Exit(EXIT_FAILURE);
#endif // _CCCL_HAS_EXCEPTIONS()
}
