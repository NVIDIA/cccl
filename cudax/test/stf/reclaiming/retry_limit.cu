//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// The sixth allocation may succeed. A sixth refusal must stop acquisition
// without throwing back to a caller that could reuse the locked datum.
#include <cuda/std/__exception/exception_macros.h>

#include <cuda/experimental/__stf/allocators/uncached_allocator.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>

#include <csignal>
#include <cstddef>
#include <cstdlib>
#include <memory>

using namespace cuda::experimental::stf;

namespace
{
volatile std::sig_atomic_t exhausted = 0;

struct refuse : uncached_block_allocator
{
  int attempts    = 0;
  bool allow_last = false;

  void* allocate(backend_ctx_untyped& ctx, const data_place& place, std::ptrdiff_t& size, event_list& prereqs) override
  {
    ++attempts;
    if (attempts == 6 && allow_last)
    {
      return ctx.get_uncached_allocator().allocate(ctx, place, size, prereqs);
    }
    exhausted = attempts == 6;
    size      = -size;
    return nullptr;
  }
};

void check(bool allow_last)
{
  stream_ctx ctx;

  auto x                = ctx.logical_data(shape_of<slice<int>>(1));
  auto allocator        = std::make_shared<refuse>();
  allocator->allow_last = allow_last;
  x.set_allocator(block_allocator_untyped(ctx, allocator));
  _CCCL_TRY
  {
    ctx.task(exec_place::device(0), x.write())->*[&](cudaStream_t, auto) {
      if (!allow_last)
      {
        std::_Exit(EXIT_FAILURE);
      }
    };
  }
  _CCCL_CATCH_ALL
  {
    std::_Exit(EXIT_FAILURE);
  }
  ctx.finalize();
  EXPECT(allocator->attempts == 6);
}
} // namespace

int main()
{
  check(true);
  std::signal(SIGABRT, [](int) {
    std::_Exit(exhausted ? EXIT_SUCCESS : EXIT_FAILURE);
  });
  check(false);
  return EXIT_FAILURE;
}
