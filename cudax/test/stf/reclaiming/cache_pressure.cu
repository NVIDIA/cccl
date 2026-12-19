//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

//! @file
//! @brief A size mismatch in the cache must not strand the only root allocation.

#include <cuda/experimental/__stf/allocators/cached_allocator.cuh>
#include <cuda/experimental/__stf/allocators/uncached_allocator.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>

#include <algorithm>
#include <cstddef>
#include <memory>

using namespace cuda::experimental::stf;

struct one_block : uncached_block_allocator
{
  bool busy    = false;
  int attempts = 0;
  int frees    = 0;
  event_list retired;

  void* allocate(backend_ctx_untyped& ctx, const data_place& p, std::ptrdiff_t& sz, event_list& deps) override
  {
    ++attempts;
    if (busy)
    {
      sz = -sz;
      return nullptr;
    }
    if (frees != 0)
    {
      EXPECT(retired.size() > 0);
      for (const auto& done : retired)
      {
        EXPECT(std::find(deps.begin(), deps.end(), done) != deps.end());
      }
    }
    busy = true;
    return ctx.get_uncached_allocator().allocate(ctx, p, sz, deps);
  }

  void deallocate(backend_ctx_untyped& ctx, const data_place& p, event_list& deps, void* ptr, size_t sz) override
  {
    EXPECT(busy);
    busy = false;
    ++frees;
    ctx.get_uncached_allocator().deallocate(ctx, p, deps, ptr, sz);
    retired = deps;
  }
};

void check(size_t count)
{
  int host[2] = {10, 11};
  stream_ctx ctx;
  const auto gpu = exec_place::device(0);
  auto x         = ctx.logical_data(make_slice(host, 2));
  auto y         = ctx.logical_data(shape_of<slice<int>>(count));
  auto owner     = std::make_shared<one_block>();
  auto root      = block_allocator_untyped(ctx, owner);
  auto cache     = block_allocator_untyped(ctx, std::make_shared<cached_block_allocator>(root));
  x.set_allocator(cache);
  y.set_allocator(cache);

  // The first miss for Y triggers reclaim of X's device replica.
  ctx.task(gpu, x.read())->*[](cudaStream_t, auto) {};
  ctx.task(gpu, y.write())->*[](cudaStream_t, auto) {};
  if (count == 2)
  {
    // Equal sizes hit the cache directly after reclaim.
    EXPECT(owner->frees == 0);
    EXPECT(owner->attempts == 2);
  }
  else
  {
    // Another miss returns the larger block and retries at the root.
    EXPECT(owner->frees == 1);
    EXPECT(owner->attempts == 4);
  }
  ctx.finalize();
  EXPECT(!owner->busy);
}

int main()
{
  check(2);
  check(1);
}
