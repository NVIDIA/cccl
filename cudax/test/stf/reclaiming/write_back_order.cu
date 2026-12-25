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
//! @brief A copy to the reference after invalidation must follow a reclaim write-back.

#include <cuda/experimental/__stf/allocators/uncached_allocator.cuh>
#include <cuda/experimental/stf.cuh>

#include <cstdio>
#include <memory>
#include <optional>
#include <set>
#include <vector>
using namespace cuda::experimental::stf;

#if _CCCL_CTK_AT_LEAST(12, 4)
struct refuse_once : uncached_block_allocator
{
  int attempts = 0;
  void* allocate(backend_ctx_untyped& ctx, const data_place& p, std::ptrdiff_t& s, event_list& deps) override
  {
    if (++attempts == 1)
    {
      s = -s;
      return nullptr;
    }
    return ctx.get_uncached_allocator().allocate(ctx, p, s, deps);
  }
};

__global__ void store(int* dst, int value)
{
  *dst = value;
}

__global__ void noop() {}

static std::set<cudaGraphNode_t> copies(cudaGraph_t g, int* dst)
{
  size_t n = 0;
  cuda_safe_call(cudaGraphGetNodes(g, nullptr, &n));
  std::vector<cudaGraphNode_t> nodes(n);
  cuda_safe_call(cudaGraphGetNodes(g, nodes.data(), &n));
  std::set<cudaGraphNode_t> out;
  for (auto node : nodes)
  {
    cudaGraphNodeType t;
    cuda_safe_call(cudaGraphNodeGetType(node, &t));
    if (t != cudaGraphNodeTypeMemcpy)
    {
      continue;
    }
    cudaMemcpy3DParms p{};
    cuda_safe_call(cudaGraphMemcpyNodeGetParams(node, &p));
    if (p.dstPtr.ptr == dst)
    {
      out.insert(node);
    }
  }
  return out;
}

static bool reaches(cudaGraphNode_t a, cudaGraphNode_t b)
{
  std::set<cudaGraphNode_t> seen;
  std::vector<cudaGraphNode_t> work{b};
  while (!work.empty())
  {
    auto node = work.back();
    work.pop_back();
    if (node == a)
    {
      return true;
    }
    if (!seen.insert(node).second)
    {
      continue;
    }
    size_t n = 0;
#  if _CCCL_CTK_AT_LEAST(13, 0)
    cuda_safe_call(cudaGraphNodeGetDependencies(node, nullptr, nullptr, &n));
#  else
    cuda_safe_call(cudaGraphNodeGetDependencies(node, nullptr, &n));
#  endif
    if (!n)
    {
      continue;
    }
    std::vector<cudaGraphNode_t> pred(n);
#  if _CCCL_CTK_AT_LEAST(13, 0)
    std::vector<cudaGraphEdgeData> edges(n);
    cuda_safe_call(cudaGraphNodeGetDependencies(node, pred.data(), edges.data(), &n));
#  else
    cuda_safe_call(cudaGraphNodeGetDependencies(node, pred.data(), &n));
#  endif
    work.insert(work.end(), pred.begin(), pred.end());
  }
  return false;
}
#endif

int main()
{
#if _CCCL_CTK_AT_LEAST(12, 4)
  constexpr int partition_sms = 8;
  int sms;
  cuda_safe_call(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  if (sms < partition_sms)
  {
    std::fprintf(stderr, "Skipping test because the GPU has fewer than %d SMs.\n", partition_sms);
    return 0;
  }

  // The driver may lack green context support even when the toolkit has the API.
  std::optional<green_context_helper> helper;
  try
  {
    helper.emplace(partition_sms, 0);
  }
  catch (const cuda_exception& e)
  {
    std::fprintf(stderr, "Skipping test because green context setup failed. %s\n", e.what());
    return 0;
  }
  if (helper->get_count() == 0)
  {
    std::fprintf(stderr, "Skipping test because no green partition is available.\n");
    return 0;
  }

  const auto green = exec_place::green_ctx(helper->get_view(0), true).affine_data_place();
  const auto gpu   = exec_place::device(0);
  int* ref         = nullptr;
  cuda_safe_call(cudaMalloc(&ref, sizeof(int)));

  {
    graph_ctx ctx;
    auto x       = ctx.logical_data(make_slice(ref, 1), data_place::device(0));
    auto y       = ctx.logical_data(shape_of<slice<int>>(1));
    auto refused = std::make_shared<refuse_once>();
    y.set_allocator(block_allocator_untyped(ctx, refused));
    // Keep a distinct instance allocated across reclaim. A new allocation
    // can inherit the victim slot's events, masking the missing edge.
    ctx.task(gpu, x.write(green))->*[](cudaStream_t s, auto v) {
      store<<<1, 1, 0, s>>>(v.data_handle(), 10);
    };
    ctx.host_launch(x.write())->*[](auto v) {
      v(0) = 11;
    };
    ctx.host_launch(y.write())->*[](auto v) {
      v(0) = 0;
    };
    auto first = copies(ctx.get_graph(), ref);
    EXPECT(refused->attempts == 2);
    EXPECT(first.size() == 1);
    ctx.task(gpu, x.write(green))->*[](cudaStream_t s, auto v) {
      store<<<1, 1, 0, s>>>(v.data_handle(), 20);
    };
    ctx.task(gpu, x.read())->*[](cudaStream_t s, auto) {
      noop<<<1, 1, 0, s>>>();
    };
    auto graph = ctx.finalize_as_graph();
    auto both  = copies(*graph, ref);
    EXPECT(both.size() == 2);
    const auto older   = *first.begin();
    const auto removed = both.erase(older);
    EXPECT(removed == 1);
    EXPECT(reaches(older, *both.begin()));
  }
  cuda_safe_call(cudaFree(ref));
#endif
}
