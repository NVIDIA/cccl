//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

//! Filtering token arguments must preserve the submitted indices of real
//! dependencies, including when aliases have been merged.

#include <cuda/experimental/stf.cuh>

using namespace cuda::experimental::stf;

template <class Ctx>
void run()
{
  Ctx ctx;
  auto t    = ctx.token();
  auto u    = ctx.token();
  int x[]   = {1, 2};
  int y[]   = {3, 4, 5};
  auto a    = ctx.logical_data(x, 2);
  auto b    = ctx.logical_data(y, 3);
  int calls = 0;

  ctx.task(t.read(), u.read())->*[&](cudaStream_t) {
    ++calls;
  };
  ctx.task(t.read(), b.read(), u.read(), a.read(), b.read(), t.write())
      ->*[&](cudaStream_t, auto first, auto second, auto alias) {
            EXPECT(first.size() == 3);
            EXPECT(second.size() == 2);
            EXPECT(alias.data_handle() == first.data_handle());
            ++calls;
          };
  ctx.task(t.read(), a.read(), u.rw())->*[&](cudaStream_t, void_interface, auto x_arg, void_interface) {
    EXPECT(x_arg.size() == 2);
    ++calls;
  };
  ctx.finalize();
  EXPECT(calls == 3);
}

template <class Ctx>
void run_host()
{
  Ctx ctx;
  auto token = ctx.token();
  int x[]    = {1, 2};
  int y[]    = {3, 4, 5};
  auto a     = ctx.logical_data(x, 2);
  auto b     = ctx.logical_data(y, 3);
  int calls  = 0;

  ctx.host_launch(token.write())->*[&]() {
    EXPECT(calls % 3 == 0);
    ++calls;
  };
  ctx.host_launch(b.read(), token.rw(), a.read(), b.read())->*[&](auto&& first, auto second, auto alias) {
    EXPECT(calls % 3 == 1);
    EXPECT(first.size() == 3);
    EXPECT(second.size() == 2);
    EXPECT(alias.data_handle() == first.data_handle());
    // Rebinding an argument must not change the views on the next replay.
    first = second;
    ++calls;
  };
  ctx.host_launch(token.rw(), a.read())->*[&](auto... args) {
    // Both signatures match. The full one takes precedence.
    EXPECT(sizeof...(args) == 2);
    EXPECT(calls % 3 == 2);
    ++calls;
  };

  if constexpr (::cuda::std::is_same_v<Ctx, graph_ctx>)
  {
    auto graph = ctx.finalize_as_graph();
    cudaStream_t stream;
    cudaGraphExec_t exec;
    cuda_safe_call(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cuda_safe_call(cudaGraphInstantiate(&exec, *graph, nullptr, nullptr, 0));
    cuda_safe_call(cudaGraphLaunch(exec, stream));
    cuda_safe_call(cudaGraphLaunch(exec, stream));
    ctx.release_resources(stream);
    cuda_safe_call(cudaStreamSynchronize(stream));
    cuda_safe_call(cudaGraphExecDestroy(exec));
    cuda_safe_call(cudaStreamDestroy(stream));
    EXPECT(calls == 6);
  }
  else
  {
    ctx.finalize();
    EXPECT(calls == 3);
  }
}

void run_child_graph()
{
  graph_ctx ctx;
  auto t    = ctx.token();
  int x[]   = {1, 2};
  auto a    = ctx.logical_data(x, 2);
  int calls = 0;
  ctx.task(t.write())->*[&](cudaGraph_t child) {
    cudaGraphNode_t node;
    cuda_safe_call(cudaGraphAddEmptyNode(&node, child, nullptr, 0));
    ++calls;
  };
  ctx.task(a.read(), t.read(), a.read())->*[&](cudaGraph_t child, auto first, auto alias) {
    EXPECT(first.size() == 2);
    EXPECT(alias.data_handle() == first.data_handle());
    cudaGraphNode_t node;
    cuda_safe_call(cudaGraphAddEmptyNode(&node, child, nullptr, 0));
    ++calls;
  };
  ctx.finalize();
  EXPECT(calls == 2);
}

int main()
{
  run<stream_ctx>();
  run<graph_ctx>();
  run_host<stream_ctx>();
  run_host<graph_ctx>();
  run_child_graph();
}
