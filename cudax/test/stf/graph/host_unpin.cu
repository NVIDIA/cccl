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
 * @brief Host memory pinned by a graph context is unpinned once the graph has run
 *
 * A logical data built on a host buffer that is not registered gets the buffer
 * pinned. In a graph context the copies are graph nodes, so the buffer stays
 * pinned until the graph has run: the unpinning is a blocking resource of the
 * context. A context that finalizes asynchronously cannot hold one and refuses
 * such a buffer; a buffer the user registered is left alone everywhere.
 */

#include <cuda/experimental/__stf/internal/ctx_resource.cuh>
#include <cuda/experimental/stf.cuh>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace cuda::experimental::stf;

namespace
{
constexpr size_t N = 4096;

template <typename Ctx>
void increment(Ctx& ctx, double* X)
{
  auto lX = ctx.logical_data(make_slice(X, N));
  ctx.parallel_for(lX.shape(), lX.rw())->*[] __device__(size_t i, auto x) {
    x(i) += 1.0;
  };
}

void check(const double* X, double expected)
{
  for (size_t i = 0; i < N; i++)
  {
    EXPECT(X[i] == expected);
  }
}

// blocking finalize: pinned while the graph is pending, unpinned afterwards
void test_blocking_graph_ctx()
{
  const auto X = ::std::make_unique<double[]>(N);
  for (size_t i = 0; i < N; i++)
  {
    X[i] = 1.0;
  }

  for (int iter = 0; iter < 3; iter++)
  {
    EXPECT(!address_is_pinned(X.get()));
    graph_ctx ctx;
    increment(ctx, X.get());
    // the logical data is gone, the graph has not run: still pinned
    EXPECT(address_is_pinned(X.get()));
    ctx.finalize();
    EXPECT(!address_is_pinned(X.get()));
    check(X.get(), 2.0 + iter);
  }
}

// a scalar on the stack, through the scalar interface
void test_blocking_graph_ctx_scalar()
{
  graph_ctx ctx;
  int v = 41;
  {
    auto lv = ctx.logical_data(make_slice(&v, 1));
    ctx.task(lv.rw())->*[](cudaStream_t, auto) {};
  }
  ctx.finalize();
  EXPECT(!address_is_pinned(&v));
}

// asynchronous finalize: an unregistered buffer is refused (an error, not a silent fall back to
// pageable copies), a registered one is accepted and stays registered
void test_caller_stream_graph_ctx()
{
  cudaStream_t stream;
  cuda_safe_call(cudaStreamCreate(&stream));
  const async_resources_handle handle;

  const auto X = ::std::make_unique<double[]>(N);
  for (size_t i = 0; i < N; i++)
  {
    X[i] = 1.0;
  }

  {
    graph_ctx ctx(stream, handle);
    EXPECT(!ctx.allows_blocking_resources());
    bool refused = false;
    try
    {
      static_cast<void>(ctx.logical_data(make_slice(X.get(), N)));
    }
    catch (const ::std::logic_error&)
    {
      refused = true;
    }
    EXPECT(refused);
    EXPECT(!address_is_pinned(X.get()));
    ctx.finalize();
    cuda_safe_call(cudaStreamSynchronize(stream));
  }

  cuda_safe_call(cudaHostRegister(X.get(), N * sizeof(double), cudaHostRegisterPortable));
  {
    graph_ctx ctx(stream, handle);
    increment(ctx, X.get());
    ctx.finalize();
    cuda_safe_call(cudaStreamSynchronize(stream));
    EXPECT(address_is_pinned(X.get()));
    check(X.get(), 2.0);
  }
  cuda_safe_call(cudaHostUnregister(X.get()));
  cuda_safe_call(cudaStreamDestroy(stream));
}

// A blocking resource: records when it is released
class blocking_probe : public ctx_resource
{
public:
  explicit blocking_probe(bool* released)
      : released_(released)
  {}

  bool release_is_blocking() const noexcept override
  {
    return true;
  }

  void release(cudaStream_t) noexcept override
  {
    *released_ = true;
  }

private:
  bool* released_;
};

// a scope of a stackable context does not block: it hands its blocking resources to its parent
void test_stackable_scope()
{
  bool released = false;

  stackable_ctx sctx;
  sctx.push();
  {
    auto& scope_ctx = sctx.get_ctx(sctx.get_head_offset());
    EXPECT(scope_ctx.allows_blocking_resources());
    scope_ctx.add_resource(::std::make_shared<blocking_probe>(&released));
  }
  sctx.pop();
  EXPECT(!released);
  sctx.finalize();
  EXPECT(released);
}

// Nested scopes: each scope is a graph context bound to a stream, so none of them blocks, and each
// one allows blocking resources because an ancestor (the root) can block. A resource added two
// levels down travels through the intermediate scope and is released by the root.
void test_nested_stackable_scopes()
{
  bool inner_released = false;
  bool outer_released = false;

  stackable_ctx sctx;
  sctx.push();
  {
    auto& outer_ctx = sctx.get_ctx(sctx.get_head_offset());
    EXPECT(outer_ctx.allows_blocking_resources());
    outer_ctx.add_resource(::std::make_shared<blocking_probe>(&outer_released));

    sctx.push();
    {
      auto& inner_ctx = sctx.get_ctx(sctx.get_head_offset());
      EXPECT(inner_ctx.allows_blocking_resources());
      inner_ctx.add_resource(::std::make_shared<blocking_probe>(&inner_released));
    }
    sctx.pop();
    // handed to the outer scope, which does not block either
    EXPECT(!inner_released);
  }
  sctx.pop();
  EXPECT(!inner_released);
  EXPECT(!outer_released);

  sctx.finalize();
  EXPECT(inner_released);
  EXPECT(outer_released);
}

// A blocking resource that checks, when released, that the work it waits for has run
class ordered_probe : public ctx_resource
{
public:
  ordered_probe(const ::std::atomic<bool>* work_done, bool* released_after_work)
      : work_done_(work_done)
      , released_after_work_(released_after_work)
  {}

  bool release_is_blocking() const noexcept override
  {
    return true;
  }

  void release(cudaStream_t) noexcept override
  {
    *released_after_work_ = work_done_->load();
  }

private:
  const ::std::atomic<bool>* work_done_;
  bool* released_after_work_;
};

// The root releases a scope's blocking resource only once the scope's graph has run: the graph
// holds a slow host task, and the resource records whether that task was complete at its release.
void test_scope_resource_released_after_graph()
{
  ::std::atomic<bool> work_done{false};
  bool released_after_work = false;

  stackable_ctx sctx;
  auto tok = sctx.token();
  sctx.push();
  {
    sctx.host_launch(tok.rw())->*[&work_done]() {
      ::std::this_thread::sleep_for(::std::chrono::milliseconds(300));
      work_done.store(true);
    };
    sctx.get_ctx(sctx.get_head_offset())
      .add_resource(::std::make_shared<ordered_probe>(&work_done, &released_after_work));
  }
  sctx.pop();
  sctx.finalize();
  EXPECT(work_done.load());
  EXPECT(released_after_work);
}

// The allocator of a scope defers its frees. Host memory is not stream-ordered: a scope that used
// some hands it to its parent as a blocking resource instead of synchronizing at the pop, and the
// root frees it when it finalizes. Device memory is freed behind the launch of the scope.
void test_scope_allocator_host_memory()
{
  constexpr int nscopes = 8;
  double sums[nscopes];

  {
    stackable_ctx sctx;
    for (double& sum_of_scope : sums)
    {
      auto lsum = sctx.logical_data(make_slice(&sum_of_scope, 1));
      sctx.push();
      {
        // scope-local data: its device and host instances come from the allocator of the scope
        auto ltmp = sctx.logical_data_no_export(shape_of<slice<double>>(N));
        sctx.parallel_for(ltmp.shape(), ltmp.write())->*[] __device__(size_t i, auto tmp) {
          tmp(i) = 1.0;
        };
        sctx.host_launch(ltmp.read(), lsum.write())->*[](auto tmp, auto sum) {
          sum(0) = 0.0;
          for (size_t i = 0; i < tmp.size(); i++)
          {
            sum(0) += tmp(i);
          }
        };
      }
      sctx.pop();
    }
    sctx.finalize();
  }

  for (const double sum : sums)
  {
    EXPECT(sum == static_cast<double>(N));
  }
}

// an asynchronous context refuses a blocking resource
void test_async_ctx_refuses_blocking_resource()
{
  cudaStream_t stream;
  cuda_safe_call(cudaStreamCreate(&stream));
  const async_resources_handle handle;
  bool released = false;
  {
    graph_ctx ctx(stream, handle);
    bool refused = false;
    try
    {
      ctx.add_resource(::std::make_shared<blocking_probe>(&released));
    }
    catch (const ::std::logic_error&)
    {
      refused = true;
    }
    EXPECT(refused);
    ctx.finalize();
    cuda_safe_call(cudaStreamSynchronize(stream));
  }
  EXPECT(!released);
  cuda_safe_call(cudaStreamDestroy(stream));
}
// A blocking resource that counts its releases
class counting_probe : public ctx_resource
{
public:
  explicit counting_probe(::std::atomic<int>* released)
      : released_(released)
  {}

  bool release_is_blocking() const noexcept override
  {
    return true;
  }

  void release(cudaStream_t) noexcept override
  {
    ++*released_;
  }

private:
  ::std::atomic<int>* released_;
};

// resources are added from several threads (tasks submitted concurrently, logical data
// destroyed on any thread): none may be lost
void test_concurrent_add_resource()
{
  constexpr int nthreads   = 8;
  constexpr int per_thread = 2000;
  ::std::atomic<int> released{0};

  graph_ctx ctx;
  ::std::vector<::std::thread> threads;
  threads.reserve(nthreads);
  for (int t = 0; t < nthreads; t++)
  {
    threads.emplace_back([&ctx, &released] {
      for (int i = 0; i < per_thread; i++)
      {
        ctx.add_resource(::std::make_shared<counting_probe>(&released));
      }
    });
  }
  for (auto& th : threads)
  {
    th.join();
  }
  ctx.finalize();
  EXPECT(released.load() == nthreads * per_thread);
}

// A blocking resource that adds another one to its context when it is released
class chained_probe : public ctx_resource
{
public:
  chained_probe(graph_ctx* ctx, ::std::atomic<int>* released, int remaining)
      : ctx_(ctx)
      , released_(released)
      , remaining_(remaining)
  {}

  bool release_is_blocking() const noexcept override
  {
    return true;
  }

  void release(cudaStream_t) noexcept override
  {
    ++*released_;
    if (remaining_ > 0)
    {
      ctx_->add_resource(::std::make_shared<chained_probe>(ctx_, released_, remaining_ - 1));
    }
  }

private:
  graph_ctx* ctx_;
  ::std::atomic<int>* released_;
  int remaining_;
};

// Resources added while the context releases its resources are released too, and no release
// runs with the lock of the resources held (adding a resource from a release would deadlock)
void test_add_resource_during_release()
{
  constexpr int chain = 4;
  ::std::atomic<int> released{0};

  graph_ctx ctx;
  ctx.add_resource(::std::make_shared<chained_probe>(&ctx, &released, chain - 1));
  ctx.finalize();
  EXPECT(released.load() == chain);
}
} // namespace

int main()
{
  test_blocking_graph_ctx();
  test_blocking_graph_ctx_scalar();
  test_caller_stream_graph_ctx();
  test_stackable_scope();
  test_nested_stackable_scopes();
  test_scope_resource_released_after_graph();
  test_scope_allocator_host_memory();
  test_async_ctx_refuses_blocking_resource();
  test_concurrent_add_resource();
  test_add_resource_during_release();
}
