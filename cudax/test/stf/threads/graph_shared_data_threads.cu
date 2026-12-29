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
 *
 * @brief Ensure several threads can submit tasks that share a logical data to one graph_ctx
 *
 * Every thread submits host_launch, parallel_for and captured tasks which all read the same
 * logical data. A task keeps its logical data locked from its start to its end, and the
 * constructs that add their nodes to the graph of the context by hand (host_launch,
 * parallel_for, cuda_kernel) need the mutex of that graph in between: the two must always be
 * taken in the same order, or two threads wait for each other.
 */

#include <cuda/experimental/stf.cuh>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

using namespace cuda::experimental::stf;

namespace
{
constexpr size_t N             = 16;
constexpr int num_threads      = 8;
constexpr int num_iterations   = 50;
constexpr int tasks_per_iter   = 3;
constexpr auto watchdog_period = ::std::chrono::seconds(120);

__global__ void add_kernel(slice<int> mine, slice<const int> shared)
{
  for (size_t i = 0; i < mine.size(); i++)
  {
    mine(i) += shared(i);
  }
}

void submit(graph_ctx ctx, logical_data<slice<int>> lshared)
{
  auto lmine = ctx.logical_data(lshared.shape());

  ctx.parallel_for(lmine.shape(), lmine.write())->*[] __device__(size_t i, auto mine) {
    mine(i) = 0;
  };

  for (int iter = 0; iter < num_iterations; iter++)
  {
    // A host node added to the graph of the context by hand
    ctx.host_launch(lmine.rw(), lshared.read())->*[](auto mine, auto shared) {
      for (size_t i = 0; i < N; i++)
      {
        mine(i) += shared(i);
      }
    };

    // A task captured from a stream
    ctx.task(lmine.rw(), lshared.read())->*[](cudaStream_t s, auto mine, auto shared) {
      add_kernel<<<1, 1, 0, s>>>(mine, shared);
    };

    // A kernel node added to the graph of the context by hand
    ctx.parallel_for(lmine.shape(), lmine.rw(), lshared.read())->*[] __device__(size_t i, auto mine, auto shared) {
      mine(i) += shared(i);
    };
  }

  ctx.host_launch(lmine.read(), lshared.read())->*[](auto mine, auto shared) {
    for (size_t i = 0; i < N; i++)
    {
      EXPECT(shared(i) == static_cast<int>(1 + i));
      EXPECT(mine(i) == tasks_per_iter * num_iterations * shared(i));
    }
  };
}
} // namespace

int main()
{
  // A deadlock between the submitting threads must fail the test, not hang it.
  ::std::mutex watchdog_mutex;
  ::std::condition_variable watchdog_cv;
  bool finished = false;
  ::std::thread watchdog([&] {
    ::std::unique_lock<::std::mutex> lock(watchdog_mutex);
    if (!watchdog_cv.wait_for(lock, watchdog_period, [&] {
          return finished;
        }))
    {
      ::std::fprintf(stderr, "Error: the threads did not submit their tasks in time (deadlock ?)\n");
      ::std::abort();
    }
  });

  int shared[N];
  for (size_t i = 0; i < N; i++)
  {
    shared[i] = static_cast<int>(1 + i);
  }

  {
    graph_ctx ctx;
    const auto lshared = ctx.logical_data(shared);

    ::std::vector<::std::thread> threads;
    threads.reserve(num_threads);
    for (int t = 0; t < num_threads; t++)
    {
      threads.emplace_back(submit, ctx, lshared);
    }

    for (auto& th : threads)
    {
      th.join();
    }

    ctx.finalize();
  }

  {
    const ::std::scoped_lock lock(watchdog_mutex);
    finished = true;
  }
  watchdog_cv.notify_one();
  watchdog.join();
}
