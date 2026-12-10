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
 * @brief Ensure threads can concurrently create, use and finalize their own contexts
 *
 * The threads do not share any context or logical data, but every context
 * registers itself in process-wide structures (e.g. the sections of the DOT
 * output), which must support this.
 *
 * When OWN_CONTEXTS_WITH_DOT is defined (see own_contexts_dot.cu), the same
 * workload runs with the DOT output enabled.
 */

#include <cuda/experimental/stf.cuh>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <random>
#include <thread>

#if defined(OWN_CONTEXTS_WITH_DOT) && !_CCCL_COMPILER(MSVC)
#  include <unistd.h> // access(), unlink()
#endif // OWN_CONTEXTS_WITH_DOT && !_CCCL_COMPILER(MSVC)

using namespace cuda::experimental::stf;

// Two tasks in a section of a context of type Ctx
template <typename Ctx>
void use_plain_ctx(Ctx ctx)
{
  auto lA  = ctx.logical_data(shape_of<slice<char>>(64));
  auto sec = ctx.dot_section("own");
  ctx.task(lA.write())->*[](cudaStream_t, auto) {};
  ctx.task(lA.rw())->*[](cudaStream_t, auto) {};
  sec.end();
  ctx.finalize();
}

// One task in the root scope of a stackable context, and two in a nested scope
void use_stackable_ctx()
{
  stackable_ctx ctx;
  auto lA  = ctx.logical_data(shape_of<slice<char>>(64));
  auto sec = ctx.dot_section("own");
  ctx.task(lA.write())->*[](cudaStream_t, auto) {};
  ctx.push();
  {
    auto nested_sec = ctx.dot_section("nested");
    ctx.task(lA.rw())->*[](cudaStream_t, auto) {};
    ctx.task(lA.rw())->*[](cudaStream_t, auto) {};
  }
  ctx.pop();
  sec.end();
  ctx.finalize();
}

void worker(int nloops, ::std::atomic<bool>& start)
{
  while (!start.load())
  {
    ::std::this_thread::yield();
  }

  for (int i = 0; i < nloops; i++)
  {
    use_plain_ctx(context{});
    use_plain_ctx(context{graph_ctx()});
    use_stackable_ctx();
  }
}

int main()
{
// TODO (miscco): Make it work for windows
#if defined(OWN_CONTEXTS_WITH_DOT) && !_CCCL_COMPILER(MSVC)
  // The DOT output is enabled or not once and for all in a process
  char filename[64];
  snprintf(filename, 64, "output_%u.dot", ::std::random_device{}());
  setenv("CUDASTF_DOT_FILE", filename, 1);
#endif // OWN_CONTEXTS_WITH_DOT && !_CCCL_COMPILER(MSVC)

  const int nthreads = 8;
  const int nloops   = 40;

  // Abort instead of hanging if the threads do not finish
  ::std::mutex mtx;
  ::std::condition_variable cv;
  bool done = false;
  ::std::thread watchdog([&] {
    ::std::unique_lock lock(mtx);
    if (!cv.wait_for(lock, ::std::chrono::seconds(240), [&] {
          return done;
        }))
    {
      fprintf(stderr, "own_contexts: the threads did not finish in time.\n");
      abort();
    }
  });

  ::std::atomic<bool> start = false;
  ::std::vector<::std::thread> threads;
  threads.reserve(nthreads);
  for (int i = 0; i < nthreads; ++i)
  {
    threads.emplace_back(worker, nloops, ::std::ref(start));
  }
  start = true;

  for (auto& th : threads)
  {
    th.join();
  }

  {
    ::std::scoped_lock lock(mtx);
    done = true;
  }
  cv.notify_one();
  watchdog.join();

#if defined(OWN_CONTEXTS_WITH_DOT) && !_CCCL_COMPILER(MSVC)
  // Call this explicitly for the purpose of the test: the output must have been produced
  reserved::dot::instance().finish();
  EXPECT(access(filename, F_OK) != -1);
  EXPECT(unlink(filename) == 0);
#endif // OWN_CONTEXTS_WITH_DOT && !_CCCL_COMPILER(MSVC)
}
