//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/execution.cuh>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iterator>
#include <new> // IWYU pragma: keep (needed for placement new)
#include <thread>

#include "common/checked_receiver.cuh"
#include "testing.cuh"

namespace ex = cuda::experimental::execution;

namespace
{
void spin(int count)
{
  for (std::atomic<int> i{0}; i.load(std::memory_order_relaxed) < count;)
  {
    i.fetch_add(1, std::memory_order_relaxed);
  }
}

void wait_until_equal(const std::atomic<int>& value, int expected)
{
  // Spin before yielding, because a yield adds enough jitter to miss the race window.
  for (int i = 0; value.load() != expected; ++i)
  {
    if (i >= 1000)
    {
      std::this_thread::yield();
    }
  }
}

// Not inlined into the test, because nvcc rejects placement new of an over-aligned type inside a template, and C2H_TEST
// bodies are templates.
ex::run_loop* construct_loop(void* storage)
{
  return ::new (storage) ex::run_loop;
}

C2H_TEST("run_loop can be destroyed as soon as run returns", "[run_loop]")
{
  // Zeroing the storage after destroying the loop exposes a late write from finish(). The race window is only a few
  // nanoseconds wide, so sweep the start of run() across the start of finish(). The time limit only matters on
  // overloaded machines, where each handoff between the threads can take a scheduler time slice.
  constexpr int iterations = 300'000;
  constexpr int sweep      = 32;
  const auto deadline      = std::chrono::steady_clock::now() + std::chrono::seconds{2};

  alignas(ex::run_loop) unsigned char storage[sizeof(ex::run_loop)];
  ex::run_loop* loop = nullptr;
  std::atomic<int> started{0};
  std::atomic<int> finished{0};
  std::atomic<bool> stop{false};

  std::thread finisher{[&] {
    for (int i = 1;; ++i)
    {
      wait_until_equal(started, i);
      if (stop.load())
      {
        return;
      }
      spin(sweep / 2);
      loop->finish();
      finished.store(i);
    }
  }};

  int late_writes = 0;
  int i           = 1;
  for (; i <= iterations && (i == 1 || std::chrono::steady_clock::now() < deadline); ++i)
  {
    loop = construct_loop(storage);
    started.store(i);
    spin(i % sweep);
    loop->run();
    loop->~run_loop();
    std::memset(storage, 0, sizeof(storage));

    wait_until_equal(finished, i);
    late_writes += std::any_of(std::begin(storage), std::end(storage), [](unsigned char byte) {
      return byte != 0;
    });
  }
  stop.store(true);
  started.store(i);
  finisher.join();

  CHECK(late_writes == 0);
}

C2H_TEST("run_loop runs all scheduled work before run returns", "[run_loop]")
{
  ex::run_loop loop;
  auto sched = loop.get_scheduler();

  int count   = 0;
  auto nested = ex::connect(ex::schedule(sched) | ex::then([&]() noexcept {
                              ++count;
                            }),
                            checked_value_receiver<>{});
  auto outer  = ex::connect(ex::schedule(sched) | ex::then([&]() noexcept {
                             ++count;
                             ex::start(nested);
                            }),
                            checked_value_receiver<>{});

  loop.finish();
  loop.finish();
  ex::start(outer);
  loop.run();

  CHECK(count == 2);
}

C2H_TEST("run_loop::run can be called from a task after finish", "[run_loop]")
{
  ex::run_loop loop;
  auto sched = loop.get_scheduler();

  int count = 0;
  auto task = ex::connect(ex::schedule(sched) | ex::then([&]() noexcept {
                            loop.run();
                            ++count;
                          }),
                          checked_value_receiver<>{});

  ex::start(task);
  loop.finish();
  loop.run();

  CHECK(count == 1);
}
} // namespace
