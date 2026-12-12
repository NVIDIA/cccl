// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <thrust/copy.h>
#include <thrust/scan.h>
#include <thrust/system/tbb/execution_policy.h>

#include <cuda/std/functional>
#include <cuda/std/iterator>

#include <atomic>
#include <chrono>
#include <list>
#include <thread>
#include <vector>

#include <tbb/task_arena.h>
#include <unittest/unittest.h>

// Blocks the calling thread until another thread calls it. Only the TBB implementations call it from other threads, so
// the sequential implementations give up at the deadline.
struct waits_for_another_thread
{
  std::thread::id caller;
  std::chrono::steady_clock::time_point deadline;
  std::atomic<bool>* called_by_another_thread;

  void wait() const
  {
    if (std::this_thread::get_id() != caller)
    {
      *called_by_another_thread = true;
      return;
    }
    while (!*called_by_another_thread && std::chrono::steady_clock::now() < deadline)
    {
      std::this_thread::yield();
    }
  }

  bool operator()(int x) const
  {
    wait();
    return x > 0;
  }

  int operator()(int a, int b) const
  {
    wait();
    return a + b;
  }
};

template <typename Algorithm>
bool called_by_another_thread(Algorithm algorithm)
{
  std::atomic<bool> result{false};
  algorithm(waits_for_another_thread{
    std::this_thread::get_id(), std::chrono::steady_clock::now() + std::chrono::seconds(10), &result});
  return result;
}

TEST_CASE("TBB copy_if and scans with thrust::tbb::par use TBB", "[tbb]")
{
  if (tbb::this_task_arena::max_concurrency() < 2)
  {
    SKIP("Two TBB threads are required");
  }

  constexpr int n = 1 << 16;
  const std::vector<int> input(n, 1);
  std::vector<int> output(n, 0);

  CHECK(called_by_another_thread([&](auto f) {
    CHECK(thrust::copy_if(thrust::tbb::par, input.begin(), input.end(), output.begin(), f) == output.end());
  }));
  CHECK(called_by_another_thread([&](auto f) {
    CHECK(thrust::copy_if(thrust::tbb::par, input.begin(), input.end(), input.begin(), output.begin(), f)
          == output.end());
  }));
  CHECK(called_by_another_thread([&](auto f) {
    thrust::inclusive_scan(thrust::tbb::par, input.begin(), input.end(), output.begin(), f);
    CHECK(output.back() == n);
  }));
  CHECK(called_by_another_thread([&](auto f) {
    thrust::inclusive_scan(thrust::tbb::par, input.begin(), input.end(), output.begin(), 1, f);
    CHECK(output.back() == n + 1);
  }));
  CHECK(called_by_another_thread([&](auto f) {
    thrust::exclusive_scan(thrust::tbb::par, input.begin(), input.end(), output.begin(), 0, f);
    CHECK(output.back() == n - 1);
  }));
}

TEST_CASE("TBB copy_if and scans with thrust::tbb::par accept non-random-access outputs", "[tbb]")
{
  const std::vector<int> input{1, 2, 3};
  std::list<int> output(3);

  thrust::inclusive_scan(thrust::tbb::par, input.begin(), input.end(), output.begin());
  CHECK(output == std::list<int>{1, 3, 6});

  thrust::inclusive_scan(thrust::tbb::par, input.begin(), input.end(), output.begin(), 1, ::cuda::std::plus<int>{});
  CHECK(output == std::list<int>{2, 4, 7});

  thrust::exclusive_scan(thrust::tbb::par, input.begin(), input.end(), output.begin(), 0);
  CHECK(output == std::list<int>{0, 1, 3});

  output.assign(3, 0);
  const auto end = thrust::copy_if(thrust::tbb::par, input.begin(), input.end(), output.begin(), [](int x) {
    return x % 2 == 1;
  });
  CHECK(end == ::cuda::std::next(output.begin(), 2));
  CHECK(output == std::list<int>{1, 3, 0});
}
