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
//! Order a batch in the application, choose a device at submission and measure
//! kernel times for the next batch. Only ordinary read and write accesses are used.

#include <cuda/stream>

#include <cuda/experimental/stf.cuh>

#include <array>
#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "device_auto.cuh"

using namespace cuda::experimental::stf;

namespace
{
// For this small example compare every pair, preserving the original order
// on a shared handle if either task writes. Data symbols need not be unique.
bool conflict(const task& before, const task& after)
{
  for (const auto& a : before.get_task_deps())
  {
    for (const auto& b : after.get_task_deps())
    {
      if (a.get_data() == b.get_data()
          && (a.get_access_mode() != access_mode::read || b.get_access_mode() != access_mode::read))
      {
        return true;
      }
    }
  }
  return false;
}

template <class Tasks>
std::vector<size_t> random_order(const Tasks& tasks, std::mt19937& rng)
{
  std::vector<size_t> ready;
  std::vector<size_t> pending(tasks.size());
  std::vector<std::vector<size_t>> successors(tasks.size());
  for (size_t i = 0; i < tasks.size(); ++i)
  {
    for (size_t j = 0; j < i; ++j)
    {
      if (conflict(tasks[j], tasks[i]))
      {
        successors[j].push_back(i);
        ++pending[i];
      }
    }
    if (pending[i] == 0)
    {
      ready.push_back(i);
    }
  }

  // Randomize only the ready set. A priority queue could use critical path
  // estimates here instead. The resulting permutation can also be saved for replay.
  std::vector<size_t> order;
  while (!ready.empty())
  {
    const size_t index = std::uniform_int_distribution<size_t>(0, ready.size() - 1)(rng);
    const size_t i     = ready[index];
    ready[index]       = ready.back();
    ready.pop_back();
    order.push_back(i);
    for (const auto next : successors[i])
    {
      if (--pending[next] == 0)
      {
        ready.push_back(next);
      }
    }
  }
  return order;
}

__global__ void increment(const int* in, int* out)
{
  *out = *in + 1;
}

struct sample
{
  std::string name;
  cuda::timed_event start;
  cuda::timed_event stop;
};

void run_batch(example::task_costs& costs, std::mt19937& rng)
{
  int a = 10, b = 20, x = 0, y = 0, z = 0;
  stream_ctx ctx;
  auto in_a   = ctx.logical_data(&a, 1);
  auto in_b   = ctx.logical_data(&b, 1);
  auto tmp_x  = ctx.logical_data(&x, 1);
  auto tmp_y  = ctx.logical_data(&y, 1);
  auto result = ctx.logical_data(&z, 1);

  // Two resources can share a name. The order depends on their identities.
  tmp_x.set_symbol("temporary");
  tmp_y.set_symbol("temporary");

  // Building a task only records its arguments. The selector sees the symbol
  // and dependencies when the application submits the task with operator->*.
  const auto where = example::device_auto(costs);
  std::array tasks{ctx.task(where, in_a.read(), tmp_x.write()).set_symbol("make x"),
                   ctx.task(where, in_b.read(), tmp_y.write()).set_symbol("make y"),
                   ctx.task(where, tmp_x.read(), result.write()).set_symbol("consume x"),
                   ctx.task(where, tmp_y.read(), tmp_x.write()).set_symbol("overwrite x")};

  EXPECT(!conflict(tasks[0], tasks[1]));
  EXPECT(conflict(tasks[0], tasks[2]));
  EXPECT(conflict(tasks[2], tasks[3]));

  std::vector<sample> samples;
  samples.reserve(tasks.size());
  for (const auto i : random_order(tasks, rng))
  {
    auto& t = tasks[i];
    t->*[&](cudaStream_t stream, auto in, auto out) {
      const cuda::stream_ref s(stream);
      auto start = s.record_timed_event();
      increment<<<1, 1, 0, stream>>>(in.data_handle(), out.data_handle());
      auto stop = s.record_timed_event();
      samples.push_back({t.get_symbol(), std::move(start), std::move(stop)});
    };
  }

  // Read the events after the batch completes, without a wait after each kernel.
  ctx.finalize();
  EXPECT(x == 22);
  EXPECT(y == 21);
  EXPECT(z == 12);
  EXPECT(samples.size() == tasks.size());
  for (const auto& s : samples)
  {
    costs[s.name] = static_cast<double>((s.stop - s.start).count());
  }
}
} // namespace

int main()
{
  std::mt19937 rng(42);
  example::task_costs costs;
  run_batch(costs, rng);
  run_batch(costs, rng);
}
