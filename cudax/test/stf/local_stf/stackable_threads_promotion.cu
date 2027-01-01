//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/stf.cuh>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

using namespace cuda::experimental::stf;

constexpr size_t worker_count     = 8;
constexpr size_t items_per_worker = 4;
constexpr size_t item_count       = worker_count * items_per_worker;

// Start together after setting the worker heads. Each head change takes
// the tree lock exclusively and could otherwise serialize the test.
template <class F>
void run_siblings(stackable_ctx& ctx, const ::std::vector<int>& heads, F action)
{
  ::std::atomic<size_t> ready{0};
  ::std::vector<::std::thread> workers;
  workers.reserve(worker_count);
  for (size_t i = 0; i < worker_count; ++i)
  {
    workers.emplace_back([&, i] {
      ctx.set_head_offset(heads[i]);
      ++ready;
      while (ready.load() != worker_count)
      {
        ::std::this_thread::yield();
      }
      for (size_t j = 0; j < items_per_worker; ++j)
      {
        action((i * items_per_worker) + j);
      }
    });
  }
  for (auto& worker : workers)
  {
    worker.join();
  }
}

void test_sibling_imports_and_promotions()
{
  stackable_ctx ctx;
  const int root = ctx.get_head_offset();
  ::std::vector<int> values(item_count, 7);
  ::std::vector<int> previous(item_count, 0);
  ::std::vector<stackable_logical_data<slice<int>>> data;
  ::std::vector<stackable_logical_data<slice<int>>> logs;
  ::std::vector<int> reader_ids;
  for (size_t i = 0; i < item_count; ++i)
  {
    data.push_back(ctx.logical_data(make_slice(&values[i], 1)));
    logs.push_back(ctx.logical_data(make_slice(&previous[i], 1)));
    const auto& x = data.back();
    ctx.parallel_for(x.shape(), x.read(), logs.back().write())->*[] __device__(size_t j, auto in, auto out) {
      out(j) = in(j);
    };
    const auto readers = x.get_ld(root).get_state().current_readers.get_done_prereqs();
    EXPECT(readers.size() != 0);
    for (const auto& reader : readers)
    {
      reader_ids.push_back(reader->unique_prereq_id);
    }
  }

  ctx.push();
  const int parent = ctx.get_head_offset();
  ::std::vector<int> children;
  for (size_t i = 0; i < worker_count; ++i)
  {
    ctx.set_head_offset(parent);
    ctx.push();
    children.push_back(ctx.get_head_offset());
  }
  ctx.set_head_offset(parent);

  // First imports of disjoint data all register in the same intermediate node.
  run_siblings(ctx, children, [&](size_t i) {
    const auto& x = data[i];
    ctx.parallel_for(x.shape(), x.read())->*[] __device__(size_t, auto) {};
  });
  EXPECT(ctx.get_node(parent)->pushed_data.size() == item_count);
  const auto& waits   = ctx.get_node(parent)->ctx_prereqs;
  const auto has_wait = [&](int id) {
    return ::std::any_of(waits.begin(), waits.end(), [&](const auto& e) {
      return static_cast<int>(e->unique_prereq_id) == id;
    });
  };
  EXPECT(::std::none_of(reader_ids.begin(), reader_ids.end(), has_wait));

  // Isolate promotions from first imports and from pop. Each promotion must
  // add its root reader to the common parent's entry waits.
  run_siblings(ctx, children, [&](size_t i) {
    data[i].push(access_mode::rw);
  });
  EXPECT(::std::all_of(reader_ids.begin(), reader_ids.end(), has_wait));

  for (size_t i = 0; i < item_count; ++i)
  {
    auto& x = data[i];
    ctx.set_head_offset(children[i / items_per_worker]);
    ctx.parallel_for(x.shape(), x.rw())->*[] __device__(size_t j, auto a) {
      a(j) += 3;
    };
  }
  for (const int child : children)
  {
    ctx.set_head_offset(child);
    ctx.pop();
  }
  ctx.pop();
  ctx.finalize();
  for (size_t i = 0; i < item_count; ++i)
  {
    EXPECT(previous[i] == 7);
    EXPECT(values[i] == 10);
  }
}

void test_interleaved_sibling_scopes()
{
  stackable_ctx ctx;
  int step    = 3;
  auto shared = ctx.logical_data(make_slice(&step, 1));
  shared.set_read_only();
  ::std::vector<int> values(worker_count, 7);
  ::std::vector<stackable_logical_data<slice<int>>> data;
  data.reserve(values.size());
  for (auto& value : values)
  {
    data.push_back(ctx.logical_data(make_slice(&value, 1)));
  }

  // Each worker reuses its own datum across successive children. No barrier
  // separates one sibling's pop from another's import or promotion.
  ctx.push();
  const int parent = ctx.get_head_offset();
  const ::std::vector<int> heads(worker_count, parent);
  run_siblings(ctx, heads, [&](size_t i) {
    const auto child = ctx.graph_scope();
    auto& x          = data[i / items_per_worker];
    ctx.parallel_for(x.shape(), x.read(), shared.read())->*[] __device__(size_t, auto, auto) {};
    ctx.parallel_for(x.shape(), x.rw(), shared.read())->*[] __device__(size_t j, auto out, auto in) {
      out(j) += in(j);
    };
  });
  EXPECT(ctx.get_node(parent)->pushed_data.size() == worker_count + 1);
  ctx.pop();
  ctx.finalize();
  EXPECT(step == 3);
  for (const int value : values)
  {
    EXPECT(value == 7 + (3 * static_cast<int>(items_per_worker)));
  }
}

int main()
{
  test_sibling_imports_and_promotions();
  test_interleaved_sibling_scopes();
}
