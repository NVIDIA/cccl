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

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cuda::experimental::stf;

namespace
{
struct selector final : task_place
{
  explicit selector(int device)
      : device_id(device)
  {}

  exec_place resolve(const task& t) const override
  {
    EXPECT(t.get_task_deps().size() == 1);
    const auto& dep = t.get_task_deps().front();
    EXPECT(dep.get_symbol() == "tile");
    EXPECT(dep.get_access_mode() == access_mode::rw);
    EXPECT(dep.get_data_footprint() == 1);
    calls.push_back(t.get_symbol());
    return exec_place::device(device_id);
  }

  int device_id;
  mutable std::vector<std::string> calls;
};

struct bad_selector final : task_place
{
  exec_place resolve(const task&) const override
  {
    return exec_place::device_auto();
  }
};

__global__ void increment(slice<int> value)
{
  ++value(0);
}

template <typename Ctx>
void test_selection(int device)
{
  int value = 0;
  Ctx ctx;
  auto tile = ctx.logical_data(&value, 1);
  tile.set_symbol("tile");
  const auto policy = std::make_shared<selector>(device);
  const exec_place where(policy);
  EXPECT(where == exec_place(policy));
  EXPECT(where != exec_place(std::make_shared<selector>(device)));

  bool rejected = false;
  try
  {
    ctx.task(exec_place(std::make_shared<bad_selector>()), tile.rw())->*[](cudaStream_t, slice<int>) {
      EXPECT(false);
    };
  }
  catch (const std::invalid_argument&)
  {
    rejected = true;
  }
  EXPECT(rejected);

  auto first = ctx.task(where, tile.rw());
  first.set_symbol("first");
  EXPECT(policy->calls.empty());
  first->*[device](cudaStream_t stream, slice<int> v) {
    int current = -1;
    cuda_safe_call(cudaGetDevice(&current));
    EXPECT(current == device);
    increment<<<1, 1, 0, stream>>>(v);
  };

  // Direct start() must see dependencies added after the task was created.
  auto second = ctx.task(where);
  second.add_deps(tile.rw());
  second.set_symbol("second");
  second.enable_capture();
  second.start();
  EXPECT(second.get_exec_place() == exec_place::device(device));
  EXPECT(second.get_affine_data_place() == data_place::device(device));
  increment<<<1, 1, 0, second.get_stream()>>>(second.template get<slice<int>>(0));
  second.end();

  ctx.parallel_for(where, tile.shape(), tile.rw()).set_symbol("loop")->*[] _CCCL_DEVICE(size_t i, slice<int> v) {
    ++v(i);
  };
  ctx.launch(where, tile.rw()).set_symbol("launch")->*[] _CCCL_DEVICE(auto threads, slice<int> v) {
    for (auto i : threads.apply_partition(shape(v)))
    {
      ++v(i);
    }
  };
  ctx.finalize();

  const std::vector<std::string> expected{"first", "second", "loop", "launch"};
  EXPECT(policy->calls == expected);
  EXPECT(value == 4);
}

void test_deferred()
{
  int value = 0;
  stream_ctx ctx;
  auto tile = ctx.logical_data(&value, 1);
  tile.set_symbol("tile");
  const auto policy = std::make_shared<selector>(0);
  ctx.deferred_task(exec_place(policy), tile.rw()).set_symbol("later")->*[](cudaStream_t s, slice<int> v) {
    increment<<<1, 1, 0, s>>>(v);
  };
  EXPECT(policy->calls.empty());
  ctx.finalize();
  EXPECT(policy->calls.size() == 1);
  EXPECT(policy->calls.front() == "later");
  EXPECT(value == 1);
}
} // namespace

int main()
{
  int count = 0;
  cuda_safe_call(cudaGetDeviceCount(&count));
  const int device = count > 1 ? 1 : 0;
  test_selection<stream_ctx>(device);
  test_selection<graph_ctx>(device);
  test_deferred();
}
