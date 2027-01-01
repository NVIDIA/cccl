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
  std::vector<std::string> calls;
  const exec_place_deferred where([&, id = std::make_unique<int>(device)](const task& t) {
    EXPECT(t.get_task_deps().size() == 1);
    const auto& dep = t.get_task_deps().front();
    const auto data = dep.get_data();
    EXPECT(data.get_symbol() == "tile");
    EXPECT(dep.get_access_mode() == access_mode::rw);
    EXPECT(data.get_data_interface().data_footprint() == 1);
    calls.push_back(t.get_symbol());
    return exec_place::device(*id);
  });

  // Copies share the callable, including when passed through an exec_place.
  const exec_place copy = where;
  EXPECT(copy == where);
  // Reject deferred members at construction, even after a concrete first rank.
  const auto before = ctx.task_count();
  for (bool mixed : {false, true})
  {
    bool rejected = false;
    try
    {
      if (mixed)
      {
        (void) ::cuda::experimental::places::make_grid({exec_place::device(device), copy});
      }
      else
      {
        (void) exec_place::repeat(copy, 2);
      }
    }
    catch (const std::logic_error&)
    {
      rejected = true;
    }
    EXPECT(rejected);
  }

  for (const auto& choice : {exec_place{}, copy})
  {
    const exec_place_deferred invalid([choice](const task&) {
      return choice;
    });
    bool rejected = false;
    try
    {
      ctx.task(invalid, tile.rw())->*[](cudaStream_t, slice<int>) {
        EXPECT(false);
      };
    }
    catch (const std::invalid_argument&)
    {
      rejected = true;
    }
    EXPECT(rejected);
  }

  EXPECT(ctx.task_count() == before);
  EXPECT(calls.empty());

  // Overriding data affinity must neither bypass the selector nor lose the override.
  task probe{exec_place_deferred([device](const task&) {
    return exec_place::device(device);
  })};
  probe.set_affine_data_place(data_place::host());
  probe.resolve_place();
  EXPECT(probe.get_exec_place() == exec_place::device(device));
  EXPECT(probe.get_affine_data_place() == data_place::host());

  auto first = ctx.task(copy, tile.rw());
  first.set_symbol("first");
  EXPECT(calls.empty());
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
  EXPECT(calls == expected);
  EXPECT(value == 4);
}

template <typename Ctx>
void test_grid()
{
  int input[]   = {1, 2, 3, 4};
  int output[4] = {};
  Ctx ctx;
  auto src  = ctx.logical_data(input);
  auto dst  = ctx.logical_data(output);
  int calls = 0;
  const exec_place_deferred where([&](const task& t) {
    ++calls;
    if (t.get_symbol() == "grid")
    {
      EXPECT(t.get_task_deps().size() == 2);
      return exec_place::repeat(exec_place::current_device(), 2);
    }
    EXPECT(t.get_symbol() == "scalar");
    return exec_place::current_device();
  });

  // A rejected write must leave the original data available to the next loop.
  const auto before = ctx.task_count();
  bool rejected     = false;
  try
  {
    ctx.parallel_for(where, src.shape(), src.write(), dst.write()).set_symbol("grid")->*
      [] _CCCL_DEVICE(size_t, auto, auto) {};
  }
  catch (const std::logic_error&)
  {
    rejected = true;
  }
  EXPECT(rejected);
  EXPECT(ctx.task_count() == before);
  EXPECT(calls == 1);

  ctx.parallel_for(blocked_partition(), where, src.shape(), src.read(data_place::replicated()), dst.write())
      .set_symbol("grid")
      ->*[] _CCCL_DEVICE(size_t i, auto in, auto out) {
            out(i) = in(i) + 1;
          };
  // Reuse the very same place for a scalar launch. A cached grid would need a partitioner.
  ctx.parallel_for(where, dst.shape(), dst.rw()).set_symbol("scalar")->*[] _CCCL_DEVICE(size_t i, auto out) {
    ++out(i);
  };
  ctx.finalize();
  EXPECT(calls == 3);
  for (size_t i = 0; i < 4; ++i)
  {
    EXPECT(input[i] == static_cast<int>(i) + 1);
    EXPECT(output[i] == input[i] + 2);
  }
}

#if _CCCL_CTK_AT_LEAST(12, 4)
void test_green_context()
{
  green_context_helper gc(8, 0);
  if (gc.get_count() == 0)
  {
    return;
  }
  const auto green = exec_place::green_ctx(gc.get_view(0));
  stream_ctx ctx;
  const exec_place_deferred where([green](const task&) {
    return green;
  });
  auto t = ctx.task(where);
  t.start();
  EXPECT(t.get_exec_place() == green);
  EXPECT(t.get_affine_data_place() == green.affine_data_place());
  t.end();
  ctx.finalize();
}
#endif
} // namespace

int main()
{
  int count = 0;
  cuda_safe_call(cudaGetDeviceCount(&count));
  const int device = count > 1 ? 1 : 0;
  test_selection<stream_ctx>(device);
  test_selection<graph_ctx>(device);
  test_grid<stream_ctx>();
  test_grid<graph_ctx>();
#if _CCCL_CTK_AT_LEAST(12, 4)
  test_green_context();
#endif
}
