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
//! Use one batch of independent kernels to estimate placement costs for the next.

#include <cuda/std/chrono>

#include <cuda/experimental/stf.cuh>

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

using namespace cuda::experimental::stf;

namespace
{
using duration      = cuda::std::chrono::nanoseconds;
using costs_by_size = std::map<size_t, duration>;

__global__ void fill_indices(int* output, size_t n)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
  {
    output[i] = static_cast<int>(i);
  }
}

struct sample
{
  size_t elements;
  cuda::timed_event start;
  cuda::timed_event stop;
};

void run_batch(int devices, costs_by_size& costs)
{
  constexpr std::array sizes{1u << 20, 1u << 14, 1u << 18, 1u << 16};
  std::array<std::vector<int>, sizes.size()> outputs;
  std::vector<sample> samples;
  samples.reserve(sizes.size());

  stream_ctx ctx;
  // Keep every logical handle alive through finalization. Destroying one
  // between launches can write back its data and unregister the host buffer.
  std::vector<logical_data<slice<int>>> tiles;
  for (size_t i = 0; i < sizes.size(); ++i)
  {
    outputs[i].resize(sizes[i]);
    tiles.push_back(ctx.logical_data(outputs[i].data(), sizes[i]));
  }

  // A single submitting thread assigns independent kernels to identical GPUs.
  // We ignore transfers, so the first GPU available also finishes first.
  std::vector<duration> available(devices);
  const exec_place_deferred where([&](const task& t) {
    const auto data  = t.get_task_deps().front().get_data();
    const auto n     = data.get_data_interface().data_footprint();
    const auto first = std::min_element(available.begin(), available.end());
    *first += costs.empty() ? duration{1} : costs.at(n);
    return exec_place::device(static_cast<int>(first - available.begin()));
  });

  for (size_t i = 0; i < sizes.size(); ++i)
  {
    const auto n = sizes[i];
    ctx.task(where, tiles[i].write()).set_symbol("fill_indices")->*[&](cudaStream_t stream, auto dst) {
      const cuda::stream_ref s(stream);
      auto start = s.record_timed_event();
      fill_indices<<<(n + 255) / 256, 256, 0, stream>>>(dst.data_handle(), n);
      samples.push_back({n, std::move(start), s.record_timed_event()});
    };
  }

  // The batch has completed when finalize returns. Reading the events here
  // keeps a per-kernel wait out of the submission loop.
  ctx.finalize();
  for (const auto& s : samples)
  {
    costs[s.elements] = s.stop - s.start;
  }
  EXPECT(costs.size() == sizes.size());
  for (const auto& output : outputs)
  {
    EXPECT(output.back() == static_cast<int>(output.size() - 1));
  }
}
} // namespace

int main()
{
  int devices = 0;
  cuda_safe_call(cudaGetDeviceCount(&devices));
  EXPECT(devices > 0);
  costs_by_size costs;
  run_batch(devices, costs);
  run_batch(devices, costs);
}
