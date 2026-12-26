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

#include <cuda/experimental/stf.cuh>

#include <array>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "earliest_finish.cuh"

using namespace cuda::experimental::stf;

namespace
{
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

void run_batch(int devices, example::costs_by_size& costs)
{
  constexpr std::array sizes{1u << 20, 1u << 14, 1u << 18, 1u << 16};
  std::array<std::vector<int>, sizes.size()> outputs;
  std::vector<sample> samples;
  samples.reserve(sizes.size());

  stream_ctx ctx;
  const exec_place where(std::make_shared<example::earliest_finish>(devices, costs));
  for (size_t i = 0; i < sizes.size(); ++i)
  {
    const auto n = sizes[i];
    outputs[i].resize(n);
    auto out = ctx.logical_data(outputs[i].data(), n);
    ctx.task(where, out.write()).set_symbol("fill_indices")->*[&](cudaStream_t stream, auto dst) {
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
  example::costs_by_size costs;
  run_batch(devices, costs);
  run_batch(devices, costs);
}
