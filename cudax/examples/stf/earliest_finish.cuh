//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cuda/std/chrono>

#include <cuda/experimental/stf.cuh>

#include <algorithm>
#include <cstddef>
#include <map>
#include <vector>

namespace example
{
namespace stf = cuda::experimental::stf;

// The example runs one kernel on different sizes of output slice.
using duration      = cuda::std::chrono::nanoseconds;
using costs_by_size = std::map<size_t, duration>;

// A single submitting thread assigns independent tasks to identical GPUs.
// Each GPU runs one task at a time in this model. Transfer costs are ignored.
class earliest_finish final : public stf::task_place
{
public:
  earliest_finish(int devices, const costs_by_size& costs)
      : available(devices)
      , estimates(costs)
  {}

  stf::exec_place resolve(const stf::task& t) const override
  {
    const auto& deps = t.get_task_deps();
    EXPECT(deps.size() == 1);
    const size_t n = deps.front().get_data().get_data_interface().data_footprint();

    // In the first batch give all tasks equal weight. In the second use the
    // measured duration for this size. The cost is the same on every GPU,
    // so the first available GPU also has the earliest predicted finish.
    const auto cost  = estimates.empty() ? duration{1} : estimates.at(n);
    const auto first = std::min_element(available.begin(), available.end());
    *first += cost;
    return stf::exec_place::device(static_cast<int>(first - available.begin()));
  }

private:
  mutable std::vector<duration> available;
  const costs_by_size estimates;
};
} // namespace example
