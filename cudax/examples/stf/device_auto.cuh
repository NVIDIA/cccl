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

#include <cuda/experimental/stf.cuh>

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace example
{
namespace stf = cuda::experimental::stf;

// A single submitting thread owns this model. Each GPU has one predicted timeline.
// A task's cost is the duration in nanoseconds of the same operation in the previous batch.
using task_costs = std::map<std::string, double>;

class earliest_finish final : public stf::task_place
{
public:
  earliest_finish(int count, const task_costs& costs)
      : available(count, 0.0)
      , estimates(costs)
  {}

  stf::exec_place resolve(const stf::task& t) const override
  {
    // In this model each GPU takes the same time for a given operation.
    const auto first = std::min_element(available.begin(), available.end());
    const auto cost  = estimates.find(t.get_symbol());
    *first += cost == estimates.end() ? 1.0 : cost->second;
    return stf::exec_place::device(static_cast<int>(first - available.begin()));
  }

private:
  mutable std::vector<double> available;
  const task_costs estimates;
};

inline stf::exec_place device_auto(const task_costs& costs)
{
  int count = 0;
  stf::cuda_safe_call(cudaGetDeviceCount(&count));
  EXPECT(count > 0);
  return stf::exec_place(std::make_shared<earliest_finish>(count, costs));
}
} // namespace example
