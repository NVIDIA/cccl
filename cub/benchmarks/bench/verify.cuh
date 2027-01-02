// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <thrust/execution_policy.h>
#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>

#include <nvbench/nvbench.cuh>

// Check one untimed invocation on the benchmark stream. NVBench turns exceptions into skipped states,
// so exit with a failure status to make the tuner discard the entire run.
template <typename Launcher, typename IsCorrect>
void verify_tuning(nvbench::state& state, const Launcher& run, std::size_t elements, IsCorrect is_correct)
try
{
  nvbench::launch launch{state.get_cuda_stream()};
  run(launch);

  const auto first = thrust::counting_iterator<std::size_t>{0};
  const auto last  = thrust::counting_iterator<std::size_t>{elements};
  const auto error = thrust::find_if_not(thrust::cuda::par.on(launch.get_stream()), first, last, is_correct);
  if (error != last)
  {
    std::fprintf(stderr,
                 "%s: tuning verification failed at index %zu of %zu\n",
                 state.get_short_description().c_str(),
                 *error,
                 elements);
    std::exit(EXIT_FAILURE);
  }
}
catch (const std::exception& e)
{
  std::fprintf(stderr, "Tuning verification failed: %s\n", e.what());
  std::exit(EXIT_FAILURE);
}
