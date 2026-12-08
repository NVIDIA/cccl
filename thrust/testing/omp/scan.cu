// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <thrust/scan.h>
#include <thrust/system/omp/execution_policy.h>

#include <cuda/std/functional>

#include <cstddef>
#include <limits>
#include <vector>

#include <omp.h>

#include <unittest/unittest.h>

// omp_set_nested is deprecated since OpenMP 5.0
#if _OPENMP >= 201811
_CCCL_SUPPRESS_DEPRECATED_PUSH
#endif // openmp 5.0

TEST_CASE("OpenMP scans with a serialized nested team", "[scan]")
{
  constexpr int num_items = 4096;
  std::vector<int> input(num_items, 1), inclusive(num_items, -1), exclusive(num_items, -1);
  int outer_threads = 0;
  bool correct_ends = false;

#pragma omp parallel num_threads(2)
  {
#pragma omp single
    {
      outer_threads = omp_get_num_threads();
      // These settings are local to this implicit task, not the calling task.
      omp_set_dynamic(0);
      omp_set_nested(0);
      omp_set_num_threads(4);

      const auto inclusive_end =
        thrust::inclusive_scan(thrust::omp::par, input.begin(), input.end(), inclusive.begin());
      const auto exclusive_end =
        thrust::exclusive_scan(thrust::omp::par, input.begin(), input.end(), exclusive.begin(), 0);
      correct_ends = inclusive_end == inclusive.end() && exclusive_end == exclusive.end();
    }
  }

  if (outer_threads < 2)
  {
    SKIP("Two outer threads are required to serialize the nested scan team");
  }

  REQUIRE(correct_ends);
  for (int i = 0; i < num_items; ++i)
  {
    CHECK(inclusive[i] == i + 1);
    CHECK(exclusive[i] == i);
  }
}

TEST_CASE("OpenMP inclusive_scan widens inputs to the accumulator type", "[scan]")
{
  // Two unsigned int inputs overflow when added in unsigned int, so every block sum must start in the wider type
  constexpr std::size_t num_items = 4096;
  constexpr unsigned int big      = (std::numeric_limits<unsigned int>::max)();
  const std::vector<unsigned int> input(num_items, big);
  std::vector<unsigned long long> output(num_items, 0);

  const int old_threads = omp_get_max_threads();
  omp_set_num_threads(4);
  const auto end =
    thrust::inclusive_scan(thrust::omp::par, input.begin(), input.end(), output.begin(), 0ULL, ::cuda::std::plus<>{});
  omp_set_num_threads(old_threads);

  REQUIRE(end == output.end());
  for (std::size_t i = 0; i < num_items; ++i)
  {
    CHECK(output[i] == (i + 1) * static_cast<unsigned long long>(big));
  }
}
