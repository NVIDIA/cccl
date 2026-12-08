// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <thrust/scan.h>
#include <thrust/system/omp/execution_policy.h>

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

// Low bit parity of the operands, the result type (bool) is narrower than the input type (int)
struct parity_op
{
  bool operator()(int a, int b) const
  {
    return ((a ^ b) & 1) != 0;
  }
};

TEST_CASE("OpenMP inclusive_scan does not convert inputs to a narrower accumulator", "[scan]")
{
  // the accumulator type is bool, converting an input of 2 to it on its own would give true instead of an even value
  constexpr int num_items = 4096;
  std::vector<int> input(num_items, 2);
  std::vector<int> output(num_items, -1);

  const int old_num_threads = omp_get_max_threads();
  omp_set_num_threads(4);
  const auto end = thrust::inclusive_scan(thrust::omp::par, input.begin(), input.end(), output.begin(), 0, parity_op{});
  omp_set_num_threads(old_num_threads);

  REQUIRE(end == output.end());
  for (int i = 0; i < num_items; ++i)
  {
    CHECK(output[i] == 0);
  }
}
