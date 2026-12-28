//===----------------------------------------------------------------------===//
//
// Part of the libcu++ Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/hierarchy>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>

#include "test_macros.h"

TEST_FUNC constexpr void test_non_overlapping()
{
  const cuda::hierarchy h1{cuda::block, cuda::grid_dims<2>()};
  const cuda::hierarchy h2{cuda::gpu_thread, cuda::block_dims<3>()};

  const auto combined = h1.combine(h2);
  assert(cuda::gpu_thread.count(cuda::grid, combined) == 6);
  assert(cuda::gpu_thread.count(cuda::block, combined) == 3);
  assert(cuda::block.count(cuda::grid, combined) == 2);

  const auto combined_the_other_way = h2.combine(h1);
  static_assert(cuda::std::is_same_v<decltype(combined), decltype(combined_the_other_way)>);
  assert(cuda::gpu_thread.count(cuda::grid, combined_the_other_way) == 6);

  const cuda::hierarchy dynamic_values{cuda::gpu_thread, cuda::cluster_dims(4), cuda::block_dims(5)};
  const auto combined_dynamic = dynamic_values.combine(h1);
  assert(cuda::gpu_thread.count(cuda::grid, combined_dynamic) == 40);
}

TEST_FUNC constexpr void test_overlapping()
{
  const cuda::hierarchy h1{cuda::block, cuda::grid_dims<2>(), cuda::cluster_dims<3>()};
  const cuda::hierarchy h2{cuda::gpu_thread, cuda::cluster_dims<5>(), cuda::block_dims<4>()};

  // The other hierarchy overlaps this one at the top
  const auto combined = h1.combine(h2);
  assert(cuda::gpu_thread.count(cuda::grid, combined) == 24);
  assert(cuda::gpu_thread.count(cuda::block, combined) == 4);
  assert(cuda::block.count(cuda::grid, combined) == 6);

  // The other hierarchy overlaps this one at the bottom
  const auto combined_the_other_way = h2.combine(h1);
  static_assert(!cuda::std::is_same_v<decltype(combined), decltype(combined_the_other_way)>);
  assert(cuda::gpu_thread.count(cuda::grid, combined_the_other_way) == 40);
  assert(cuda::gpu_thread.count(cuda::block, combined_the_other_way) == 4);
  assert(cuda::block.count(cuda::grid, combined_the_other_way) == 10);

  const auto ultimate_combination = combined.combine(combined_the_other_way);
  static_assert(cuda::std::is_same_v<decltype(combined), decltype(ultimate_combination)>);
  assert(cuda::gpu_thread.count(cuda::grid, ultimate_combination) == 24);

  const cuda::hierarchy block_level_replacement{cuda::gpu_thread, cuda::block_dims<6>()};
  const auto with_block_replaced = block_level_replacement.combine(combined);
  assert(cuda::gpu_thread.count(cuda::grid, with_block_replaced) == 36);
  assert(cuda::gpu_thread.count(cuda::block, with_block_replaced) == 6);

  const cuda::hierarchy grid_cluster_level_replacement{cuda::block, cuda::grid_dims<7>(), cuda::cluster_dims<8>()};
  const auto with_grid_cluster_replaced = grid_cluster_level_replacement.combine(combined);
  assert(cuda::gpu_thread.count(cuda::grid, with_grid_cluster_replaced) == 7 * 8 * 4);
  assert(cuda::block.count(cuda::cluster, with_grid_cluster_replaced) == 8);
  assert(cuda::cluster.count(cuda::grid, with_grid_cluster_replaced) == 7);
}

TEST_FUNC constexpr bool test()
{
  test_non_overlapping();
  test_overlapping();
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
