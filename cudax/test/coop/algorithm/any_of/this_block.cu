//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/optional>
#include <cuda/stream>

#include <cuda/experimental/coop/algorithm>
#include <cuda/experimental/coop/group>

#include "testing.cuh"

namespace
{
struct TestKernel
{
  template <class Config>
  __device__ void operator()(const Config& config)
  {
    const cudax::coop::this_block block{config};
    const unsigned rank      = cuda::gpu_thread.rank_as<unsigned>(block);
    const unsigned last_rank = cuda::gpu_thread.count_as<unsigned>(block) - 1;
    const bool expected      = blockIdx.x == 0;
    const bool vote          = expected && rank == last_rank;

    __shared__ unsigned published_rank;
    if (rank == last_rank)
    {
      published_rank = rank;
    }

    const bool broadcast_result = cudax::coop::any_of(cudax::broadcasted, block, vote);
    REQUIRE(broadcast_result == expected);
    REQUIRE(published_rank == last_rank);

    const auto root_result = cudax::coop::any_of(block, vote);
    REQUIRE(root_result == (rank == 0 ? cuda::std::optional{expected} : cuda::std::nullopt));

    bool votes[]{false, !expected && rank == last_rank};
    const auto array_root_result = cudax::coop::any_of(block, votes);
    REQUIRE(array_root_result == (rank == 0 ? cuda::std::optional{!expected} : cuda::std::nullopt));
    const bool array_broadcast_result = cudax::coop::any_of(cudax::broadcasted, block, votes);
    REQUIRE(array_broadcast_result == !expected);
  }
};
} // namespace

C2H_TEST("any_of/this_block", "[any_of][this_block]")
{
  const cuda::stream stream{cuda::devices[0]};
  // The final thread is in a partial warp, and multiple threads have threadIdx.x == 0.
  const auto config = cuda::make_config(cuda::grid_dims<2>(), cuda::block_dims<5, 7, 2>());
  cuda::launch(stream, config, TestKernel{});
  stream.sync();
}
