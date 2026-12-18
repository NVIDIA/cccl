//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/memory_resource>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include <cuda/experimental/mgmn/reduce>

#include <numeric>
#include <vector>

#include <cuda.h>
#include <nccl_test_common.h>
#include <testing.cuh>

MULTI_GPU_TEST("reduce, range overloads default values", )
{
  using T  = cuda::std::int32_t;
  using Op = ::cuda::std::plus<>;

  constexpr auto init = T{};
  constexpr T ident   = cuda::identity_element<Op, T>();
  constexpr auto op   = Op{};

  auto comms   = this->communicators();
  auto streams = nccl_test_util::make_streams();

  std::vector<cuda::device_buffer<T>> in;
  std::vector<cuda::device_buffer<T>> out;
  std::vector<decltype(::cuda::std::execution::env{::cuda::stream_ref{streams[0]}})> envs;

  in.reserve(comms.size());
  out.reserve(comms.size());
  envs.reserve(comms.size());

  constexpr auto values_per_rank = 10;
  for (cuda::std::size_t i = 0; i < comms.size(); ++i)
  {
    const std::vector<T> values(values_per_rank, static_cast<T>(comms[i].rank()));

    in.emplace_back(cuda::make_device_buffer<T>(streams[i], comms[i].logical_device().underlying_device(), values));
    out.emplace_back(
      cuda::make_device_buffer<T>(streams[i], comms[i].logical_device().underlying_device(), 1, cuda::no_init));
    envs.emplace_back(::cuda::std::execution::env{::cuda::stream_ref{streams[i]}});
  }

  const auto expected = [&] {
    std::vector<T> reference;

    reference.reserve(comms.front().size() * values_per_rank);
    for (int r = 0; r < comms.front().size(); ++r)
    {
      reference.insert(reference.end(), values_per_rank, static_cast<T>(r));
    }

    const auto val = std::accumulate(reference.begin(), reference.end(), init, op);

    return cuda::make_buffer(cuda::stream_ref{::CUstream{}}, cuda::mr::legacy_pinned_memory_resource{}, 1, val);
  }();

  SECTION("Default init, op, ident (all)")
  {
    cudax::mgmn::reduce(
      cudax::broadcasted,
      comms,
      envs,
      in | cuda::std::views::transform(cuda::std::ranges::begin),
      in | cuda::std::views::transform(cuda::std::ranges::size),
      out | cuda::std::views::transform(cuda::std::ranges::begin));

    for (const auto& buf : out)
    {
      REQUIRE_THAT(buf, Equals(expected));
    }
  }

  SECTION("Default op, ident")
  {
    cudax::mgmn::reduce(
      cudax::broadcasted,
      comms,
      envs,
      in | cuda::std::views::transform(cuda::std::ranges::begin),
      in | cuda::std::views::transform(cuda::std::ranges::size),
      out | cuda::std::views::transform(cuda::std::ranges::begin),
      init);

    for (const auto& buf : out)
    {
      REQUIRE_THAT(buf, Equals(expected));
    }
  }

  SECTION("Default ident")
  {
    cudax::mgmn::reduce(
      cudax::broadcasted,
      comms,
      envs,
      in | cuda::std::views::transform(cuda::std::ranges::begin),
      in | cuda::std::views::transform(cuda::std::ranges::size),
      out | cuda::std::views::transform(cuda::std::ranges::begin),
      init,
      op);

    for (const auto& buf : out)
    {
      REQUIRE_THAT(buf, Equals(expected));
    }
  }

  SECTION("Default none")
  {
    cudax::mgmn::reduce(
      cudax::broadcasted,
      comms,
      envs,
      in | cuda::std::views::transform(cuda::std::ranges::begin),
      in | cuda::std::views::transform(cuda::std::ranges::size),
      out | cuda::std::views::transform(cuda::std::ranges::begin),
      init,
      op,
      ident);

    for (const auto& buf : out)
    {
      REQUIRE_THAT(buf, Equals(expected));
    }
  }
}
