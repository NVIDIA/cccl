//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#define _CCCL_ENABLE_GROUPS 1

#include <cuda/__coop/group>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>
#include <cuda/warp>

#include "../group_testing.h"

template <cuda::std::size_t N, class Config>
__device__ void test_group_by(Config config)
{
  // Test static N.
  {
    using Mapping = coop::group_by<N>;

    // Test the mapping is empty.
    static_assert(cuda::std::is_empty_v<Mapping>);

    // Test default constructor is deleted.
    static_assert(!cuda::std::is_default_constructible_v<Mapping>);

    // Test the mapping is constructible from uint32_t.
    static_assert(cuda::std::is_constructible_v<Mapping, cuda::std::uint32_t>);

    // Test the mapping is constructible & deductible from constant_wrapper<N>.
    {
      static_assert(cuda::std::is_constructible_v<Mapping, cuda::std::constant_wrapper<N>>);

      // NOLINTNEXTLINE(misc-const-correctness)
      [[maybe_unused]] coop::group_by mapping{cuda::std::cw<N>};
      static_assert(cuda::std::is_same_v<decltype(mapping), Mapping>);
    }

    // Test the mapping is not constructible from non_exhaustive_t.
    static_assert(!cuda::std::is_constructible_v<Mapping, const coop::non_exhaustive_t&>);

    // Test the mapping is not constructible from non_exhaustive_t and uint32_t.
    static_assert(!cuda::std::is_constructible_v<Mapping, const coop::non_exhaustive_t&, cuda::std::uint32_t>);

    // Test the mapping is not constructible from non_exhaustive_t and constant_wrapper<N>.
    static_assert(
      !cuda::std::is_constructible_v<Mapping, const coop::non_exhaustive_t&, cuda::std::constant_wrapper<N>>);

    // Test map(...).
    {
      const coop::this_warp parent_group{config};
      const ThreadsInWarpMappingResult prev_mapping_result;

      static_assert(coop::__group_mapping_result<decltype(cuda::std::declval<const Mapping>().map(
                      cuda::gpu_thread, parent_group, prev_mapping_result))>);

      const coop::group_by mapping{cuda::std::cw<N>};
      auto result  = mapping.map(cuda::gpu_thread, parent_group, prev_mapping_result);
      using Result = decltype(result);

      static_assert(Result::static_group_count() == 32 / N);
      static_assert(Result::static_group_rank() == (32 / N == 1 ? 0 : cuda::std::dynamic_extent));
      REQUIRE_DEVICE(result.group_count() == cuda::gpu_thread.count(cuda::warp) / N);
      REQUIRE_DEVICE(result.group_rank() == cuda::gpu_thread.rank(cuda::warp) / N);

      static_assert(Result::static_unit_count() == N);
      REQUIRE_DEVICE(result.unit_count() == N);
      REQUIRE_DEVICE(result.unit_rank() == cuda::gpu_thread.rank(cuda::warp) % N);

      const auto lane_mask_ref = ((N < 32) ? ((1u << N) - 1) : ~0u) << ((cuda::gpu_thread.rank(cuda::warp) / N) * N);
      REQUIRE_DEVICE(result.lane_mask() == cuda::device::lane_mask{lane_mask_ref});

      REQUIRE_DEVICE(result.is_valid());
      static_assert(Result::is_always_exhaustive());
      static_assert(Result::is_always_contiguous());
    }
  }

  // Test dynamic N.
  {
    using Mapping = coop::group_by<cuda::std::dynamic_extent>;

    // Test default constructor is deleted.
    static_assert(!cuda::std::is_default_constructible_v<Mapping>);

    // Test the mapping is constructible & deducible from uint32_t.
    {
      static_assert(cuda::std::is_constructible_v<Mapping, cuda::std::uint32_t>);

      // NOLINTNEXTLINE(misc-const-correctness)
      [[maybe_unused]] coop::group_by mapping{static_cast<cuda::std::uint32_t>(N)};
      static_assert(cuda::std::is_same_v<decltype(mapping), Mapping>);
    }

    // Test the mapping is constructible from constant_wrapper<N>.
    static_assert(cuda::std::is_constructible_v<Mapping, cuda::std::constant_wrapper<N>>);

    // Test the mapping is not constructible from non_exhaustive_t and uint32_t.
    static_assert(!cuda::std::is_constructible_v<Mapping, const coop::non_exhaustive_t&, cuda::std::uint32_t>);

    // Test the mapping is not constructible from non_exhaustive_t and constant_wrapper<N>.
    static_assert(
      !cuda::std::is_constructible_v<Mapping, const coop::non_exhaustive_t&, cuda::std::constant_wrapper<N>>);

    // Test map(...).
    {
      const coop::this_warp parent_group{config};
      const ThreadsInWarpMappingResult prev_mapping_result;

      static_assert(coop::__group_mapping_result<decltype(cuda::std::declval<const Mapping>().map(
                      cuda::gpu_thread, parent_group, prev_mapping_result))>);

      const coop::group_by mapping{static_cast<cuda::std::uint32_t>(N)};
      auto result  = mapping.map(cuda::gpu_thread, parent_group, prev_mapping_result);
      using Result = decltype(result);

      static_assert(Result::static_group_count() == cuda::std::dynamic_extent);
      static_assert(Result::static_group_rank() == cuda::std::dynamic_extent);
      REQUIRE_DEVICE(result.group_count() == cuda::gpu_thread.count(cuda::warp) / N);
      REQUIRE_DEVICE(result.group_rank() == cuda::gpu_thread.rank(cuda::warp) / N);

      static_assert(Result::static_unit_count() == cuda::std::dynamic_extent);
      REQUIRE_DEVICE(result.unit_count() == N);
      REQUIRE_DEVICE(result.unit_rank() == cuda::gpu_thread.rank(cuda::warp) % N);

      const auto lane_mask_ref = ((N < 32) ? ((1u << N) - 1) : ~0u) << ((cuda::gpu_thread.rank(cuda::warp) / N) * N);
      REQUIRE_DEVICE(result.lane_mask() == cuda::device::lane_mask{lane_mask_ref});

      REQUIRE_DEVICE(result.is_valid());
      static_assert(Result::is_always_exhaustive());
      static_assert(Result::is_always_contiguous());
    }
  }
}

template <cuda::std::size_t N, class Config>
__device__ void test_group_by_non_exhaustive(Config config)
{
  // Test static N.
  {
    using Mapping = coop::group_by<N>;

    // Test the mapping is empty.
    static_assert(cuda::std::is_empty_v<Mapping>);

    // Test default constructor is deleted.
    static_assert(!cuda::std::is_default_constructible_v<Mapping>);

    // Test the mapping is constructible from uint32_t.
    static_assert(cuda::std::is_constructible_v<Mapping, cuda::std::uint32_t>);

    // Test the mapping is constructible & deductible from constant_wrapper<N>.
    {
      static_assert(cuda::std::is_constructible_v<Mapping, cuda::std::constant_wrapper<N>>);

      // NOLINTNEXTLINE(misc-const-correctness)
      [[maybe_unused]] coop::group_by mapping{cuda::std::cw<N>};
      static_assert(cuda::std::is_same_v<decltype(mapping), Mapping>);
    }

    // Test the mapping is not constructible from non_exhaustive_t.
    static_assert(!cuda::std::is_constructible_v<Mapping, const coop::non_exhaustive_t&>);

    // Test the mapping is not constructible from non_exhaustive_t and uint32_t.
    static_assert(!cuda::std::is_constructible_v<Mapping, const coop::non_exhaustive_t&, cuda::std::uint32_t>);

    // Test the mapping is not constructible from non_exhaustive_t and constant_wrapper<N>.
    static_assert(
      !cuda::std::is_constructible_v<Mapping, const coop::non_exhaustive_t&, cuda::std::constant_wrapper<N>>);

    // Test map(...).
    {
      const coop::this_warp parent_group{config};
      const ThreadsInWarpMappingResult prev_mapping_result;

      static_assert(coop::__group_mapping_result<decltype(cuda::std::declval<const Mapping>().map(
                      coop::non_exhaustive, cuda::gpu_thread, parent_group, prev_mapping_result))>);

      const coop::group_by mapping{cuda::std::cw<N>};
      auto result  = mapping.map(coop::non_exhaustive, cuda::gpu_thread, parent_group, prev_mapping_result);
      using Result = decltype(result);

      static_assert(Result::static_group_count() == 32 / N);
      static_assert(Result::static_group_rank() == (32 / N == 1 ? 0 : cuda::std::dynamic_extent));
      static_assert(Result::static_unit_count() == N);
      static_assert(Result::is_always_exhaustive() == (32 % N == 0));
      static_assert(Result::is_always_contiguous());

      const auto is_valid_ref = cuda::gpu_thread.rank(cuda::warp) < (cuda::gpu_thread.count(cuda::warp) / N) * N;
      REQUIRE_DEVICE(result.is_valid() == is_valid_ref);

      if (is_valid_ref)
      {
        REQUIRE_DEVICE(result.group_count() == cuda::gpu_thread.count(cuda::warp) / N);
        REQUIRE_DEVICE(result.group_rank() == cuda::gpu_thread.rank(cuda::warp) / N);

        REQUIRE_DEVICE(result.unit_count() == N);
        REQUIRE_DEVICE(result.unit_rank() == cuda::gpu_thread.rank(cuda::warp) % N);

        const auto lane_mask_ref = ((N < 32) ? ((1u << N) - 1) : ~0u) << ((cuda::gpu_thread.rank(cuda::warp) / N) * N);
        REQUIRE_DEVICE(result.lane_mask() == cuda::device::lane_mask{lane_mask_ref});
      }
    }
  }

  // Test dynamic N.
  {
    using Mapping = coop::group_by<cuda::std::dynamic_extent>;

    // Test default constructor is deleted.
    static_assert(!cuda::std::is_default_constructible_v<Mapping>);

    // Test the mapping is constructible & deducible from uint32_t.
    {
      static_assert(cuda::std::is_constructible_v<Mapping, cuda::std::uint32_t>);

      // NOLINTNEXTLINE(misc-const-correctness)
      [[maybe_unused]] coop::group_by mapping{static_cast<cuda::std::uint32_t>(N)};
      static_assert(cuda::std::is_same_v<decltype(mapping), Mapping>);
    }

    // Test the mapping is constructible from constant_wrapper<N>.
    static_assert(cuda::std::is_constructible_v<Mapping, cuda::std::constant_wrapper<N>>);

    // Test the mapping is not constructible from non_exhaustive_t and uint32_t.
    static_assert(!cuda::std::is_constructible_v<Mapping, const coop::non_exhaustive_t&, cuda::std::uint32_t>);

    // Test the mapping is not constructible from non_exhaustive_t and constant_wrapper<N>.
    static_assert(
      !cuda::std::is_constructible_v<Mapping, const coop::non_exhaustive_t&, cuda::std::constant_wrapper<N>>);

    // Test map(...).
    {
      const coop::this_warp parent_group{config};
      const ThreadsInWarpMappingResult prev_mapping_result;

      static_assert(coop::__group_mapping_result<decltype(cuda::std::declval<const Mapping>().map(
                      coop::non_exhaustive, cuda::gpu_thread, parent_group, prev_mapping_result))>);

      const coop::group_by mapping{static_cast<cuda::std::uint32_t>(N)};
      auto result  = mapping.map(coop::non_exhaustive, cuda::gpu_thread, parent_group, prev_mapping_result);
      using Result = decltype(result);

      static_assert(Result::static_group_count() == cuda::std::dynamic_extent);
      static_assert(Result::static_group_rank() == cuda::std::dynamic_extent);
      static_assert(Result::static_unit_count() == cuda::std::dynamic_extent);
      static_assert(!Result::is_always_exhaustive());
      static_assert(Result::is_always_contiguous());

      const auto is_valid_ref = cuda::gpu_thread.rank(cuda::warp) < (cuda::gpu_thread.count(cuda::warp) / N) * N;
      REQUIRE_DEVICE(result.is_valid() == is_valid_ref);

      if (is_valid_ref)
      {
        REQUIRE_DEVICE(result.group_count() == cuda::gpu_thread.count(cuda::warp) / N);
        REQUIRE_DEVICE(result.group_rank() == cuda::gpu_thread.rank(cuda::warp) / N);

        REQUIRE_DEVICE(result.unit_count() == N);
        REQUIRE_DEVICE(result.unit_rank() == cuda::gpu_thread.rank(cuda::warp) % N);

        const auto lane_mask_ref = ((N < 32) ? ((1u << N) - 1) : ~0u) << ((cuda::gpu_thread.rank(cuda::warp) / N) * N);
        REQUIRE_DEVICE(result.lane_mask() == cuda::device::lane_mask{lane_mask_ref});
      }
    }
  }
}

template <unsigned N, class Config, class Width>
__device__ void test_keep_partial(Config config, Width width)
{
  const coop::this_warp parent{config};
  const ThreadsInWarpMappingResult prev;
  const coop::group_by mapping{width, coop::keep_partial};
  const auto result          = mapping.map(cuda::gpu_thread, parent, prev);
  const auto optional_result = mapping.map(coop::non_exhaustive, cuda::gpu_thread, parent, prev);
  using Result               = decltype(result);
  static_assert(Result::is_always_exhaustive());
  static_assert(Result::is_always_contiguous());
  const unsigned lane  = cuda::gpu_thread.rank_as<unsigned>(cuda::warp);
  const unsigned first = lane / N * N;
  const unsigned count = (32 - first < N) ? 32 - first : N;
  const unsigned mask  = (~0u >> (32 - count)) << first;
  REQUIRE_DEVICE(result.is_valid());
  REQUIRE_DEVICE(result.group_count() == (32 / N) + (32 % N != 0));
  REQUIRE_DEVICE(result.group_rank() == lane / N);
  REQUIRE_DEVICE(result.unit_count() == count);
  REQUIRE_DEVICE(result.unit_rank() == lane % N);
  REQUIRE_DEVICE(result.lane_mask() == cuda::device::lane_mask{mask});
  REQUIRE_DEVICE(optional_result.is_valid());
  REQUIRE_DEVICE(optional_result.unit_count() == count);
  REQUIRE_DEVICE(optional_result.lane_mask() == result.lane_mask());
  if constexpr (cuda::std::is_same_v<Width, decltype(cuda::std::cw<N>)>
                || cuda::std::is_same_v<Width, cuda::std::remove_cv_t<decltype(cuda::std::cw<N>)>>)
  {
    static_assert(Result::static_group_count() == (32 / N) + (32 % N != 0));
    static_assert(Result::static_unit_count(Result::static_group_count() - 1) == (32 % N != 0 ? 32 % N : N));
  }
}

struct PartialBlockKernel
{
  template <class Config, class Width>
  __device__ void operator()(const Config& config, Width width)
  {
    const coop::this_block block{config};
    const coop::generic_group group{
      cuda::gpu_thread, block, coop::group_by{width, coop::keep_partial}, coop::lane_synchronizer{}};
    const auto rank  = cuda::gpu_thread.rank_as<unsigned>(block);
    const auto count = cuda::gpu_thread.count_as<unsigned>(block);
    const auto first = rank / 32 * 32;
    const auto size  = count - first < 32 ? count - first : 32;
    REQUIRE_DEVICE(group.count(block) == count / 32 + (count % 32 != 0));
    REQUIRE_DEVICE(group.rank(block) == rank / 32);
    REQUIRE_DEVICE(cuda::gpu_thread.count(group) == size);
    REQUIRE_DEVICE(cuda::gpu_thread.rank(group) == rank % 32);
    REQUIRE_DEVICE(group.__mapping_result().lane_mask() == cuda::device::lane_mask{~0u >> (32 - size)});
    group.sync();
  }
};

struct TestKernel
{
  template <class Config>
  __device__ void operator()(const Config& config)
  {
    test_keep_partial<1>(config, cuda::std::cw<1u>);
    test_keep_partial<3>(config, cuda::std::cw<3u>);
    test_keep_partial<7>(config, 7u);
    test_keep_partial<32>(config, cuda::std::cw<32u>);
    test_keep_partial<64>(config, cuda::std::cw<64u>);
    test_keep_partial<64>(config, 64u);

    test_group_by<1>(config);
    test_group_by<2>(config);
    test_group_by<4>(config);
    test_group_by<16>(config);
    test_group_by<32>(config);

    test_group_by_non_exhaustive<1>(config);
    test_group_by_non_exhaustive<2>(config);
    test_group_by_non_exhaustive<3>(config);
    test_group_by_non_exhaustive<4>(config);
    test_group_by_non_exhaustive<14>(config);
    test_group_by_non_exhaustive<16>(config);
    test_group_by_non_exhaustive<30>(config);
    test_group_by_non_exhaustive<32>(config);
  }
};

C2H_TEST("Group-by mapping", "[group]")
{
  const auto device = cuda::devices[0];

  const cuda::stream stream{device};

  {
    const auto config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<8, 4>());
    cuda::launch(stream, config, TestKernel{});
  }
  {
    const auto config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims(dim3{8, 4}));
    cuda::launch(stream, config, TestKernel{});
  }

  stream.sync();
}

C2H_TEST("Group-by mapping keeps a partial final tile", "[group]")
{
  const cuda::stream stream{cuda::devices[0]};
  const auto static_config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<76>());
  cuda::launch(stream, static_config, PartialBlockKernel{}, cuda::std::cw<32>);
  cuda::launch(stream, static_config, PartialBlockKernel{}, 32u);
  const auto dynamic_config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims(dim3{76, 1, 1}));
  cuda::launch(stream, dynamic_config, PartialBlockKernel{}, cuda::std::cw<32>);
  cuda::launch(stream, dynamic_config, PartialBlockKernel{}, 32u);
  const auto small_config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<12>());
  cuda::launch(stream, small_config, PartialBlockKernel{}, cuda::std::cw<32>);
  stream.sync();
}
