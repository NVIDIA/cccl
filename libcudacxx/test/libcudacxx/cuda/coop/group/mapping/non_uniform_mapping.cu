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

#include <cuda/__coop/__group/mapping/mapping_result.h>
#include <cuda/__coop/group>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>
#include <cuda/warp>

#include "../group_testing.h"

template <bool Exhaustive, bool Contiguous>
__device__ void test_result_storage()
{
  // Each group has its own static count; there is no single count shared by all groups.
  using Result = coop::__mapping_result<coop::__static_unit_counts<4, 12, 16>, Exhaustive, Contiguous>;

  static_assert(coop::__group_mapping_result<Result>);
  static_assert(Result::static_group_count() == 3);
  static_assert(Result::static_group_rank() == cuda::std::dynamic_extent);
  static_assert(!Result::has_uniform_static_unit_count());
  static_assert(Result::static_unit_count() == cuda::std::dynamic_extent);

  static_assert(Result::static_unit_count(0) == 4);
  static_assert(Result::static_unit_count(1) == 12);
  static_assert(Result::static_unit_count(2) == 16);

  static_assert(Result::is_always_exhaustive() == Exhaustive);
  static_assert(Result::is_always_contiguous() == Contiguous);

  // Visit every unit, including ranks larger than the number of groups, to catch
  // accidental indexing of the count pack by unit rank instead of group rank.
  constexpr unsigned counts[]{4, 12, 16};
  for (unsigned group = 0; group < 3; ++group)
  {
    for (unsigned rank = 0; rank < counts[group]; ++rank)
    {
      const auto mask = cuda::device::lane_mask{0x55u};
      const Result result{group, rank, mask};

      REQUIRE_DEVICE(result.is_valid());
      REQUIRE_DEVICE(result.group_count() == 3);
      REQUIRE_DEVICE(result.group_rank() == group);
      REQUIRE_DEVICE(result.unit_count() == counts[group]);
      REQUIRE_DEVICE(result.unit_rank() == rank);
      REQUIRE_DEVICE(result.lane_mask() == mask);
    }
  }

  // Non-exhaustive results must also be able to represent an excluded unit.
  if constexpr (!Exhaustive)
  {
    const auto invalid = Result::__invalid();

    REQUIRE_DEVICE(!invalid.is_valid());
  }

  // Equal entries in the count pack still expose a uniform static count.
  using Uniform = coop::__mapping_result<coop::__static_unit_counts<8, 8, 8, 8>, Exhaustive, Contiguous>;

  static_assert(Uniform::has_uniform_static_unit_count());
  static_assert(Uniform::static_unit_count() == 8);
  static_assert(Uniform::static_unit_count(3) == 8);

  const Uniform uniform{2, 7, cuda::device::lane_mask::all()};

  REQUIRE_DEVICE(uniform.unit_count() == 8);

  using Single = coop::__mapping_result<coop::__static_unit_counts<32>, Exhaustive, Contiguous>;

  static_assert(coop::__group_mapping_result<Single>);
  static_assert(Single::static_group_rank() == 0);

  const Single single{0, 7, cuda::device::lane_mask::all()};

  REQUIRE_DEVICE(single.static_group_rank() == 0);
  REQUIRE_DEVICE(single.group_rank() == single.static_group_rank());

  if constexpr (!Exhaustive)
  {
    const auto invalid = Single::__invalid();

    REQUIRE_DEVICE(!invalid.is_valid());
    static_assert(invalid.static_group_rank() == 0);
  }
}

template <unsigned GroupRank, bool Exhaustive, bool Contiguous>
__device__ void test_per_group_result()
{
  using Result = coop::__mapping_result<coop::__uniform_static_unit_count<3, 12>, Exhaustive, Contiguous, GroupRank>;

  static_assert(coop::__group_mapping_result<Result>);
  static_assert(Result::static_group_count() == 3);
  static_assert(Result::static_group_rank() == GroupRank);
  static_assert(Result::has_uniform_static_unit_count());
  static_assert(Result::static_unit_count() == 12);
  static_assert(Result::static_unit_count(GroupRank) == 12);
  static_assert(Result::is_always_exhaustive() == Exhaustive);
  static_assert(Result::is_always_contiguous() == Contiguous);

  for (unsigned rank = 0; rank < 12; ++rank)
  {
    const auto mask = cuda::device::lane_mask{0x55u};
    const Result result{3, GroupRank, 12, rank, mask};

    REQUIRE_DEVICE(result.is_valid());
    REQUIRE_DEVICE(result.group_count() == 3);
    REQUIRE_DEVICE(result.group_rank() == GroupRank);
    REQUIRE_DEVICE(result.unit_count() == 12);
    REQUIRE_DEVICE(result.unit_rank() == rank);
    REQUIRE_DEVICE(result.lane_mask() == mask);
  }

  if constexpr (Exhaustive)
  {
    constexpr Result result{3, GroupRank, 12, 11, cuda::device::lane_mask::all()};
    static_assert(result.group_rank() == GroupRank);
  }
}

template <unsigned N, bool Static, bool Exhaustive, bool Contiguous = true, class Config>
__device__ void test_group_by_counts(Config config)
{
  const coop::this_warp parent{config};

  // Lay out three consecutive groups in one warp: lanes [0, 4), [4, 16), and [16, 32).
  using Prev           = coop::__mapping_result<coop::__static_unit_counts<4, 12, 16>, true, Contiguous>;
  const auto lane      = cuda::gpu_thread.rank_as<unsigned>(cuda::warp);
  const unsigned group = lane < 4 ? 0 : (lane < 16 ? 1 : 2);
  constexpr unsigned counts[]{4, 12, 16};
  constexpr unsigned starts[]{0, 4, 16};

  const auto rank = lane - starts[group];
  const auto mask = ((1u << counts[group]) - 1) << starts[group];
  const Prev prev{group, rank, cuda::device::lane_mask{mask}};

  // Split each input group independently, using either a static or a runtime size.
  const coop::group_by<Static ? N : cuda::std::dynamic_extent> mapping{N};

  const auto result = [&] {
    if constexpr (Exhaustive)
    {
      return mapping.map(cuda::gpu_thread, parent, prev);
    }
    else
    {
      return mapping.map(coop::non_exhaustive, cuda::gpu_thread, parent, prev);
    }
  }();

  // The total is the sum of the complete subgroups in each input group.
  using Result               = decltype(result);
  constexpr auto group_count = (4 / N) + (12 / N) + (16 / N);

  static_assert(Result::static_group_count() == (Static ? group_count : cuda::std::dynamic_extent));
  static_assert(Result::static_group_rank()
                == ((Static ? group_count : cuda::std::dynamic_extent) == 1 ? 0 : cuda::std::dynamic_extent));
  static_assert(Result::has_uniform_static_unit_count());
  static_assert(Result::static_unit_count() == (Static ? N : cuda::std::dynamic_extent));
  static_assert(Result::is_always_exhaustive() == (Exhaustive || (Static && N == 4)));

  // Drop only the remainder of each input group. Valid subgroup ranks must include
  // all complete subgroups from earlier input groups.
  REQUIRE_DEVICE(result.is_valid() == (rank < counts[group] / N * N));
  if (result.is_valid())
  {
    const unsigned offsets[]{0, 4 / N, (4 / N) + (12 / N)};

    REQUIRE_DEVICE(result.group_count() == group_count);
    REQUIRE_DEVICE(result.group_rank() == offsets[group] + (rank / N));
    REQUIRE_DEVICE(result.unit_count() == N);
    REQUIRE_DEVICE(result.unit_rank() == rank % N);
    REQUIRE_DEVICE(
      result.lane_mask() == cuda::device::lane_mask{(~0u >> (32 - N)) << (starts[group] + (rank / N * N))});
  }

  // A unit excluded by an earlier mapping must remain excluded.
  using InvalidPrev  = coop::__mapping_result<coop::__static_unit_counts<4, 12, 16>, false, Contiguous>;
  const auto invalid = mapping.map(coop::non_exhaustive, cuda::gpu_thread, parent, InvalidPrev::__invalid());

  REQUIRE_DEVICE(!invalid.is_valid());

  if constexpr (Static && N == 4)
  {
    // A statically divisible parent needs no partial-tile arithmetic.
    const coop::group_by partial{cuda::std::cw<N>, coop::keep_partial};
    const auto kept          = partial.map(cuda::gpu_thread, parent, prev);
    const auto kept_optional = partial.map(coop::non_exhaustive, cuda::gpu_thread, parent, prev);
    using Kept               = decltype(kept);
    static_assert(Kept::is_always_exhaustive());
    static_assert(Kept::static_group_count() == 8);
    static_assert(Kept::static_unit_count() == N);
    REQUIRE_DEVICE(kept.group_count() == result.group_count());
    REQUIRE_DEVICE(kept.group_rank() == result.group_rank());
    REQUIRE_DEVICE(kept.unit_count() == result.unit_count());
    REQUIRE_DEVICE(kept.unit_rank() == result.unit_rank());
    REQUIRE_DEVICE(kept.lane_mask() == result.lane_mask());
    REQUIRE_DEVICE(kept_optional.is_valid());
    REQUIRE_DEVICE(kept_optional.lane_mask() == result.lane_mask());
    const auto kept_invalid = partial.map(coop::non_exhaustive, cuda::gpu_thread, parent, InvalidPrev::__invalid());
    static_assert(!decltype(kept_invalid)::is_always_exhaustive());
    REQUIRE_DEVICE(!kept_invalid.is_valid());
  }

  // Identity preserves the count pack as well as the current group's count.
  const auto identity = coop::identity_mapping{}.map(cuda::gpu_thread, parent, prev);

  static_assert(cuda::std::is_same_v<decltype(identity), const Prev>);

  REQUIRE_DEVICE(identity.unit_count() == counts[group]);

  // Taking three units from every input group produces a uniform static count.
  const auto taken = coop::take{cuda::std::cw<3>}.map(coop::non_exhaustive, cuda::gpu_thread, parent, prev);

  static_assert(decltype(taken)::static_group_count() == 3);
  static_assert(decltype(taken)::static_unit_count(2) == 3);

  REQUIRE_DEVICE(taken.is_valid() == (rank < 3));
  if (taken.is_valid())
  {
    REQUIRE_DEVICE(taken.group_rank() == group);
    REQUIRE_DEVICE(taken.unit_count() == 3);
    REQUIRE_DEVICE(taken.unit_rank() == rank);
    REQUIRE_DEVICE(taken.lane_mask() == cuda::device::lane_mask{7u << starts[group]});
  }
}

template <class Config, class Width>
__device__ void test_group_by_after_group_as(Config config, Width width)
{
  const coop::this_warp parent{config};
  const unsigned counts[]{5, 9, 11};
  auto mapping      = coop::group_as{counts} | coop::group_by{width};
  const auto result = mapping.map(coop::non_exhaustive, cuda::gpu_thread, parent, ThreadsInWarpMappingResult{});

  // group_as excludes lanes 25 through 31. group_by also drops the tail of each input group.
  constexpr unsigned starts[]{0, 5, 9, 14, 18};
  const auto lane = cuda::gpu_thread.rank_as<unsigned>(cuda::warp);
  for (unsigned group = 0; group < 5; ++group)
  {
    const auto first = starts[group];
    if (first <= lane && lane < first + 4)
    {
      REQUIRE_DEVICE(result.is_valid());
      REQUIRE_DEVICE(result.group_count() == 5);
      REQUIRE_DEVICE(result.group_rank() == group);
      REQUIRE_DEVICE(result.unit_count() == 4);
      REQUIRE_DEVICE(result.unit_rank() == lane - first);
      REQUIRE_DEVICE(result.lane_mask() == cuda::device::lane_mask{0xfu << first});
      return;
    }
  }
  REQUIRE_DEVICE(!result.is_valid());
}

template <class Config, class Width>
__device__ void test_keep_partial_after_group_as(Config config, Width width)
{
  const coop::this_warp parent{config};
  const unsigned counts[]{5, 9, 11};
  auto mapping = coop::group_as{counts} | coop::group_by{width, coop::keep_partial};
  auto static_mapping =
    coop::group_as{cuda::std::integer_sequence<unsigned, 5, 9, 11>{}} | coop::group_by{width, coop::keep_partial};
  const auto result = mapping.map(coop::non_exhaustive, cuda::gpu_thread, parent, ThreadsInWarpMappingResult{});
  const auto static_result =
    static_mapping.map(coop::non_exhaustive, cuda::gpu_thread, parent, ThreadsInWarpMappingResult{});
  using StaticResult = decltype(static_result);
  if constexpr (cuda::std::is_same_v<Width, cuda::std::remove_cv_t<decltype(cuda::std::cw<4>)>>)
  {
    static_assert(StaticResult::static_group_count() == 8);
    static_assert(StaticResult::static_unit_count(1) == 1);
    static_assert(StaticResult::static_unit_count(7) == 3);
  }
  constexpr unsigned starts[]{0, 4, 5, 9, 13, 14, 18, 22};
  constexpr unsigned sizes[]{4, 1, 4, 4, 1, 4, 4, 3};
  const auto lane = cuda::gpu_thread.rank_as<unsigned>(cuda::warp);
  REQUIRE_DEVICE(result.is_valid() == (lane < 25));
  REQUIRE_DEVICE(static_result.is_valid() == result.is_valid());
  if (lane < 25)
  {
    REQUIRE_DEVICE(static_result.group_count() == result.group_count());
    REQUIRE_DEVICE(static_result.group_rank() == result.group_rank());
    REQUIRE_DEVICE(static_result.unit_count() == result.unit_count());
    REQUIRE_DEVICE(static_result.unit_rank() == result.unit_rank());
    REQUIRE_DEVICE(static_result.lane_mask() == result.lane_mask());
    for (unsigned i = 0; i < 8; ++i)
    {
      if (lane >= starts[i] && lane < starts[i] + sizes[i])
      {
        REQUIRE_DEVICE(result.group_count() == 8);
        REQUIRE_DEVICE(result.group_rank() == i);
        REQUIRE_DEVICE(result.unit_count() == sizes[i]);
        REQUIRE_DEVICE(result.unit_rank() == lane - starts[i]);
        REQUIRE_DEVICE(result.lane_mask() == cuda::device::lane_mask{((1u << sizes[i]) - 1) << starts[i]});
      }
    }
  }
}

struct OddRank
{
  template <class Result>
  __device__ bool operator()(const Result& result) const
  {
    return result.unit_rank() % 2 != 0;
  }
};

template <class Config, class Width>
__device__ void test_keep_partial_after_binary_partition(Config config, Width width)
{
  const coop::this_warp parent{config};
  auto mapping      = coop::take{cuda::std::cw<25>} | coop::binary_partition{OddRank{}}
                    | coop::group_by{width, coop::keep_partial};
  const auto result = mapping.map(coop::non_exhaustive, cuda::gpu_thread, parent, ThreadsInWarpMappingResult{});
  const auto lane   = cuda::gpu_thread.rank_as<unsigned>(cuda::warp);
  REQUIRE_DEVICE(result.is_valid() == (lane < 25));
  if (lane < 25)
  {
    REQUIRE_DEVICE(result.group_count() == 7);
    REQUIRE_DEVICE(result.group_rank() == (lane / 8 * 2) + (lane % 2));
    REQUIRE_DEVICE(result.unit_count() == (lane == 24 ? 1u : 4u));
    REQUIRE_DEVICE(result.unit_rank() == (lane / 2) % 4);
    const auto mask = lane == 24 ? (1u << 24) : (0x55u << ((lane / 8 * 8) + (lane % 2)));
    REQUIRE_DEVICE(result.lane_mask() == cuda::device::lane_mask{mask});
  }
}

template <class Config, class Width>
__device__ void test_group_by_after_binary_partition(Config config, Width width)
{
  const coop::this_warp parent{config};
  auto mapping      = coop::take{cuda::std::cw<25>} | coop::binary_partition{OddRank{}} | coop::group_by{width};
  const auto result = mapping.map(coop::non_exhaustive, cuda::gpu_thread, parent, ThreadsInWarpMappingResult{});
  const auto lane   = cuda::gpu_thread.rank_as<unsigned>(cuda::warp);

  // Lane 24 is the tail of the even partition. take already excluded lanes 25 through 31.
  REQUIRE_DEVICE(result.is_valid() == (lane < 24));
  if (lane < 24)
  {
    // Within each eight-lane span, even and odd lanes form separate groups of four.
    const auto first = ((lane / 8) * 8) + (lane % 2);
    REQUIRE_DEVICE(result.group_count() == 6);
    REQUIRE_DEVICE(result.group_rank() == ((lane / 8) * 2) + (lane % 2));
    REQUIRE_DEVICE(result.unit_count() == 4);
    REQUIRE_DEVICE(result.unit_rank() == (lane / 2) % 4);
    REQUIRE_DEVICE(result.lane_mask() == cuda::device::lane_mask{0x55u << first});
  }

  // Lanes 0, 8, 16, and 24 form one child with unit ranks 0, 1, 2, and 3.
  const auto every_eighth = coop::binary_partition{[](const auto& prev) {
    return prev.unit_rank() % 8 == 0;
  }};
  const auto split = (every_eighth | coop::group_by{width}).map(cuda::gpu_thread, parent, ThreadsInWarpMappingResult{});
  REQUIRE_DEVICE(split.is_valid());
  REQUIRE_DEVICE(split.group_count() == 8);
  REQUIRE_DEVICE(split.unit_count() == 4);
  if (lane % 8 == 0)
  {
    REQUIRE_DEVICE(split.group_rank() == 0);
    REQUIRE_DEVICE(split.unit_rank() == lane / 8);
    REQUIRE_DEVICE(split.lane_mask() == cuda::device::lane_mask{0x0101'0101u});
  }
}

struct RankLabel
{
  template <class Result>
  __device__ unsigned operator()(const Result& result) const
  {
    return result.unit_rank() % 2;
  }
};

template <class Config>
__device__ void test_other_mappings(Config config)
{
  const coop::this_warp parent{config};

  // Lay out three consecutive groups in one warp: lanes [0, 4), [4, 16), and [16, 32).
  using Prev           = coop::__mapping_result<coop::__static_unit_counts<4, 12, 16>, true, true>;
  const auto lane      = cuda::gpu_thread.rank_as<unsigned>(cuda::warp);
  const unsigned group = lane < 4 ? 0 : (lane < 16 ? 1 : 2);
  constexpr unsigned counts[]{4, 12, 16};
  constexpr unsigned starts[]{0, 4, 16};

  const auto rank = lane - starts[group];
  const auto mask = ((1u << counts[group]) - 1) << starts[group];
  const Prev prev{group, rank, cuda::device::lane_mask{mask}};

  // Split each group into even and odd ranks. The resulting counts are dynamic,
  // but both partitions must use the correct input group's size.
  coop::binary_partition binary{OddRank{}};
  coop::labeled_partition boolean_labels{OddRank{}};
  coop::labeled_partition integer_labels{RankLabel{}};

  const auto binary_result  = binary.map(cuda::gpu_thread, parent, prev);
  const auto boolean_result = boolean_labels.map(cuda::gpu_thread, parent, prev);
  const auto integer_result = integer_labels.map(cuda::gpu_thread, parent, prev);

  static_assert(decltype(binary_result)::static_group_count() == 6);
  static_assert(decltype(boolean_result)::static_group_count() == cuda::std::dynamic_extent);
  static_assert(decltype(integer_result)::static_group_count() == cuda::std::dynamic_extent);

  // Boolean partitions put all false groups before all true groups. Integer labels
  // number groups by their first physical lane instead.
  REQUIRE_DEVICE(binary_result.group_count() == 6);
  REQUIRE_DEVICE(binary_result.group_rank() == group + ((rank % 2) * 3));
  REQUIRE_DEVICE(boolean_result.group_count() == 6);
  REQUIRE_DEVICE(boolean_result.group_rank() == integer_result.group_rank());
  REQUIRE_DEVICE(integer_result.group_count() == 6);
  REQUIRE_DEVICE(integer_result.group_rank() == (group * 2) + (rank % 2));

  REQUIRE_DEVICE(binary_result.unit_count() == counts[group] / 2);
  REQUIRE_DEVICE(boolean_result.unit_count() == counts[group] / 2);
  REQUIRE_DEVICE(integer_result.unit_count() == counts[group] / 2);

  REQUIRE_DEVICE(binary_result.unit_rank() == rank / 2);
  REQUIRE_DEVICE(boolean_result.unit_rank() == rank / 2);
  REQUIRE_DEVICE(integer_result.unit_rank() == rank / 2);

  const auto partition_mask = mask & ((rank % 2) ? 0xaaaaaaaau : 0x55555555u);

  REQUIRE_DEVICE(binary_result.lane_mask() == cuda::device::lane_mask{partition_mask});
  REQUIRE_DEVICE(boolean_result.lane_mask() == binary_result.lane_mask());
  REQUIRE_DEVICE(integer_result.lane_mask() == binary_result.lane_mask());

  // A second mapping consumes a noncontiguous result with dynamic counts.
  const auto split = coop::group_by{cuda::std::cw<2>}.map(cuda::gpu_thread, parent, binary_result);

  REQUIRE_DEVICE(split.group_count() == 16);
  REQUIRE_DEVICE(split.unit_count() == 2);
  REQUIRE_DEVICE(split.unit_rank() == rank / 2 % 2);

  // Keep the first four units of each input group, split into groups of one and three.
  constexpr unsigned new_counts[]{1, 3};
  const auto reshaped = coop::group_as{new_counts}.map(coop::non_exhaustive, cuda::gpu_thread, parent, prev);

  REQUIRE_DEVICE(reshaped.is_valid() == (rank < 4));
  if (reshaped.is_valid())
  {
    REQUIRE_DEVICE(reshaped.group_count() == 6);
    REQUIRE_DEVICE(reshaped.group_rank() == (group * 2) + (rank != 0));
    REQUIRE_DEVICE(reshaped.unit_count() == (rank == 0 ? 1 : 3));
    REQUIRE_DEVICE(reshaped.unit_rank() == (rank == 0 ? 0 : rank - 1));
  }

  // Composition must preserve static metadata while excluding the last two units
  // of each four-unit subgroup.
  const auto composed = (coop::group_by{cuda::std::cw<4>} | coop::take{cuda::std::cw<2>})
                          .map(coop::non_exhaustive, cuda::gpu_thread, parent, prev);

  static_assert(decltype(composed)::static_group_count() == 8);
  static_assert(decltype(composed)::static_unit_count(7) == 2);

  REQUIRE_DEVICE(composed.is_valid() == (rank % 4 < 2));
  if (composed.is_valid())
  {
    REQUIRE_DEVICE(composed.group_rank() == lane / 4);
    REQUIRE_DEVICE(composed.unit_rank() == rank % 4);
  }

  // A pack of equal counts must also work through the uniform group_by path.
  using Uniform = coop::__mapping_result<coop::__static_unit_counts<8, 8, 8, 8>, true, true>;
  const Uniform uniform{lane / 8, lane % 8, cuda::device::lane_mask{0xffu << (lane / 8 * 8)}};
  const auto uniform_split = coop::group_by{cuda::std::cw<4>}.map(cuda::gpu_thread, parent, uniform);

  static_assert(decltype(uniform_split)::static_group_count() == 8);
  static_assert(decltype(uniform_split)::is_always_exhaustive());

  REQUIRE_DEVICE(uniform_split.group_rank() == lane / 4);
  REQUIRE_DEVICE(uniform_split.unit_rank() == lane % 4);
}

struct TestKernel
{
  template <class Config>
  __device__ void operator()(const Config& config)
  {
    test_keep_partial_after_group_as(config, cuda::std::cw<4>);
    test_keep_partial_after_group_as(config, 4u);
    test_keep_partial_after_binary_partition(config, cuda::std::cw<4>);
    test_keep_partial_after_binary_partition(config, 4u);
    test_other_mappings(config);
    test_group_by_after_group_as(config, cuda::std::cw<4>);
    test_group_by_after_group_as(config, 4u);
    test_group_by_after_binary_partition(config, cuda::std::cw<4>);
    test_group_by_after_binary_partition(config, 4u);

    test_per_group_result<0, true, true>();
    test_per_group_result<1, true, false>();
    test_per_group_result<2, false, true>();
    test_per_group_result<2, false, false>();

    // Storage must preserve both exhaustive and contiguous guarantees independently.
    test_result_storage<true, true>();
    test_result_storage<true, false>();
    test_result_storage<false, true>();
    test_result_storage<false, false>();

    // Four divides every input count, for both exhaustive and non-exhaustive mapping.
    test_group_by_counts<4, true, true>(config);
    test_group_by_counts<4, true, false>(config);
    test_group_by_counts<4, false, true>(config);
    test_group_by_counts<4, false, false>(config);

    // Three leaves remainders in the first and last input groups.
    test_group_by_counts<3, true, false>(config);
    test_group_by_counts<3, false, false>(config);

    // Eight produces no subgroup from the first input group.
    test_group_by_counts<8, true, false>(config);
    test_group_by_counts<8, false, false>(config);

    // Thirty-two excludes every unit, yielding zero output groups.
    test_group_by_counts<32, true, false>(config);
    test_group_by_counts<32, false, false>(config);

    // Exercise lane-mask construction without a static contiguity guarantee.
    test_group_by_counts<4, true, true, false>(config);
    test_group_by_counts<3, true, false, false>(config);
  }
};

C2H_TEST("Mapping result with per-group static unit counts", "[group]")
{
  const cuda::stream stream{cuda::devices[0]};

  // Run with both static and runtime block dimensions.
  cuda::launch(stream, cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<32>()), TestKernel{});
  cuda::launch(stream, cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims(32)), TestKernel{});

  stream.sync();
}
