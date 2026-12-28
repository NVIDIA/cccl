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
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cstddef>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include "../group_testing.h"

template <unsigned ExpectedId,
          cuda::std::size_t ExpectedCount,
          class Owner,
          unsigned Id,
          cuda::std::size_t Count,
          class PackedIds>
__device__ void
check_barrier(const Owner& owner, const coop::__interwarp_synchronizer_instance<Id, Count, PackedIds>& instance)
{
  static_assert(Id == ExpectedId);
  static_assert(Count == ExpectedCount);
  using Operands = cuda::std::array<unsigned, 2>;
  REQUIRE_DEVICE(
    cuda::std::bit_cast<Operands>(instance) == cuda::std::bit_cast<Operands>(owner.__synchronizer_instance()));
}

using warp_instance = coop::level_synchronizer::__synchronizer_instance<cuda::warp_level>;

struct custom_instance : warp_instance
{
  unsigned* calls;

  __device__ static constexpr bool provides_specialization()
  {
    return true;
  }

  template <class MappingResult>
  __device__ warp_instance specialize(cuda::std::type_identity<MappingResult>) const
  {
    static_assert(MappingResult::static_unit_count() == 1);
    static_assert(MappingResult::static_group_rank() < 4);
    ++*calls;
    return {};
  }

  template <class MappingResult, class Hierarchy>
  __device__ void deinit(const MappingResult&, const Hierarchy&)
  {
    ++*calls;
  }
};

struct derived_instance : custom_instance
{
  __device__ static constexpr bool provides_specialization()
  {
    return false;
  }

  template <class Hierarchy>
  __device__ void do_sync(const Hierarchy& hierarchy) const
  {
    *calls += 2;
    warp_instance::do_sync(hierarchy);
  }
};

template <class Instance>
struct custom_synchronizer
{
  unsigned* calls;

  template <class Unit, class Parent, class MappingResult>
  __device__ Instance make_instance(const Unit&, const Parent&, const MappingResult&) const
  {
    Instance instance{};
    instance.calls = calls;
    return instance;
  }
};

template <class Instance, class Block>
__device__ void test_custom(const Block& block)
{
  unsigned calls           = 0;
  constexpr bool inherited = cuda::std::is_same_v<Instance, derived_instance>;
  {
    const coop::generic_group group{
      cuda::warp, block, coop::group_by{cuda::std::cw<1>}, custom_synchronizer<Instance>{&calls}};
    const coop::group_view threads{cuda::gpu_thread, group};
    threads.dispatch(coop::by_group_rank, [&](auto view) {
      // An inherited hook would discard the derived do_sync implementation.
      using Expected = cuda::std::conditional_t<inherited, derived_instance, warp_instance>;
      static_assert(cuda::std::is_same_v<typename decltype(view)::__synchronizer_instance_type, Expected>);
      view.sync();
    });
    REQUIRE_DEVICE(calls == (inherited ? 2 : 1));
  }
  REQUIRE_DEVICE(calls == (inherited ? 3 : 2));
}

struct specialize_kernel
{
  template <class Config>
  __device__ void operator()(Config config) const
  {
    const coop::this_block block{config};
    test_custom<custom_instance>(block);
    test_custom<derived_instance>(block);

    const coop::group_as mapping{cuda::std::index_sequence<1, 2, 1>{}};
    const coop::interwarp_synchronizer sync{cuda::std::index_sequence<7, 5, 3>{}};
    constexpr auto dynamic_id = coop::__dynamic_interwarp_barrier_id;
    {
      const coop::generic_group group{cuda::warp, block, mapping, sync};
      auto token = group.dispatch(coop::by_group_rank, [&](auto view) {
        constexpr auto rank  = view.static_rank(coop::parent_group);
        constexpr auto id    = 7u - 2u * rank;
        constexpr auto count = rank == 1 ? 64 : 32;
        static_assert(coop::group<decltype(view)>);
        static_assert(
          cuda::std::is_same_v<typename decltype(view)::arrival_token, typename decltype(group)::arrival_token>);
        check_barrier<id, count>(group, view.__synchronizer_instance());
        view.wait(group.arrive());

        // A virtual subgroup has a local rank and still synchronizes the whole owner.
        const coop::virtual_group warps{cuda::warp, view, coop::group_by{cuda::std::cw<1>}};
        warps.dispatch(coop::by_group_rank, [&](auto child) {
          check_barrier<id, count>(group, child.__synchronizer_instance());
          child.sync();
        });
        return view.arrive();
      });
      group.wait(cuda::std::move(token));

      // Only the two-warp group has a unique size. A thread view must preserve the owner's barrier count.
      const coop::group_view threads{cuda::gpu_thread, group};
      threads.dispatch(coop::by_unit_count, [&](auto view) {
        constexpr auto count = cuda::gpu_thread.static_count(view);
        static_assert(view.static_rank(coop::parent_group) == cuda::std::dynamic_extent);
        check_barrier<count == 64 ? 5u : dynamic_id, count>(group, view.__synchronizer_instance());
        view.sync();
        view.dispatch(coop::by_group_rank, [&](auto ranked) {
          constexpr auto rank = ranked.static_rank(coop::parent_group);
          if constexpr (count == (rank == 1 ? 64 : 32))
          {
            check_barrier<7u - 2u * rank, count>(group, ranked.__synchronizer_instance());
            ranked.sync();
          }
        });
      });
    }
    block.sync();

    // Without owner dispatch, even a known child rank cannot select a barrier ID.
    {
      const coop::generic_group group{cuda::warp, block, coop::group_by{cuda::std::cw<2>}, sync};
      const coop::virtual_group warps{cuda::warp, group, coop::group_by{cuda::std::cw<1>}};
      warps.dispatch(coop::by_group_rank, [&](auto child) {
        check_barrier<dynamic_id, 64>(group, child.__synchronizer_instance());
        child.sync();
      });
    }
    block.sync();

    // Empty partitions still occupy their original ID slots. The empty arm instantiates a zero-group child.
    {
      const coop::generic_group group{cuda::warp, block, coop::group_as{cuda::std::index_sequence<0, 2, 2>{}}, sync};
      group.dispatch(coop::by_group_rank, [&](auto view) {
        constexpr auto rank = view.static_rank(coop::parent_group);
        const coop::group_view threads{cuda::gpu_thread, view};
        check_barrier<7u - 2u * rank, rank == 0 ? 0 : 64>(group, threads.__synchronizer_instance());
        const coop::virtual_group warps{cuda::warp, view, coop::group_by{cuda::std::cw<1>}};
        REQUIRE_DEVICE(rank != 0);
        warps.sync();
      });
    }
    block.sync();

    // The two barrier operands can become static independently.
    {
      const cuda::std::array ids{7, 5, 3};
      const coop::generic_group group{cuda::warp, block, mapping, coop::interwarp_synchronizer{ids}};
      group.dispatch(coop::by_group_rank, [&](auto view) {
        constexpr auto count = view.static_rank(coop::parent_group) == 1 ? 64 : 32;
        check_barrier<dynamic_id, count>(group, view.__synchronizer_instance());
        view.sync();
      });
    }
    block.sync();
    {
      const cuda::std::array counts{1, 2, 1};
      const coop::generic_group group{cuda::warp, block, coop::group_as{counts}, sync};
      group.dispatch(coop::by_group_rank, [&](auto view) {
        constexpr auto id = 7u - 2u * view.static_rank(coop::parent_group);
        check_barrier<id, cuda::std::dynamic_extent>(group, view.__synchronizer_instance());
        view.sync();
      });
    }
  }
};

C2H_TEST("Dispatch specializes interwarp barrier operands", "[group][dispatch]")
{
  const cuda::stream stream{cuda::devices[0]};
  cuda::launch(stream, cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<128>()), specialize_kernel{});
  stream.sync();
}
