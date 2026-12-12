//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef COMMON_GROUP_CUH
#define COMMON_GROUP_CUH

#include <cuda/atomic>
#include <cuda/barrier>
#include <cuda/hierarchy>
#include <cuda/std/atomic>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/warp>

#include <cuda/experimental/coop/group>

#include "testing.cuh"

// A borrowed view that requires mutable access to obtain its iterators.
template <class T>
struct NonConstView : cuda::std::ranges::view_base
{
  T* values;
  cuda::std::size_t count;

  __host__ __device__ constexpr NonConstView(T* data, cuda::std::size_t size)
      : values{data}
      , count{size}
  {}

  __host__ __device__ constexpr T* begin()
  {
    return values;
  }

  __host__ __device__ constexpr T* end()
  {
    return values + count;
  }
};

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

template <class T>
inline constexpr bool enable_borrowed_range<NonConstView<T>> = true;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

template <class Mapping, class, class... Args>
inline constexpr bool can_map_group_impl = false;

template <class Mapping, class... Args>
inline constexpr bool can_map_group_impl<
  Mapping,
  cuda::std::void_t<decltype(cuda::std::declval<Mapping&>().map(cuda::std::declval<const Args&>()...))>,
  Args...> = true;

template <class Mapping, class... Args>
inline constexpr bool can_map_group = can_map_group_impl<Mapping, void, Args...>;

template <class Synchronizer, class Unit, class Parent, class Result, class = void>
inline constexpr bool can_make_synchronizer_instance = false;

template <class Synchronizer, class Unit, class Parent, class Result>
inline constexpr bool can_make_synchronizer_instance<
  Synchronizer,
  Unit,
  Parent,
  Result,
  cuda::std::void_t<decltype(cuda::std::declval<Synchronizer&>().make_instance(
    cuda::std::declval<const Unit&>(), cuda::std::declval<const Parent&>(), cuda::std::declval<const Result&>()))>> =
  true;

template <class Group, class... Args>
_CCCL_CONCEPT can_arrive =
  _CCCL_REQUIRES_EXPR((Group, variadic Args), const Group& group)(group.arrive(cuda::std::declval<Args>()...));

template <class Group, class... Args>
_CCCL_CONCEPT can_arrive_only = _CCCL_REQUIRES_EXPR((Group, variadic Args), const Group& group)(
  _Same_as(void) group.arrive_only(cuda::std::declval<Args>()...));

template <class Group, class... Args>
_CCCL_CONCEPT can_wait =
  _CCCL_REQUIRES_EXPR((Group, variadic Args), const Group& group)(group.wait(cuda::std::declval<Args>()...));

template <bool Expected, class Group>
__device__ void check_arrive_wait(const Group&)
{
  using Aligned = const cudax::coop::aligned_t&;
  using Token   = typename Group::arrival_token;
  static_assert(cuda::std::is_same_v<decltype(Group::provides_arrive_wait()), bool>);
  static_assert(Group::provides_arrive_wait() == Expected);
  static_assert(cuda::std::is_void_v<Token> == !Expected);
  static_assert(can_arrive<Group> == Expected);
  static_assert(can_arrive<Group, Aligned> == Expected);
  static_assert(can_arrive_only<Group> == Expected);
  static_assert(can_arrive_only<Group, Aligned> == Expected);
  static_assert(can_wait<Group, Token> == Expected);
  static_assert(can_wait<Group, Aligned, Token> == Expected);
  static_assert(!can_wait<Group, Token, Aligned>);
  static_assert(!can_wait<Group, Group>);
  static_assert(!can_wait<Group, Aligned, Group>);
  if constexpr (Expected)
  {
    static_assert(!can_wait<Group, Token&>);
    static_assert(!can_wait<Group, Aligned, Token&>);
    static_assert(cuda::std::is_move_constructible_v<Token>);
    static_assert(cuda::std::is_move_assignable_v<Token>);
    static_assert(cuda::std::is_destructible_v<Token>);
  }
}

template <bool Expected, class Group>
__device__ void test_group_synchronization(const Group& group)
{
  check_arrive_wait<Expected>(group);
  group.sync();
  group.sync(cudax::coop::aligned);
  if constexpr (Group::provides_arrive_wait())
  {
    group.wait(group.arrive());
    group.wait(cudax::coop::aligned, group.arrive(cudax::coop::aligned));
  }
}

// global_barriers_storage is mutable device state. The unnamed namespace gives each
// translation unit its own barrier storage; sharing one copy across translation units
// would change the synchronization behavior of the tests.
// NOLINTNEXTLINE(misc-anonymous-namespace-in-header)
namespace
{
template <class Level>
inline constexpr auto minimum_thread_scope_for_v = cuda::thread_scope{};
template <>
inline constexpr auto minimum_thread_scope_for_v<cuda::thread_level> = cuda::thread_scope_thread;
template <>
inline constexpr auto minimum_thread_scope_for_v<cuda::warp_level> = cuda::thread_scope_block;
template <>
inline constexpr auto minimum_thread_scope_for_v<cuda::block_level> = cuda::thread_scope_block;
// todo(dabayer): Set the minimum thread scope for cluster level to thread_scope_cluster once it's supported with
// cuda::barrier.
template <>
inline constexpr auto minimum_thread_scope_for_v<cuda::cluster_level> = cuda::thread_scope_device;
template <>
inline constexpr auto minimum_thread_scope_for_v<cuda::grid_level> = cuda::thread_scope_device;

template <class T, cuda::std::size_t Id>
__device__ T global_barriers_storage;

//! @brief Returns a reference to N cuda::barrier objects with the thread scope required by the hierarchy level.
//!        Allocates in suitable address space (shared or device memory). Id can be used to create unique object.
template <cuda::std::size_t N, cuda::std::size_t Id = 0, class Level>
__device__ auto& get_barriers(const Level&) noexcept
{
  constexpr auto thread_scope = minimum_thread_scope_for_v<Level>;

  using Barrier         = cuda::barrier<thread_scope>;
  using BarriersStorage = cuda::std::aligned_storage_t<N * sizeof(Barrier), alignof(Barrier)>;

  if constexpr (cuda::std::is_same_v<Level, cuda::thread_level> || cuda::std::is_same_v<Level, cuda::warp_level>
                || cuda::std::is_same_v<Level, cuda::block_level>)
  {
    __shared__ BarriersStorage shared_barriers_storage;
    return reinterpret_cast<Barrier(&)[N]>(shared_barriers_storage);
  }
  else
  {
    return reinterpret_cast<Barrier(&)[N]>(global_barriers_storage<BarriersStorage, Id>);
  }
}

struct ThreadsInWarpMappingResult
{
  __device__ static constexpr ::cuda::std::size_t static_group_count()
  {
    return 1;
  }

  __device__ unsigned group_count() const
  {
    return 1;
  }

  __device__ static constexpr cuda::std::size_t static_group_rank()
  {
    return 0;
  }

  __device__ unsigned group_rank() const
  {
    return 0;
  }

  __device__ static constexpr ::cuda::std::size_t static_unit_count()
  {
    return 32;
  }

  __device__ static constexpr bool has_uniform_static_unit_count()
  {
    return true;
  }

  __device__ static constexpr cuda::std::size_t static_unit_count(cuda::std::size_t)
  {
    return 32;
  }

  __device__ unsigned unit_count() const
  {
    return 32;
  }

  __device__ unsigned unit_rank() const
  {
    return cuda::gpu_thread.rank_as<unsigned>(cuda::warp);
  }

  __device__ cuda::device::lane_mask lane_mask() const noexcept
  {
    return cuda::device::lane_mask::all();
  }

  __device__ bool is_valid() const
  {
    return true;
  }

  __device__ static constexpr bool is_always_exhaustive() noexcept
  {
    return true;
  }

  __device__ static constexpr bool is_always_contiguous() noexcept
  {
    return true;
  }
};
} // namespace

#endif // COMMON_GROUP_CUH
