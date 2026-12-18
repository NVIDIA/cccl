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
#include <cuda/hierarchy>

#include "test_macros.h"

namespace coop = cuda::__coop;

struct GroupBase
{
  using unit_level     = cuda::thread_level;
  using boundary_level = cuda::block_level;
  using hierarchy_type = cuda::hierarchy<unit_level, decltype(cuda::block_dims<32>())>;
  using arrival_token  = coop::disabled_arrival_token;

  TEST_DEVICE_FUNC hierarchy_type hierarchy() const;
  TEST_DEVICE_FUNC void sync() const;
  TEST_DEVICE_FUNC void sync(coop::aligned_t) const;

  TEST_DEVICE_FUNC static constexpr bool is_always_contiguous()
  {
    return true;
  }
};

struct RuntimeProperty : GroupBase
{
  TEST_DEVICE_FUNC static bool provides_arrive_wait();
};

struct NonStaticProperty : GroupBase
{
  TEST_DEVICE_FUNC constexpr bool provides_arrive_wait() const
  {
    return false;
  }
};

// GCC 7 treats 0 and false as the same template argument for a template <auto> parameter.
struct NonBoolProperty : GroupBase
{
  TEST_DEVICE_FUNC static constexpr int provides_arrive_wait()
  {
    return 0;
  }
};

template <bool Provides>
struct SyncOnly : GroupBase
{
  TEST_DEVICE_FUNC static constexpr bool provides_arrive_wait()
  {
    return Provides;
  }
};

struct PrivateToken : SyncOnly<false>
{
private:
  using SyncOnly<false>::arrival_token;
};

template <class Token>
struct SyncOnlyWithToken : SyncOnly<false>
{
  using arrival_token = Token;
};

struct RuntimeContiguity : SyncOnly<false>
{
  TEST_DEVICE_FUNC static bool is_always_contiguous();
};

struct DisabledArrive : SyncOnly<false>
{
  template <bool Enabled = false>
  TEST_DEVICE_FUNC auto arrive() const
  {
    static_assert(Enabled, "A group that disables arrive/wait must not instantiate arrive()");
  }
};

static_assert(!coop::group<GroupBase>);
static_assert(!coop::group<RuntimeProperty>);
static_assert(!coop::group<RuntimeContiguity>);
static_assert(!coop::group<NonStaticProperty>);
static_assert(!coop::group<NonBoolProperty>);
static_assert(coop::group<SyncOnly<false>>);
static_assert(!coop::group<PrivateToken>);
static_assert(!coop::group<SyncOnlyWithToken<void>>);
static_assert(!coop::group<SyncOnlyWithToken<int>>);
static_assert(coop::group<DisabledArrive>);
static_assert(!coop::group<SyncOnly<true>>);

template <class Token>
struct GroupWithToken : SyncOnly<true>
{
  using arrival_token = Token;

  TEST_DEVICE_FUNC arrival_token arrive() const;
  TEST_DEVICE_FUNC arrival_token arrive(coop::aligned_t) const;
  TEST_DEVICE_FUNC void wait(arrival_token&&) const;
  TEST_DEVICE_FUNC void wait(coop::aligned_t, arrival_token&&) const;
};

struct MoveOnlyToken
{
  MoveOnlyToken(MoveOnlyToken&&)            = default;
  MoveOnlyToken& operator=(MoveOnlyToken&&) = default;
};

struct IncompleteToken;

struct NoMoveConstructor
{
  NoMoveConstructor(NoMoveConstructor&&)            = delete;
  NoMoveConstructor& operator=(NoMoveConstructor&&) = default;
};

struct ExplicitMoveConstructor
{
  explicit ExplicitMoveConstructor(ExplicitMoveConstructor&&)   = default;
  ExplicitMoveConstructor& operator=(ExplicitMoveConstructor&&) = default;
};

struct NoMoveAssignment
{
  NoMoveAssignment(NoMoveAssignment&&)            = default;
  NoMoveAssignment& operator=(NoMoveAssignment&&) = delete;
};

struct WrongAssignmentResult
{
  WrongAssignmentResult(WrongAssignmentResult&&) = default;
  TEST_DEVICE_FUNC void operator=(WrongAssignmentResult&&) noexcept;
};

struct NoDestructor
{
  ~NoDestructor() = delete;
};

static_assert(coop::group<GroupWithToken<int>>);
static_assert(!coop::group<GroupWithToken<coop::disabled_arrival_token>>);
static_assert(!coop::group<GroupWithToken<int&>>);
static_assert(!coop::group<GroupWithToken<IncompleteToken>>);
static_assert(!coop::group<GroupWithToken<NoMoveConstructor>>);
static_assert(!coop::group<GroupWithToken<ExplicitMoveConstructor>>);
static_assert(!coop::group<GroupWithToken<NoMoveAssignment>>);
static_assert(!coop::group<GroupWithToken<WrongAssignmentResult>>);
static_assert(!coop::group<GroupWithToken<NoDestructor>>);

using CompleteGroup = GroupWithToken<MoveOnlyToken>;

struct MissingAlignedArrive : CompleteGroup
{
  TEST_DEVICE_FUNC arrival_token arrive() const;
};

struct MissingAlignedWait : CompleteGroup
{
  TEST_DEVICE_FUNC void wait(arrival_token&&) const;
};

struct WrongToken : CompleteGroup
{
  using arrival_token = int;
};

struct WrongWaitResult : CompleteGroup
{
  using CompleteGroup::wait;
  TEST_DEVICE_FUNC int wait(arrival_token&&) const;
};

static_assert(coop::group<CompleteGroup>);
static_assert(!coop::group<MissingAlignedArrive>);
static_assert(!coop::group<MissingAlignedWait>);
static_assert(!coop::group<WrongToken>);
static_assert(!coop::group<WrongWaitResult>);

int main(int, char**)
{
  return 0;
}
