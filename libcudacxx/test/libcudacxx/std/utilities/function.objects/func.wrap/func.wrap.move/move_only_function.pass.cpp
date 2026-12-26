//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// Tile code does not support function pointers.

#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/initializer_list>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <nv/target>

#include "count_new.h"
#include "test_macros.h"

using cuda::std::move_only_function;

struct call_counter
{
  int value = 0;
  TEST_HOST_DEVICE_FUNC int add(int n) noexcept
  {
    return value += n;
  }
  TEST_HOST_DEVICE_FUNC int operator()()
  {
    return ++value;
  }
};

struct alignas(64) immovable
{
  int* live;
  int result;
  TEST_HOST_DEVICE_FUNC explicit immovable(int& n)
      : live(&n)
      , result(1)
  {
    ++*live;
  }
  TEST_HOST_DEVICE_FUNC immovable(cuda::std::initializer_list<int> values, int& n)
      : live(&n)
      , result(0)
  {
    ++*live;
    for (int value : values)
    {
      result += value;
    }
  }
  immovable(immovable&&) = delete;
  TEST_HOST_DEVICE_FUNC ~immovable()
  {
    --*live;
  }
  TEST_HOST_DEVICE_FUNC int operator()() const
  {
    assert(reinterpret_cast<cuda::std::uintptr_t>(this) % alignof(immovable) == 0);
    return result;
  }
};

struct move_only
{
  int* live;
  TEST_HOST_DEVICE_FUNC explicit move_only(int& n)
      : live(&n)
  {
    ++*live;
  }
  TEST_HOST_DEVICE_FUNC move_only(move_only&& other) noexcept
      : live(other.live)
  {
    ++*live;
  }
  TEST_HOST_DEVICE_FUNC ~move_only()
  {
    --*live;
  }
  TEST_HOST_DEVICE_FUNC int operator()()
  {
    return 42;
  }
};

struct consume
{
  TEST_HOST_DEVICE_FUNC int operator()(move_only value) const
  {
    return value();
  }
};

TEST_HOST_DEVICE_FUNC int twice(int i) noexcept
{
  return 2 * i;
}

TEST_HOST_DEVICE_FUNC void test_empty()
{
  move_only_function<int(int)> empty;
  assert(!empty && empty == nullptr && nullptr == empty);
  int (*ptr)(int)                            = nullptr;
  move_only_function<int(int)> null_function = ptr;
  assert(!null_function);

  int call_counter::* member                          = nullptr;
  move_only_function<int&(call_counter&)> null_member = member;
  assert(!null_member);
  move_only_function<int() const noexcept> source = nullptr;
  move_only_function<long()> target               = cuda::std::move(source);
  assert(!target);

  empty = twice;
  assert(empty != nullptr && nullptr != empty);
  assert(empty(4) == 8);
  empty = nullptr;
  assert(!empty);
}

TEST_HOST_DEVICE_FUNC void test_invocation()
{
  call_counter c;
  move_only_function<int&(call_counter&)> get              = &call_counter::value;
  get(c)                                                   = 4;
  move_only_function<int(call_counter&, int) noexcept> add = &call_counter::add;
  assert(add(c, 3) == 7);
  move_only_function<void()> discard = cuda::std::ref(c);
  discard();
  assert(c.value == 8);

  int live                               = 0;
  move_only_function<int(move_only)> use = consume{};
  assert(use(move_only{live}) == 42);
  assert(live == 0);
}

TEST_HOST_DEVICE_FUNC void test_lifetime()
{
  int live = 0;
  {
    move_only_function<int()> small = move_only{live};
    assert(live == 1 && small() == 42);
    move_only_function<int()> indirect{cuda::std::in_place_type<immovable>, {1, 2, 3}, live};
    assert(live == 2 && indirect() == 6);

    swap(small, indirect);
    assert(live == 2 && small() == 6 && indirect() == 42);
    move_only_function<int()> moved{cuda::std::move(small)};
    assert(live == 2 && moved() == 6);
    moved = cuda::std::move(indirect);
    assert(live == 1 && moved() == 42);
    moved.swap(moved);
    assert(live == 1 && moved() == 42);
    moved = nullptr;
    assert(live == 0);
    moved = move_only_function<int()>{cuda::std::in_place_type<immovable>, live};
    assert(live == 1 && moved() == 1);
  }
  assert(live == 0);
}

#if TEST_HAS_EXCEPTIONS()
struct alignas(64) throws_on_copy
{
  throws_on_copy() = default;
  throws_on_copy(const throws_on_copy&)
  {
    TEST_THROW(7);
  }
  int operator()() const
  {
    return 2;
  }
};

void test_exception()
{
  move_only_function<int()> f = call_counter{};
  throws_on_copy t;
  globalMemCounter.reset();
  try
  {
    f = t;
    assert(false);
  }
  catch (int n)
  {
    assert(n == 7);
  }
  assert(globalMemCounter.checkOutstandingNewEq(0));
  assert(f() == 1);
}
#endif // TEST_HAS_EXCEPTIONS()

int main(int, char**)
{
  test_empty();
  test_invocation();
  test_lifetime();
#if TEST_HAS_EXCEPTIONS()
  NV_IF_TARGET(NV_IS_HOST, (test_exception();))
#endif // TEST_HAS_EXCEPTIONS()
  return 0;
}
