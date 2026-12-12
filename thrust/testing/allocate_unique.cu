// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <thrust/allocate_unique.h>

#include <cstddef>
#include <memory>
#include <utility>

#include <unittest/unittest.h>

// An allocator without the rebind member, which std::allocator does not have since C++20 either
template <typename T>
struct minimal_allocator
{
  using value_type = T;

  static inline std::size_t last_deallocated = 0;

  minimal_allocator() = default;

  template <typename U>
  minimal_allocator(const minimal_allocator<U>&) noexcept
  {}

  T* allocate(std::size_t n)
  {
    return std::allocator<T>{}.allocate(n);
  }

  void deallocate(T* p, std::size_t n) noexcept
  {
    last_deallocated = n;
    std::allocator<T>{}.deallocate(p, n);
  }

  friend bool operator==(const minimal_allocator&, const minimal_allocator&)
  {
    return true;
  }

  friend bool operator!=(const minimal_allocator&, const minimal_allocator&)
  {
    return false;
  }
};

template <typename Allocator>
void test_allocate_unique_with(const Allocator& alloc)
{
  auto obj = thrust::allocate_unique<int>(alloc, 42);
  REQUIRE(*obj == 42);

  auto array = thrust::allocate_unique_n<int>(alloc, 3, 7);
  REQUIRE(array[0] == 7);
  REQUIRE(array[2] == 7);

  auto uninit_obj = thrust::uninitialized_allocate_unique<int>(alloc);
  REQUIRE(uninit_obj != nullptr);

  auto uninit_array = thrust::uninitialized_allocate_unique_n<int>(alloc, 3);
  REQUIRE(uninit_array != nullptr);
}

TEST_CASE("TestAllocateUniqueStdAllocator", "[allocate_unique]")
{
  test_allocate_unique_with(std::allocator<int>{});
}

TEST_CASE("TestAllocateUniqueAllocatorWithoutRebind", "[allocate_unique]")
{
  test_allocate_unique_with(minimal_allocator<int>{});

  minimal_allocator<int>::last_deallocated = 0;
  {
    auto array = thrust::allocate_unique_n<int>(minimal_allocator<int>{}, 5, 1);
  }
  REQUIRE(minimal_allocator<int>::last_deallocated == 5);
}

TEST_CASE("TestArrayAllocatorDeleteConversion", "[allocate_unique]")
{
  using from_delete = thrust::array_allocator_delete<int, minimal_allocator<int>>;
  using to_delete   = thrust::array_allocator_delete<long, minimal_allocator<long>>;

  const from_delete from(minimal_allocator<int>{}, 3);
  to_delete copied(from);
  to_delete moved(from_delete(minimal_allocator<int>{}, 4));

  minimal_allocator<long>::last_deallocated = 0;
  copied(minimal_allocator<long>{}.allocate(3));
  REQUIRE(minimal_allocator<long>::last_deallocated == 3);

  moved(minimal_allocator<long>{}.allocate(4));
  REQUIRE(minimal_allocator<long>::last_deallocated == 4);

  moved = from;
  moved(minimal_allocator<long>{}.allocate(3));
  REQUIRE(minimal_allocator<long>::last_deallocated == 3);

  moved = from_delete(minimal_allocator<int>{}, 2);
  moved(minimal_allocator<long>{}.allocate(2));
  REQUIRE(minimal_allocator<long>::last_deallocated == 2);
}
