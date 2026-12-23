//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// owning_view() requires default_initializable<R> = default;
// constexpr owning_view(R&& t);

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

struct DefaultConstructible
{
  int i;
  TEST_FUNC constexpr explicit DefaultConstructible(int j = 42) noexcept(false)
      : i(j)
  {}
  TEST_FUNC int* begin() const;
  TEST_FUNC int* end() const;
};

struct NotDefaultConstructible
{
  int i;
  TEST_FUNC constexpr explicit NotDefaultConstructible(int j) noexcept(false)
      : i(j)
  {}
  TEST_FUNC int* begin() const;
  TEST_FUNC int* end() const;
};

struct MoveChecker
{
  int i;
  TEST_FUNC constexpr explicit MoveChecker(int j)
      : i(j)
  {}
  TEST_FUNC constexpr MoveChecker(MoveChecker&& v)
      : i(cuda::std::exchange(v.i, -1))
  {}
  TEST_FUNC MoveChecker& operator=(MoveChecker&&);
  TEST_FUNC int* begin() const;
  TEST_FUNC int* end() const;
};

struct NoexceptChecker
{
  TEST_FUNC int* begin() const;
  TEST_FUNC int* end() const;
};

TEST_FUNC constexpr bool test()
{
  {
    using OwningView = cuda::std::ranges::owning_view<DefaultConstructible>;
    static_assert(cuda::std::is_constructible_v<OwningView>);
    static_assert(cuda::std::default_initializable<OwningView>);
    static_assert(cuda::std::movable<OwningView>);
    static_assert(cuda::std::is_trivially_move_constructible_v<OwningView>);
    static_assert(cuda::std::is_trivially_move_assignable_v<OwningView>);
    static_assert(!cuda::std::is_copy_constructible_v<OwningView>);
    static_assert(!cuda::std::is_copy_assignable_v<OwningView>);
    static_assert(!cuda::std::is_constructible_v<OwningView, int>);
    static_assert(!cuda::std::is_constructible_v<OwningView, DefaultConstructible&>);
    static_assert(cuda::std::is_constructible_v<OwningView, DefaultConstructible&&>);
    static_assert(!cuda::std::is_convertible_v<int, OwningView>);
    static_assert(cuda::std::is_convertible_v<DefaultConstructible&&, OwningView>);
    {
      OwningView ov;
      assert(ov.base().i == 42);
    }
    {
      OwningView ov = OwningView(DefaultConstructible(1));
      assert(ov.base().i == 1);
    }
  }
  {
    using OwningView = cuda::std::ranges::owning_view<NotDefaultConstructible>;
    static_assert(!cuda::std::is_constructible_v<OwningView>);
    static_assert(!cuda::std::default_initializable<OwningView>);
    static_assert(cuda::std::movable<OwningView>);
    static_assert(cuda::std::is_trivially_move_constructible_v<OwningView>);
    static_assert(cuda::std::is_trivially_move_assignable_v<OwningView>);
    static_assert(!cuda::std::is_copy_constructible_v<OwningView>);
    static_assert(!cuda::std::is_copy_assignable_v<OwningView>);
    static_assert(!cuda::std::is_constructible_v<OwningView, int>);
    static_assert(!cuda::std::is_constructible_v<OwningView, NotDefaultConstructible&>);
    static_assert(cuda::std::is_constructible_v<OwningView, NotDefaultConstructible&&>);
    static_assert(!cuda::std::is_convertible_v<int, OwningView>);
    static_assert(cuda::std::is_convertible_v<NotDefaultConstructible&&, OwningView>);
    {
      OwningView ov = OwningView(NotDefaultConstructible(1));
      assert(ov.base().i == 1);
    }
  }
  {
    using OwningView = cuda::std::ranges::owning_view<MoveChecker>;
    static_assert(!cuda::std::is_constructible_v<OwningView>);
    static_assert(!cuda::std::default_initializable<OwningView>);
    static_assert(cuda::std::movable<OwningView>);
    static_assert(!cuda::std::is_trivially_move_constructible_v<OwningView>);
    static_assert(!cuda::std::is_trivially_move_assignable_v<OwningView>);
    static_assert(!cuda::std::is_copy_constructible_v<OwningView>);
    static_assert(!cuda::std::is_copy_assignable_v<OwningView>);
    static_assert(!cuda::std::is_constructible_v<OwningView, int>);
    static_assert(!cuda::std::is_constructible_v<OwningView, MoveChecker&>);
    static_assert(cuda::std::is_constructible_v<OwningView, MoveChecker&&>);
    static_assert(!cuda::std::is_convertible_v<int, OwningView>);
    static_assert(cuda::std::is_convertible_v<MoveChecker&&, OwningView>);
    {
      // Check that the constructor does indeed move from the target object.
      auto m        = MoveChecker(42);
      OwningView ov = OwningView(cuda::std::move(m));
      assert(ov.base().i == 42);
      assert(m.i == -1);
    }
  }
  {
    // Check that the defaulted constructors are (not) noexcept when appropriate.

    static_assert(cuda::std::is_nothrow_constructible_v<NoexceptChecker>); // therefore,
    static_assert(cuda::std::is_nothrow_constructible_v<cuda::std::ranges::owning_view<NoexceptChecker>>);

#if !TEST_COMPILER(GCC, <, 9) && !TEST_COMPILER(MSVC)
    static_assert(!cuda::std::is_nothrow_constructible_v<DefaultConstructible>); // therefore,
#endif // !TEST_COMPILER(GCC, <, 9) && !TEST_COMPILER(MSVC)
#if !TEST_CUDA_COMPILER(NVCC) && !TEST_CUDA_COMPILER(NVRTC) // nvbug3910409
    static_assert(!cuda::std::is_nothrow_constructible_v<cuda::std::ranges::owning_view<DefaultConstructible>>);
#endif // !TEST_CUDA_COMPILER(NVCC) && !TEST_CUDA_COMPILER(NVRTC)

    static_assert(cuda::std::is_nothrow_move_constructible_v<NoexceptChecker>); // therefore,
    static_assert(cuda::std::is_nothrow_move_constructible_v<cuda::std::ranges::owning_view<NoexceptChecker>>);
    static_assert(!cuda::std::is_nothrow_move_constructible_v<MoveChecker>); // therefore,
    static_assert(!cuda::std::is_nothrow_move_constructible_v<cuda::std::ranges::owning_view<MoveChecker>>);
  }
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
