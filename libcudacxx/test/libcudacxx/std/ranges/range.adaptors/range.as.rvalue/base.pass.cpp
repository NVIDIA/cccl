//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr V base() const& requires copy_constructible<V>;
// constexpr V base() &&;

#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"
#include "types.h"

template <class View, class = void>
inline constexpr bool HasBase = false;

template <class View>
inline constexpr bool HasBase<View, cuda::std::void_t<decltype(cuda::std::declval<View>().base())>> = true;

template <class View>
TEST_FUNC constexpr bool hasLValueQualifiedBase(View&& view)
{
  return HasBase<decltype(view)>;
}

// base() const& copies the view, base() && moves it.
template <class View>
using AsRvalue = cuda::std::ranges::as_rvalue_view<View>;

static_assert(!noexcept(cuda::std::declval<const AsRvalue<ThrowingCopyView<int*>>&>().base()));
static_assert(noexcept(cuda::std::declval<AsRvalue<ThrowingCopyView<int*>>>().base()));
static_assert(noexcept(cuda::std::declval<const AsRvalue<ThrowingMoveView<int*>>&>().base()));
static_assert(!noexcept(cuda::std::declval<AsRvalue<ThrowingMoveView<int*>>>().base()));

TEST_FUNC constexpr bool test()
{
  int buf[8] = {1, 2, 3, 4, 5, 6, 7, 8};

  {
    cuda::std::ranges::as_rvalue_view<SimpleView> view(SimpleView{buf, buf + 8});
    assert(view.base().begin_ == buf);
    assert(cuda::std::as_const(view).base().begin_ == buf);
    assert(cuda::std::move(cuda::std::as_const(view)).base().begin_ == buf);
    assert(cuda::std::move(view).base().begin_ == buf);

    static_assert(cuda::std::is_same_v<decltype(view.base()), SimpleView>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::as_const(view).base()), SimpleView>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::move(cuda::std::as_const(view)).base()), SimpleView>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::move(view).base()), SimpleView>);
    static_assert(hasLValueQualifiedBase(view));
  }

  {
    cuda::std::ranges::as_rvalue_view<MoveOnlyView> view(MoveOnlyView{buf, buf + 8});
    static_assert(cuda::std::is_same_v<decltype(cuda::std::move(view).base()), MoveOnlyView>);
    static_assert(!hasLValueQualifiedBase(view));
    assert(cuda::std::move(view).base().begin_ == buf);
  }

  {
    const cuda::std::ranges::as_rvalue_view<SimpleView> view(SimpleView{buf, buf + 8});
    assert(view.base().begin_ == buf);
    assert(cuda::std::move(view).base().begin_ == buf);

    static_assert(cuda::std::is_same_v<decltype(view.base()), SimpleView>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::move(view).base()), SimpleView>);
    static_assert(hasLValueQualifiedBase(view));
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
