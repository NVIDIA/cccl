//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// cuda::std::views::as_rvalue

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"
#include "types.h"

template <class View, class T>
_CCCL_CONCEPT CanBePiped =
  _CCCL_REQUIRES_EXPR((View, T), View&& view, T&& t)((cuda::std::forward<View>(view) | cuda::std::forward<T>(t)));

// views::as_rvalue is noexcept if it does not call a copy or move constructor of the view that may throw.
using MoveIter = cuda::std::move_iterator<int*>;

static_assert(noexcept(cuda::std::views::as_rvalue(cuda::std::declval<SimpleView&>())));
static_assert(noexcept(cuda::std::views::as_rvalue(cuda::std::declval<ThrowingCopyView<int*>>())));
static_assert(noexcept(cuda::std::views::as_rvalue(cuda::std::declval<MoveIterView&>())));
static_assert(noexcept(cuda::std::views::as_rvalue(cuda::std::declval<ThrowingCopyView<MoveIter>>())));
static_assert(!noexcept(cuda::std::views::as_rvalue(cuda::std::declval<ThrowingCopyView<int*>&>())));
static_assert(!noexcept(cuda::std::views::as_rvalue(cuda::std::declval<ThrowingMoveView<int*>&>())));
static_assert(!noexcept(cuda::std::views::as_rvalue(cuda::std::declval<ThrowingMoveView<int*>>())));
static_assert(!noexcept(cuda::std::views::as_rvalue(cuda::std::declval<ThrowingCopyView<MoveIter>&>())));
static_assert(!noexcept(cuda::std::views::as_rvalue(cuda::std::declval<ThrowingMoveView<MoveIter>>())));

TEST_FUNC TEST_CONSTEXPR_CXX20 bool test()
{
  int buf[] = {1, 2, 3};

  // views::as_rvalue(r) is equivalent to views::all(r) if the elements of r are already rvalues
  {
    {
      MoveIterView view(buf, buf + 3);
      decltype(auto) result = cuda::std::views::as_rvalue(view);
      static_assert(cuda::std::same_as<decltype(result), MoveIterView>);
      assert(result.begin_ == buf);
      assert(result.end_ == buf + 3);
    }
    {
      using Subrange = cuda::std::ranges::subrange<rvalue_iterator<int>>;
      Subrange sr(rvalue_iterator<int>(buf), rvalue_iterator<int>(buf + 3));
      decltype(auto) result = cuda::std::views::as_rvalue(sr);
      static_assert(cuda::std::same_as<decltype(result), Subrange>);
      assert(result.begin() == rvalue_iterator<int>(buf));
    }
    {
      // A transform_view that yields prvalues already yields rvalues.
      SimpleView view(buf, buf + 3);
      auto f = [](int i) {
        return i;
      };
      using Transformed     = cuda::std::ranges::transform_view<SimpleView, decltype(f)>;
      decltype(auto) result = cuda::std::views::as_rvalue(Transformed(view, f));
      static_assert(cuda::std::same_as<decltype(result), Transformed>);
      assert(result.base().begin_ == buf);
    }
    {
      decltype(auto) result = cuda::std::views::as_rvalue(MoveIterRange{});
      static_assert(cuda::std::same_as<decltype(result), cuda::std::ranges::owning_view<MoveIterRange>>);
      unused(result);
    }
    {
      MoveIterRange range{};
      decltype(auto) result = cuda::std::views::as_rvalue(range);
      static_assert(cuda::std::same_as<decltype(result), cuda::std::ranges::ref_view<MoveIterRange>>);
      unused(result);
    }
    {
      // Applying views::as_rvalue twice does not wrap twice.
      cuda::std::ranges::as_rvalue_view<SimpleView> view(SimpleView(buf, buf + 3));
      decltype(auto) result = cuda::std::views::as_rvalue(view);
      static_assert(cuda::std::same_as<decltype(result), cuda::std::ranges::as_rvalue_view<SimpleView>>);
      assert(result.base().begin_ == buf);
    }
  }

  // Otherwise, views::as_rvalue(r) is equivalent to ranges::as_rvalue_view(r)
  {
    {
      SimpleView view(buf, buf + 3);
      decltype(auto) result = cuda::std::views::as_rvalue(view);
      static_assert(cuda::std::same_as<decltype(result), cuda::std::ranges::as_rvalue_view<SimpleView>>);
      assert(result.base().begin_ == buf);
      assert(result.base().end_ == buf + 3);
      static_assert(cuda::std::same_as<decltype(*result.begin()), int&&>);
    }
    {
      using NotAView        = cuda::std::array<int, 3>;
      decltype(auto) result = cuda::std::views::as_rvalue(NotAView{1, 2, 3});
      static_assert(cuda::std::same_as<decltype(result),
                                       cuda::std::ranges::as_rvalue_view<cuda::std::ranges::owning_view<NotAView>>>);
      assert(*result.begin() == 1);
    }
  }

  // Test that cuda::std::views::as_rvalue is a range adaptor
  {
    using SomeView = SimpleView;

#if !_CCCL_TILE_COMPILATION() // error: a non-__tile__ variable cannot be used in tile code
    // Test `v | views::as_rvalue`
    {
      SomeView view(buf, buf + 3);
      decltype(auto) result = view | cuda::std::views::as_rvalue;
      static_assert(cuda::std::same_as<decltype(result), cuda::std::ranges::as_rvalue_view<SomeView>>);
      assert(result.base().begin_ == buf);
      assert(result.base().end_ == buf + 3);
    }
#endif // !_CCCL_TILE_COMPILATION()

    // Test `adaptor | views::as_rvalue`
    {
      SomeView view(buf, buf + 3);
      // Returns an lvalue reference, so that views::as_rvalue does not short-circuit to views::all.
      auto f = [](int& i) -> int& {
        return i;
      };
      auto const partial = cuda::std::views::transform(f) | cuda::std::views::as_rvalue;
      using Result       = cuda::std::ranges::as_rvalue_view<cuda::std::ranges::transform_view<SomeView, decltype(f)>>;
      decltype(auto) result = partial(view);
      static_assert(cuda::std::same_as<decltype(result), Result>);
      assert(result.base().base().begin_ == buf);
      assert(result.base().base().end_ == buf + 3);
    }

    // Test `views::as_rvalue | adaptor`
    {
      SomeView view(buf, buf + 3);
      auto f = [](int i) {
        return i;
      };
      auto const partial = cuda::std::views::as_rvalue | cuda::std::views::transform(f);
      using Result       = cuda::std::ranges::transform_view<cuda::std::ranges::as_rvalue_view<SomeView>, decltype(f)>;
      decltype(auto) result = partial(view);
      static_assert(cuda::std::same_as<decltype(result), Result>);
      assert(result.base().base().begin_ == buf);
      assert(result.base().base().end_ == buf + 3);
    }

    // Check SFINAE friendliness
    {
      struct NotAView
      {};
      static_assert(cuda::std::is_invocable_v<decltype(cuda::std::views::as_rvalue), SomeView>);
      static_assert(!cuda::std::is_invocable_v<decltype(cuda::std::views::as_rvalue)>);
      static_assert(!cuda::std::is_invocable_v<decltype(cuda::std::views::as_rvalue), NotAView>);
      static_assert(CanBePiped<SomeView&, decltype(cuda::std::views::as_rvalue)>);
      static_assert(CanBePiped<int (&)[10], decltype(cuda::std::views::as_rvalue)>);
      static_assert(!CanBePiped<int (&&)[10], decltype(cuda::std::views::as_rvalue)>);
      static_assert(!CanBePiped<NotAView, decltype(cuda::std::views::as_rvalue)>);

      // LWG4083: views::as_rvalue should reject non-input ranges
      static_assert(!cuda::std::is_invocable_v<decltype(cuda::std::views::as_rvalue), NonInputSubrange>);
      static_assert(!CanBePiped<NonInputSubrange, decltype(cuda::std::views::as_rvalue)>);
    }
  }

  {
    static_assert(
      cuda::std::same_as<decltype(cuda::std::views::as_rvalue), decltype(cuda::std::ranges::views::as_rvalue)>);
  }

  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif // TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  return 0;
}
