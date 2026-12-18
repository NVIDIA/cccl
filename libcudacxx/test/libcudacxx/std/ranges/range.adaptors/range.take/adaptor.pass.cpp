//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: a non-__tile__ variable cannot be used in tile code

// cuda::std::views::take

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/ranges>
#include <cuda/std/span>
#include <cuda/std/string_view>
#include <cuda/std/utility>

#include "../../range.factories/range.iota.view/types.h"
#include "test_iterators.h"
#include "test_macros.h"

template <class View, class T>
_CCCL_CONCEPT CanBePiped =
  _CCCL_REQUIRES_EXPR((View, T), View&& view, T&& t)((cuda::std::forward<View>(view) | cuda::std::forward<T>(t)));

struct SizedView : cuda::std::ranges::view_base
{
  int* begin_ = nullptr;
  int* end_   = nullptr;
  TEST_FUNC constexpr SizedView(int* begin, int* end)
      : begin_(begin)
      , end_(end)
  {}

  TEST_FUNC constexpr auto begin() const
  {
    return forward_iterator<int*>(begin_);
  }
  TEST_FUNC constexpr auto end() const
  {
    return sized_sentinel<forward_iterator<int*>>(forward_iterator<int*>(end_));
  }
};
static_assert(cuda::std::ranges::forward_range<SizedView>);
static_assert(cuda::std::ranges::sized_range<SizedView>);
static_assert(cuda::std::ranges::view<SizedView>);

template <class T>
TEST_FUNC constexpr void test_small_range(const T& input)
{
  constexpr int N = 100;
  auto size       = cuda::std::ranges::size(input);

  auto result = input | cuda::std::views::take(N);
  assert(size < N);
  assert(result.size() == size);
}

struct Pred
{
  TEST_FUNC int operator()(int i) const noexcept
  {
    return i;
  }
};

// GCC really hates aliases defined inside of functions
using result_subrange       = cuda::std::ranges::subrange<int*>;
using result_subrange_sized = cuda::std::ranges::subrange<int*, int*, cuda::std::ranges::subrange_kind::sized>;

struct CopyOnlyCount
{
  int value_;

  TEST_FUNC constexpr CopyOnlyCount(int value)
      : value_(value)
  {}
  constexpr CopyOnlyCount(const CopyOnlyCount&) = default;
  CopyOnlyCount(CopyOnlyCount&&)                = delete;

  TEST_FUNC constexpr operator int() const
  {
    return value_;
  }
};

struct ThrowingMoveCount
{
  int value_;

  TEST_FUNC constexpr ThrowingMoveCount(int value)
      : value_(value)
  {}
  constexpr ThrowingMoveCount(const ThrowingMoveCount&) = default;
  TEST_FUNC ThrowingMoveCount(ThrowingMoveCount&& other)
      : value_(other.value_)
  {}

  TEST_FUNC constexpr operator int() const
  {
    return value_;
  }
};

struct RvalueOnlyCount
{
  TEST_FUNC constexpr operator cuda::std::ptrdiff_t() &&
  {
    return 4;
  }
};

TEST_FUNC constexpr bool test()
{
  constexpr int N = 8;
  int buf[N]      = {1, 2, 3, 4, 5, 6, 7, 8};

  // Test that `cuda::std::views::take` is a range adaptor.
  {
    using SomeView = SizedView;

    // Test `view | views::take`
    {
      SomeView view(buf, buf + N);
      decltype(auto) result = view | cuda::std::views::take(3);
      static_assert(cuda::std::same_as<decltype(result), cuda::std::ranges::take_view<SomeView>>);
      assert(result.base().begin_ == buf);
      assert(result.base().end_ == buf + N);
      assert(result.size() == 3);
    }

    // Test `adaptor | views::take`
    {
      SomeView view(buf, buf + N);
      auto const partial = cuda::std::views::transform(Pred{}) | cuda::std::views::take(3);

      using Result          = cuda::std::ranges::take_view<cuda::std::ranges::transform_view<SomeView, Pred>>;
      decltype(auto) result = partial(view);
      static_assert(cuda::std::same_as<decltype(result), Result>);
      assert(result.base().base().begin_ == buf);
      assert(result.base().base().end_ == buf + N);
      assert(result.size() == 3);
    }

    // Test `views::take | adaptor`
    {
      SomeView view(buf, buf + N);
      auto const partial = cuda::std::views::take(3) | cuda::std::views::transform(Pred{});

      using Result          = cuda::std::ranges::transform_view<cuda::std::ranges::take_view<SomeView>, Pred>;
      decltype(auto) result = partial(view);
      static_assert(cuda::std::same_as<decltype(result), Result>);
      assert(result.base().base().begin_ == buf);
      assert(result.base().base().end_ == buf + N);
      assert(result.size() == 3);
    }

    // Check SFINAE friendliness
    {
      struct NotAView
      {};
      static_assert(!cuda::std::is_invocable_v<decltype(cuda::std::views::take)>);
      static_assert(!cuda::std::is_invocable_v<decltype(cuda::std::views::take), NotAView, int>);
      static_assert(CanBePiped<SomeView&, decltype(cuda::std::views::take(3))>);
      static_assert(CanBePiped<int (&)[10], decltype(cuda::std::views::take(3))>);
      static_assert(!CanBePiped<int (&&)[10], decltype(cuda::std::views::take(3))>);
      static_assert(!CanBePiped<NotAView, decltype(cuda::std::views::take(3))>);

#if !TEST_CUDA_COMPILER(NVCC) && !TEST_CUDA_COMPILER(NVRTC) // ICE
      static_assert(!CanBePiped<SomeView&, decltype(cuda::std::views::take(/*n=*/NotAView{}))>);
#endif // !TEST_CUDA_COMPILER(NVCC) && !TEST_CUDA_COMPILER(NVRTC)
    }
  }

  {
    static_assert(cuda::std::same_as<decltype(cuda::std::views::take), decltype(cuda::std::ranges::views::take)>);
  }

  // `views::take(empty_view, n)` returns an `empty_view`.
  {
    using Result          = cuda::std::ranges::empty_view<int>;
    decltype(auto) result = cuda::std::views::empty<int> | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), Result>);
    unused(result);
  }

  // `views::take(span, n)` returns a `span`.
  {
    cuda::std::span<int> s(buf);
    decltype(auto) result = s | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), decltype(s)>);
    assert(result.size() == 3);
  }

  // `views::take(span, n)` returns a `span` with a dynamic extent, regardless of the input `span`.
  {
    cuda::std::span<int, 8> s(buf);
    decltype(auto) result = s | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), cuda::std::span<int, cuda::std::dynamic_extent>>);
    assert(result.size() == 3);
  }

  // `views::take(string_view, n)` returns a `string_view`.
  {
    {
      cuda::std::string_view sv = "abcdef";
      decltype(auto) result     = sv | cuda::std::views::take(3);
      static_assert(cuda::std::same_as<decltype(result), decltype(sv)>);
      assert(result.size() == 3);
    }

    {
      cuda::std::u32string_view sv = U"abcdef";
      decltype(auto) result        = sv | cuda::std::views::take(3);
      static_assert(cuda::std::same_as<decltype(result), decltype(sv)>);
      assert(result.size() == 3);
    }
  }

  // `views::take(subrange, n)` returns a `subrange`.
  {
    auto subrange         = cuda::std::ranges::subrange(buf, buf + N);
    decltype(auto) result = subrange | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), result_subrange>);
    assert(result.size() == 3);
  }

  // `views::take(subrange, n)` doesn't return a `subrange` if it's not a random access range.
  {
    SizedView v(buf, buf + N);
    auto subrange = cuda::std::ranges::subrange(v.begin(), v.end());

    using Result = cuda::std::ranges::take_view<
      cuda::std::ranges::subrange<forward_iterator<int*>, sized_sentinel<forward_iterator<int*>>>>;
    decltype(auto) result = subrange | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), Result>);
    assert(result.size() == 3);
  }

  // `views::take(subrange, n)` returns a `subrange` with all default template arguments.
  {
    cuda::std::ranges::subrange<int*, sized_sentinel<int*>, cuda::std::ranges::subrange_kind::sized> subrange;

    decltype(auto) result = subrange | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), result_subrange_sized>);
    unused(result);
  }

  // `views::take(iota_view, n)` returns an `iota_view`.
  {
    auto iota = cuda::std::views::iota(1, 8);
    // The second template argument of the resulting `iota_view` is same as the first.
    using Result          = cuda::std::ranges::iota_view<int, int>;
    decltype(auto) result = iota | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), Result>);
    assert(result.size() == 3);
    assert(*result.begin() == 1);
  }

  // `views::take` on an unsigned `iota_view` keeps that unsigned type as the bound.
  {
    auto iota             = cuda::std::views::iota(cuda::std::size_t{0}, cuda::std::size_t{8});
    using Result          = cuda::std::ranges::iota_view<cuda::std::size_t, cuda::std::size_t>;
    decltype(auto) result = iota | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), Result>);
    assert(result.size() == 3);
    assert(*result.begin() == 0);
    assert(*(result.begin() + 2) == 2);

    decltype(auto) capped = iota | cuda::std::views::take(100);
    static_assert(cuda::std::same_as<decltype(capped), Result>);
    assert(capped.size() == 8);
  }

  // `views::take` on a class-type `iota_view` keeps that class type as the bound.
  {
    auto iota             = cuda::std::views::iota(SomeInt{1}, SomeInt{8});
    using Result          = cuda::std::ranges::iota_view<SomeInt, SomeInt>;
    decltype(auto) result = iota | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), Result>);
    assert(result.size() == 3);
    assert(*result.begin() == SomeInt{1});
    assert(*(result.begin() + 2) == SomeInt{3});
  }

  // `views::take` on `iota_view<short, int>` returns `iota_view<short, short>`.
  {
    auto iota             = cuda::std::views::iota(short{2}, 9);
    using Result          = cuda::std::ranges::iota_view<short, short>;
    decltype(auto) result = iota | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), Result>);
    assert(*result.begin() == 2);
    assert(*(result.begin() + 2) == 4);
    assert(result.begin() + 3 == result.end());
  }

  // `views::take(repeat_view, n)` returns a `repeat_view` when `repeat_view` models `sized_range`.
  {
    auto repeat           = cuda::std::ranges::repeat_view<int, int>(1, 8);
    using Result          = cuda::std::ranges::repeat_view<int, int>;
    decltype(auto) result = repeat | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), Result>);
    static_assert(cuda::std::ranges::sized_range<Result>);
    assert(result.size() == 3);
    assert(*result.begin() == 1);
  }

  // `views::take(repeat_view, n)` returns a `repeat_view` when `repeat_view` doesn't model `sized_range`.
  {
    auto repeat  = cuda::std::ranges::repeat_view<int>(1);
    using Result = cuda::std::ranges::repeat_view<int, cuda::std::ranges::range_difference_t<decltype(repeat)>>;
    decltype(auto) result = repeat | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), Result>);
    assert(result.size() == 3);
    assert(*result.begin() == 1);
  }

  // `views::take` on a sized `repeat_view` with an unsigned bound uses the difference type of `min`.
  {
    auto repeat  = cuda::std::views::repeat(1, cuda::std::size_t{8});
    using Result = cuda::std::ranges::repeat_view<int, cuda::std::ranges::range_difference_t<decltype(repeat)>>;
    decltype(auto) result = repeat | cuda::std::views::take(3);
    static_assert(cuda::std::same_as<decltype(result), Result>);
    static_assert(!cuda::std::same_as<decltype(result), decltype(repeat)>);
    assert(result.size() == 3);
    assert(*result.begin() == 1);
  }

  // An rvalue-only conversion of the count is used for an unbounded `repeat_view`.
  {
    auto repeat  = cuda::std::views::repeat(7);
    using Result = cuda::std::ranges::repeat_view<int, cuda::std::ranges::range_difference_t<decltype(repeat)>>;
    decltype(auto) result = repeat | cuda::std::views::take(RvalueOnlyCount{});
    static_assert(cuda::std::same_as<decltype(result), Result>);
    assert(result.size() == 4);
    assert(*result.begin() == 7);
  }

  // A copy-only count, and a count whose move may throw, can form a partial `views::take`.
  {
    [[maybe_unused]] int count_value = 3;
    static_assert(noexcept(cuda::std::views::take(count_value)));

    CopyOnlyCount copy_only{2};
    static_assert(noexcept(cuda::std::views::take(copy_only)));
    auto copy_only_partial    = cuda::std::views::take(copy_only);
    decltype(auto) copy_taken = buf | copy_only_partial;
    assert(copy_taken.size() == 2);

    ThrowingMoveCount throwing_move{5};
    static_assert(noexcept(cuda::std::views::take(throwing_move)));
    auto throwing_partial         = cuda::std::views::take(throwing_move);
    decltype(auto) throwing_taken = buf | throwing_partial;
    assert(throwing_taken.size() == 5);
  }

  // When the size of the input range `s` is shorter than `n`, only `s` elements are taken.
  {
    test_small_range(cuda::std::span(buf));
    test_small_range(cuda::std::string_view("abcdef"));
    test_small_range(cuda::std::ranges::subrange(buf, buf + N));
    test_small_range(cuda::std::views::iota(1, 8));
  }

  // Test that it's possible to call `cuda::std::views::take` with any single argument as long as the resulting closure
  // is never invoked. There is no good use case for it, but it's valid.
  {
    struct X
    {};
    auto partial = cuda::std::views::take(X{});
    unused(partial);
  }

#if !_CCCL_TILE_COMPILATION() // error: a non-__tile__ variable cannot be used in tile code
// Test when `subrange<Iter>` is not well formed
#  if TEST_STD_VER > 2017 || !defined(__clang__) // clang crashes here checking the constraints
  {
    int input[] = {1, 2, 3};
    using Iter  = cpp20_input_iterator<int*>;
    using Sent  = sentinel_wrapper<Iter>;
    cuda::std::ranges::subrange r{Iter{input}, Sent{Iter{input + 3}}};
    auto tv = cuda::std::views::take(cuda::std::move(r), 1);
    auto it = tv.begin();
    assert(*it == 1);
    ++it;
    assert(it == tv.end());
  }
#  endif // TEST_STD_VER > 2017 || !defined(__clang__) // clang crashes here checking the constraints
#endif // !_CCCL_TILE_COMPILATION()

  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER > 2017
  static_assert(test());
#endif

  return 0;
}
