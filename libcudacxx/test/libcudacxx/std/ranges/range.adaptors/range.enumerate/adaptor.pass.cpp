//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

// <ranges>

// class enumerate_view

// cuda::std::views::enumerate;

#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/initializer_list>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/string_view>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"
#include "types.h"

// Concepts

template <class View, class T>
_CCCL_CONCEPT CanBePiped =
  _CCCL_REQUIRES_EXPR((View, T), View&& view, T&& t)((cuda::std::forward<View>(view) | cuda::std::forward<T>(t)));

template <class Range>
_CCCL_CONCEPT CanEnumerate =
  _CCCL_REQUIRES_EXPR((Range), Range&& range)((cuda::std::views::enumerate(cuda::std::forward<Range>(range))));

// Helpers

struct ImmovableReference
{
  ImmovableReference()                     = default;
  ImmovableReference(ImmovableReference&&) = delete;

  TEST_FUNC operator int();
};

// An input iterator whose `iter_reference_t` is `Reference` and whose `iter_rvalue_reference_t` is `RvalueReference`.
template <class Reference, class RvalueReference>
struct IteratorWithReferences
{
  using value_type      = int;
  using difference_type = cuda::std::ptrdiff_t;

  TEST_FUNC Reference operator*() const;
  TEST_FUNC friend RvalueReference iter_move(const IteratorWithReferences&)
  {
    return RvalueReference{};
  }
  TEST_FUNC IteratorWithReferences& operator++();
  TEST_FUNC void operator++(int);
  TEST_FUNC bool operator==(cuda::std::default_sentinel_t) const;
#if TEST_STD_VER <= 2017
  TEST_FUNC bool operator!=(cuda::std::default_sentinel_t) const;
  TEST_FUNC friend bool operator==(cuda::std::default_sentinel_t, const IteratorWithReferences&)
  {
    return true;
  }
  TEST_FUNC friend bool operator!=(cuda::std::default_sentinel_t, const IteratorWithReferences&)
  {
    return false;
  }
#endif // TEST_STD_VER <= 2017
};

template <class Reference, class RvalueReference>
using RangeWithReferences =
  cuda::std::ranges::subrange<IteratorWithReferences<Reference, RvalueReference>, cuda::std::default_sentinel_t>;

// Each of `range_reference_t` and `range_rvalue_reference_t` must be move-constructible on its own.
using RangeWithImmovableReference       = RangeWithReferences<ImmovableReference, int>;
using RangeWithImmovableRvalueReference = RangeWithReferences<int, ImmovableReference>;
using RangeWithMovableReferences        = RangeWithReferences<int, int>;

static_assert(cuda::std::ranges::input_range<RangeWithImmovableReference>);
static_assert(!cuda::std::move_constructible<cuda::std::ranges::range_reference_t<RangeWithImmovableReference>>);
static_assert(cuda::std::move_constructible<cuda::std::ranges::range_rvalue_reference_t<RangeWithImmovableReference>>);
static_assert(!CanEnumerate<RangeWithImmovableReference>);

static_assert(cuda::std::ranges::input_range<RangeWithImmovableRvalueReference>);
static_assert(cuda::std::move_constructible<cuda::std::ranges::range_reference_t<RangeWithImmovableRvalueReference>>);
static_assert(
  !cuda::std::move_constructible<cuda::std::ranges::range_rvalue_reference_t<RangeWithImmovableRvalueReference>>);
static_assert(!CanEnumerate<RangeWithImmovableRvalueReference>);

static_assert(CanEnumerate<RangeWithMovableReferences>);

template <typename View, typename T>
using ExpectedViewElement = cuda::std::tuple<typename cuda::std::ranges::iterator_t<View>::difference_type, T>;

// Helpers

template <typename View, typename T = int>
TEST_FUNC constexpr void compareViews(View v, cuda::std::initializer_list<ExpectedViewElement<View, T>> list)
{
  assert(cuda::std::equal(v.begin(), v.end(), list.begin(), list.end()));
}

// Test SFINAE friendliness

static_assert(CanBePiped<RangeView, decltype(cuda::std::views::enumerate)>);

static_assert(CanEnumerate<RangeView>);

static_assert(!cuda::std::is_invocable_v<decltype(cuda::std::views::enumerate)>);
static_assert(cuda::std::is_invocable_v<decltype(cuda::std::views::enumerate), RangeView>);
static_assert(!cuda::std::is_invocable_v<decltype(cuda::std::views::enumerate), NotAView>);
static_assert(!cuda::std::is_invocable_v<decltype(cuda::std::views::enumerate), NotInvocable>);

static_assert(
  cuda::std::is_same_v<decltype(cuda::std::ranges::views::enumerate), decltype(cuda::std::views::enumerate)>);

struct MoveOnlyView : cuda::std::ranges::view_base
{
  TEST_FUNC constexpr explicit MoveOnlyView(int* b, int* e)
      : begin_(b)
      , end_(e)
  {}
  MoveOnlyView(const MoveOnlyView&)            = delete;
  MoveOnlyView& operator=(const MoveOnlyView&) = delete;
  TEST_FUNC constexpr MoveOnlyView(MoveOnlyView&& other) noexcept
      : begin_(cuda::std::exchange(other.begin_, nullptr))
      , end_(cuda::std::exchange(other.end_, nullptr))
  {}
  MoveOnlyView& operator=(MoveOnlyView&&) = default;

  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr int* end() const
  {
    return end_;
  }

  int* begin_ = nullptr;
  int* end_   = nullptr;
};

static_assert(cuda::std::ranges::view<MoveOnlyView>);
static_assert(!cuda::std::copy_constructible<MoveOnlyView>);
static_assert(!cuda::std::is_invocable_v<decltype(cuda::std::views::enumerate), MoveOnlyView&>);
static_assert(!cuda::std::is_invocable_v<decltype(cuda::std::views::enumerate), const MoveOnlyView&>);
static_assert(cuda::std::is_invocable_v<decltype(cuda::std::views::enumerate), MoveOnlyView>);
static_assert(!cuda::std::is_invocable_v<decltype(cuda::std::views::enumerate), const MoveOnlyView>);

struct IsEven
{
  TEST_FUNC constexpr bool operator()(int x) const noexcept
  {
    return x % 2 == 0;
  }
};

TEST_FUNC constexpr bool test()
{
  // Test `views::enumerate_view(v)`
  {
    int buff[] = {0, 1, 2, 3};

    using Result = cuda::std::ranges::enumerate_view<RangeView>;
    RangeView const range(buff, buff + 4);

    decltype(auto) result = cuda::std::views::enumerate(range);
    static_assert(cuda::std::same_as<decltype(result), Result>);
    compareViews(result, {{0, 0}, {1, 1}, {2, 2}, {3, 3}});
  }
  {
    cuda::std::string_view sv{"babazmt"};
    using Result = cuda::std::ranges::enumerate_view<cuda::std::string_view>;

    decltype(auto) result = cuda::std::views::enumerate(sv);
    static_assert(cuda::std::same_as<decltype(result), Result>);
    compareViews(result, {{0, 'b'}, {1, 'a'}, {2, 'b'}, {3, 'a'}, {4, 'z'}, {5, 'm'}, {6, 't'}});
  }

  // Test `adaptor | views::enumerate`
  {
    int buff[] = {0, 1, 2, 3};

    using Result = cuda::std::ranges::enumerate_view<RangeView>;
    RangeView const range(buff, buff + 4);

    decltype(auto) result = range | cuda::std::views::enumerate;
    static_assert(cuda::std::same_as<decltype(result), Result>);
    compareViews(result, {{0, 0}, {1, 1}, {2, 2}, {3, 3}});
  }
  {
    cuda::std::string_view sv{"babazmt"};
    using Result = cuda::std::ranges::enumerate_view<cuda::std::string_view>;

    decltype(auto) result = sv | cuda::std::views::enumerate;
    static_assert(cuda::std::same_as<decltype(result), Result>);
    compareViews(result, {{0, 'b'}, {1, 'a'}, {2, 'b'}, {3, 'a'}, {4, 'z'}, {5, 'm'}, {6, 't'}});
  }

  {
    int buff[]{2, 3, 5, 7};
    using Result = cuda::std::ranges::enumerate_view<MoveOnlyView>;
    {
      decltype(auto) result = cuda::std::views::enumerate(MoveOnlyView(buff, buff + 4));
      static_assert(cuda::std::same_as<decltype(result), Result>);
      compareViews(cuda::std::move(result), {{0, 2}, {1, 3}, {2, 5}, {3, 7}});
    }
    {
      decltype(auto) result = MoveOnlyView(buff, buff + 4) | cuda::std::views::enumerate;
      static_assert(cuda::std::same_as<decltype(result), Result>);
      compareViews(cuda::std::move(result), {{0, 2}, {1, 3}, {2, 5}, {3, 7}});
    }
  }

  // An rvalue container is owned by the view through views::all's owning_view, so it does not dangle.
  {
    using Array  = cuda::std::array<int, 3>;
    using Result = cuda::std::ranges::enumerate_view<cuda::std::ranges::owning_view<Array>>;

    decltype(auto) result = cuda::std::views::enumerate(Array{4, 5, 6});
    static_assert(cuda::std::same_as<decltype(result), Result>);
    compareViews(cuda::std::move(result), {{0, 4}, {1, 5}, {2, 6}});

    decltype(auto) piped = Array{4, 5, 6} | cuda::std::views::enumerate;
    static_assert(cuda::std::same_as<decltype(piped), Result>);
    compareViews(cuda::std::move(piped), {{0, 4}, {1, 5}, {2, 6}});
  }

  return true;
}

// Chained after a filter, whose result is neither sized nor random access, enumerate counts the
// elements the filter keeps and ends at a sentinel.
TEST_FUNC constexpr bool testAfterFilter()
{
  {
    auto evens = cuda::std::views::iota(0, 6) | cuda::std::views::filter(IsEven{});
    auto view  = evens | cuda::std::views::enumerate;
    static_assert(!cuda::std::ranges::sized_range<decltype(view)>);
    static_assert(!cuda::std::ranges::random_access_range<decltype(view)>);
    static_assert(cuda::std::ranges::bidirectional_range<decltype(view)>);
    static_assert(!cuda::std::ranges::common_range<decltype(view)>);

    int expected[]             = {0, 2, 4};
    cuda::std::ptrdiff_t count = 0;
    for (auto [index, value] : view)
    {
      assert(index == count);
      assert(value == expected[count]);
      ++count;
    }
    assert(count == 3);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  testAfterFilter();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(testAfterFilter());
#endif // TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)

  return 0;
}
