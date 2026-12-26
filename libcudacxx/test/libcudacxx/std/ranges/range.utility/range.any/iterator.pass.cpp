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
// Tile code does not support virtual calls or function pointers.

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/memory>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
using opts       = ranges::any_view_options;

using view = ranges::any_view<int, opts::contiguous | opts::sized | opts::copyable | opts::borrowed>;

#if defined(_CCCL_BUILTIN_REFERENCE_CONVERTS_FROM_TEMPORARY)
struct proxy
{
  int& a;
  int& b;

  TEST_HOST_DEVICE_FUNC constexpr operator int&() const&
  {
    return a;
  }
  TEST_HOST_DEVICE_FUNC constexpr operator const volatile int&() &
  {
    return b;
  }
  TEST_HOST_DEVICE_FUNC constexpr operator int&&() const&&
  {
    return cuda::std::move(a);
  }
  TEST_HOST_DEVICE_FUNC constexpr operator const volatile int&&() &&
  {
    return cuda::std::move(b);
  }
};

struct limited_proxy
{
  int& a;
  int& b;

  TEST_HOST_DEVICE_FUNC constexpr operator int&() const&
  {
    return a;
  }
  TEST_HOST_DEVICE_FUNC constexpr operator const int&() &
  {
    return b;
  }
  TEST_HOST_DEVICE_FUNC operator const volatile int&() & = delete;
  TEST_HOST_DEVICE_FUNC constexpr operator int&&() const&&
  {
    return cuda::std::move(a);
  }
  TEST_HOST_DEVICE_FUNC operator const int&&() && = delete;
};

TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 void test_qualified_proxy()
{
  using source    = ranges::any_view<int, opts::forward | opts::copyable>;
  using read_only = ranges::any_view<const int, opts::forward | opts::copyable>;
  using qualified = ranges::any_view<const volatile int, opts::forward>;
  static_assert(!cuda::std::is_constructible_v<read_only, limited_proxy(&)[1]>);
  static_assert(!cuda::std::is_constructible_v<qualified, limited_proxy(&)[1]>);
  int x                  = 1;
  int y                  = 2;
  limited_proxy values[] = {{x, y}};
  source original        = values;
  // Dereference selects the const overload. iter_move can only add const
  // to the result of the original unqualified conversion.
  read_only copied = original;
  auto pos         = copied.begin();
  assert(&*pos == &y);
  auto&& moved = ranges::iter_move(pos);
  assert(&moved == &x);
  // Neither operation supports a direct const volatile conversion.
  // Keep the two independently selected source bindings.
  qualified converted = cuda::std::move(copied);
  auto last           = converted.begin();
  assert(&*last == &y);
  auto&& cv_moved = ranges::iter_move(last);
  assert(&cv_moved == &x);
  assert(&*original.begin() == &x);
}

TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 void test_proxy()
{
  int x                                                   = 1;
  int y                                                   = 2;
  proxy values[]                                          = {{x, y}};
  ranges::any_view<int, opts::forward | opts::copyable> v = values;
  auto first                                              = v.begin();
  assert(&*first == &values[0].a);
  auto&& moved = ranges::iter_move(first);
  assert(&moved == &values[0].a);

  using qualified = ranges::any_view<const volatile int, opts::forward>;
  qualified cv    = v;
  auto pos        = cv.begin();
  assert(&*pos == &values[0].b);
  auto&& cv_moved = ranges::iter_move(pos);
  assert(&cv_moved == &values[0].b);
  assert(pos == qualified{values}.begin());
}
#endif // _CCCL_BUILTIN_REFERENCE_CONVERTS_FROM_TEMPORARY

TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX20 bool test()
{
  view empty;
  assert(empty.begin() == empty.end());
  assert(empty.data() == nullptr);
  assert(cuda::std::to_address(ranges::iterator_t<view>{}) == nullptr);
  assert(empty.size() == 0 && empty.reserve_hint() == 0);
  assert(empty.begin() == ranges::iterator_t<view>{});
  assert(empty.begin() - empty.begin() == 0);
  assert(empty.begin() <= empty.begin());

  int values[] = {1, 2, 3, 4};
  view v       = values;
  assert(v.size() == 4 && v.reserve_hint() == 4);
  auto first = v.begin();
  assert(first != v.end());
  assert(first != empty.begin());
  assert(first.operator->() == values);
  assert(ranges::data(v) == values);
  assert(&*first == values);
  *first = 8;
  assert(values[0] == 8);
  int&& r = ranges::iter_move(first);
  assert(&r == values);
  assert(*(first++) == 8);
  assert(*first == 2);
  assert(*(first--) == 2);
  assert(*first == 8);
  first += 3;
  assert(first > v.begin() && first >= v.begin());
  assert(first - v.begin() == 3);
  assert(first[0] == 4 && first[-1] == 3);
  first -= 1;
  assert(*(first - 1) == 2);
  assert(2 + v.begin() == first);
  assert(first + 2 == v.end());

  using const_view = ranges::any_view<const int, opts::contiguous>;
  const_view cv    = v;
  assert(cv.begin() == const_view{values}.begin());
  assert(cv.begin().operator->() == values);

  auto copied = v;
  assert(copied.begin() == v.begin());
  auto moved = cuda::std::move(copied);
  assert(copied.begin() == copied.end() && copied.size() == 0);
  assert(ranges::data(copied) == nullptr);
  swap(empty, moved);
  assert(moved.begin() == moved.end() && empty.size() == 4);
  copied = empty;
  moved  = cuda::std::move(copied);
  assert(copied.size() == 0 && moved[0] == 8);

  ranges::any_view<int, opts::forward> weaker = cuda::std::move(moved);
  assert((weaker.begin() == ranges::any_view<int, opts::forward>(values).begin()));
  assert(moved.begin() == moved.end());

  auto borrowed = view{values}.begin();
  assert(*borrowed == 8);
  ranges::any_view<int> input = values;
  auto i                      = input.begin();
  i++;
  assert(*i == 2);

  ranges::any_view<int, opts::random_access, int> generated = cuda::std::views::iota(2, 6);
  assert(generated.begin()[2] == 4);
  assert(ranges::iter_move(generated.begin()) == 2);
  using const_values     = ranges::any_view<int, opts::random_access, const int>;
  const_values converted = cuda::std::move(generated);
  const_values direct    = cuda::std::views::iota(2, 6);
  assert(converted.begin() == direct.begin());
  assert(converted.begin() + 4 == direct.end());
  assert(direct.begin() + 2 - converted.begin() == 2);
  assert(*converted.begin() == 2 && ranges::iter_move(converted.begin()) == 2);
#if defined(_CCCL_BUILTIN_REFERENCE_CONVERTS_FROM_TEMPORARY)
  test_proxy();
  test_qualified_proxy();
#endif // _CCCL_BUILTIN_REFERENCE_CONVERTS_FROM_TEMPORARY
  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020
  static_assert(test());
#endif // TEST_STD_VER >= 2020
  return 0;
}
