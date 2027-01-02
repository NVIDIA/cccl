//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// template<class R>
//   as_rvalue_view(R&&) -> as_rvalue_view<views::all_t<R>>;

#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "test_macros.h"

struct View : cuda::std::ranges::view_base
{
  TEST_FUNC int* begin() const;
  TEST_FUNC int* end() const;
};

struct Range
{
  TEST_FUNC int* begin() const;
  TEST_FUNC int* end() const;
};

struct BorrowedRange
{
  TEST_FUNC int* begin() const;
  TEST_FUNC int* end() const;
};
template <>
inline constexpr bool cuda::std::ranges::enable_borrowed_range<BorrowedRange> = true;

// GCC really does not like those inside the function
using result_as_rvalue_view     = cuda::std::ranges::as_rvalue_view<View>;
using result_as_rvalue_view_ref = cuda::std::ranges::as_rvalue_view<cuda::std::ranges::ref_view<Range>>;
using result_as_rvalue_view_ref_borrowed =
  cuda::std::ranges::as_rvalue_view<cuda::std::ranges::ref_view<BorrowedRange>>;
using result_as_rvalue_view_owning = cuda::std::ranges::as_rvalue_view<cuda::std::ranges::owning_view<Range>>;
using result_as_rvalue_view_owning_borrowed =
  cuda::std::ranges::as_rvalue_view<cuda::std::ranges::owning_view<BorrowedRange>>;
using result_as_rvalue_view_empty = cuda::std::ranges::as_rvalue_view<cuda::std::ranges::empty_view<int>>;

TEST_FUNC constexpr bool test()
{
  View v{};
  Range r{};
  BorrowedRange br{};

  static_assert(cuda::std::same_as<decltype(cuda::std::ranges::as_rvalue_view(v)), result_as_rvalue_view>);
  static_assert(
    cuda::std::same_as<decltype(cuda::std::ranges::as_rvalue_view(cuda::std::move(v))), result_as_rvalue_view>);
  static_assert(cuda::std::same_as<decltype(cuda::std::ranges::as_rvalue_view(r)), result_as_rvalue_view_ref>);
  static_assert(
    cuda::std::same_as<decltype(cuda::std::ranges::as_rvalue_view(cuda::std::move(r))), result_as_rvalue_view_owning>);
  static_assert(
    cuda::std::same_as<decltype(cuda::std::ranges::as_rvalue_view(br)), result_as_rvalue_view_ref_borrowed>);
  static_assert(cuda::std::same_as<decltype(cuda::std::ranges::as_rvalue_view(cuda::std::move(br))),
                                   result_as_rvalue_view_owning_borrowed>);
  static_assert(cuda::std::same_as<decltype(cuda::std::ranges::as_rvalue_view(cuda::std::ranges::empty_view<int>{})),
                                   result_as_rvalue_view_empty>);

  // Copy deduction does not nest as_rvalue_view.
  result_as_rvalue_view arv{};
  static_assert(cuda::std::same_as<decltype(cuda::std::ranges::as_rvalue_view(arv)), result_as_rvalue_view>);

  unused(v);
  unused(r);
  unused(br);
  unused(arv);
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
