//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// template<class R>
//   common_view(R&&) -> common_view<views::all_t<R>>;

#include <cuda/std/cassert>
#include <cuda/std/ranges>

#include "test_iterators.h"
#include "test_macros.h"

struct View : cuda::std::ranges::view_base
{
  TEST_FUNC int* begin() const;
  TEST_FUNC sentinel_wrapper<int*> end() const;
};

struct Range
{
  TEST_FUNC int* begin() const;
  TEST_FUNC sentinel_wrapper<int*> end() const;
};

struct BorrowedRange
{
  TEST_FUNC int* begin() const;
  TEST_FUNC sentinel_wrapper<int*> end() const;
};
template <>
inline constexpr bool cuda::std::ranges::enable_borrowed_range<BorrowedRange> = true;

// GCC really does not like those inside the function
using result_common_view              = cuda::std::ranges::common_view<View>;
using result_common_view_ref          = cuda::std::ranges::common_view<cuda::std::ranges::ref_view<Range>>;
using result_common_view_ref_borrowed = cuda::std::ranges::common_view<cuda::std::ranges::ref_view<BorrowedRange>>;
using result_common_view_owning       = cuda::std::ranges::common_view<cuda::std::ranges::owning_view<Range>>;
using result_common_view_owning_borrowed =
  cuda::std::ranges::common_view<cuda::std::ranges::owning_view<BorrowedRange>>;

TEST_FUNC constexpr bool test()
{
  View v{};
  Range r{};
  BorrowedRange br{};

  static_assert(cuda::std::same_as<decltype(cuda::std::ranges::common_view(v)), result_common_view>);
  static_assert(cuda::std::same_as<decltype(cuda::std::ranges::common_view(cuda::std::move(v))), result_common_view>);
  static_assert(cuda::std::same_as<decltype(cuda::std::ranges::common_view(r)), result_common_view_ref>);
  static_assert(
    cuda::std::same_as<decltype(cuda::std::ranges::common_view(cuda::std::move(r))), result_common_view_owning>);
  static_assert(cuda::std::same_as<decltype(cuda::std::ranges::common_view(br)), result_common_view_ref_borrowed>);
  static_assert(cuda::std::same_as<decltype(cuda::std::ranges::common_view(cuda::std::move(br))),
                                   result_common_view_owning_borrowed>);

  unused(v);
  unused(r);
  unused(br);
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
