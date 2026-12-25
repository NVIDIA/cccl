//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// template<class T>
//   inline constexpr bool enable_borrowed_range<as_rvalue_view<T>> = enable_borrowed_range<T>;

#include <cuda/std/ranges>

#include "test_macros.h"

struct Range
{
  TEST_FUNC int* begin() const;
  TEST_FUNC int* end() const;
};

struct NonBorrowedView : cuda::std::ranges::view_base
{
  TEST_FUNC int* begin() const;
  TEST_FUNC int* end() const;
};

static_assert(cuda::std::ranges::borrowed_range<cuda::std::ranges::as_rvalue_view<cuda::std::ranges::empty_view<int>>>);
static_assert(cuda::std::ranges::borrowed_range<cuda::std::ranges::as_rvalue_view<cuda::std::ranges::ref_view<Range>>>);
static_assert(
  !cuda::std::ranges::borrowed_range<cuda::std::ranges::as_rvalue_view<cuda::std::ranges::owning_view<Range>>>);
static_assert(!cuda::std::ranges::borrowed_range<cuda::std::ranges::as_rvalue_view<NonBorrowedView>>);
static_assert(
  cuda::std::ranges::enable_borrowed_range<cuda::std::ranges::as_rvalue_view<cuda::std::ranges::empty_view<int>>>);

int main(int, char**)
{
  return 0;
}
