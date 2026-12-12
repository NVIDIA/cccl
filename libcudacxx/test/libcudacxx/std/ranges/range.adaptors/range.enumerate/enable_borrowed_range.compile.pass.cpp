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

// template<class View>
//   constexpr bool enable_borrowed_range<enumerate_view<View>>;

#include <cuda/std/cassert>
#include <cuda/std/ranges>

#include "test_macros.h"

struct NonBorrowedRange : cuda::std::ranges::view_base
{
  TEST_FUNC int* begin();
  TEST_FUNC int* end();
};

struct BorrowedRange : cuda::std::ranges::view_base
{
  TEST_FUNC int* begin();
  TEST_FUNC int* end();
};

template <>
inline constexpr bool cuda::std::ranges::enable_borrowed_range<BorrowedRange> = true;

static_assert(!cuda::std::ranges::borrowed_range<cuda::std::ranges::enumerate_view<NonBorrowedRange>>);
static_assert(cuda::std::ranges::borrowed_range<cuda::std::ranges::enumerate_view<BorrowedRange>>);

int main(int, char**)
{
  return 0;
}
