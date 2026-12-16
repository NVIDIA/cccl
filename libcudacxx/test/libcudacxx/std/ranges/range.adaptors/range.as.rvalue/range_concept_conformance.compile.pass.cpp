//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// Test that as_rvalue_view conforms to range and view concepts.

#include <cuda/std/concepts>
#include <cuda/std/ranges>

#include "test_iterators.h"
#include "test_macros.h"
#include "test_range.h"

template <class View>
using AsRvalue = cuda::std::ranges::as_rvalue_view<View>;

// The iterator category is kept, except that move_iterator is never contiguous.
static_assert(cuda::std::ranges::input_range<AsRvalue<test_view<cpp17_input_iterator>>>);
static_assert(!cuda::std::ranges::forward_range<AsRvalue<test_view<cpp17_input_iterator>>>);
static_assert(cuda::std::ranges::input_range<AsRvalue<test_view<cpp20_input_iterator>>>);
static_assert(!cuda::std::ranges::forward_range<AsRvalue<test_view<cpp20_input_iterator>>>);
static_assert(cuda::std::ranges::forward_range<AsRvalue<test_view<forward_iterator>>>);
static_assert(!cuda::std::ranges::bidirectional_range<AsRvalue<test_view<forward_iterator>>>);
static_assert(cuda::std::ranges::bidirectional_range<AsRvalue<test_view<bidirectional_iterator>>>);
static_assert(!cuda::std::ranges::random_access_range<AsRvalue<test_view<bidirectional_iterator>>>);
static_assert(cuda::std::ranges::random_access_range<AsRvalue<test_view<random_access_iterator>>>);
static_assert(cuda::std::ranges::random_access_range<AsRvalue<test_view<contiguous_iterator>>>);
static_assert(!cuda::std::ranges::contiguous_range<AsRvalue<test_view<contiguous_iterator>>>);

// The elements are rvalues.
static_assert(cuda::std::same_as<cuda::std::ranges::range_reference_t<AsRvalue<test_view<forward_iterator>>>, int&&>);
static_assert(
  cuda::std::same_as<cuda::std::ranges::range_reference_t<const AsRvalue<test_view<forward_iterator>>>, const int&&>);
static_assert(cuda::std::same_as<cuda::std::ranges::range_reference_t<AsRvalue<cuda::std::ranges::subrange<const int*>>>,
                                 const int&&>);

static_assert(cuda::std::ranges::view<AsRvalue<test_view<forward_iterator>>>);

// Common-ness is kept.
static_assert(!cuda::std::ranges::common_range<AsRvalue<test_view<forward_iterator>>>);
static_assert(cuda::std::ranges::common_range<AsRvalue<cuda::std::ranges::subrange<int*>>>);

// Size is kept.
static_assert(cuda::std::ranges::sized_range<AsRvalue<cuda::std::ranges::subrange<int*>>>);
static_assert(cuda::std::ranges::sized_range<AsRvalue<NonBorrowedView>>);
static_assert(!cuda::std::ranges::sized_range<AsRvalue<cuda::std::ranges::subrange<int*, sentinel_wrapper<int*>>>>);
static_assert(!cuda::std::ranges::sized_range<AsRvalue<test_view<forward_iterator>>>);

// Borrowed-ness is kept.
static_assert(cuda::std::ranges::borrowed_range<AsRvalue<BorrowedView>>);
static_assert(cuda::std::ranges::borrowed_range<AsRvalue<cuda::std::ranges::subrange<int*>>>);
static_assert(!cuda::std::ranges::borrowed_range<AsRvalue<NonBorrowedView>>);

int main(int, char**)
{
  return 0;
}
