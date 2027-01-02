//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// Check constraints on the type itself.
//
// template<view V>
//   requires input_range<V>
// class as_rvalue_view;

#include <cuda/std/ranges>

#include "types.h"

template <class View>
_CCCL_CONCEPT CanFormAsRvalueView = _CCCL_REQUIRES_EXPR((View))(typename(cuda::std::ranges::as_rvalue_view<View>));

// as_rvalue_view is valid when all the constraints are satisfied
static_assert(cuda::std::ranges::view<SimpleView>);
static_assert(cuda::std::ranges::input_range<SimpleView>);
static_assert(CanFormAsRvalueView<SimpleView>);

// as_rvalue_view is not valid when the range is not a view
static_assert(!cuda::std::ranges::view<MoveIterRange>);
static_assert(cuda::std::ranges::input_range<MoveIterRange>);
static_assert(!CanFormAsRvalueView<MoveIterRange>);

// as_rvalue_view is not valid when the view is not an input_range
static_assert(cuda::std::ranges::view<NonInputSubrange>);
static_assert(!cuda::std::ranges::input_range<NonInputSubrange>);
static_assert(!CanFormAsRvalueView<NonInputSubrange>);

int main(int, char**)
{
  return 0;
}
