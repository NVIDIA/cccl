//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// move_iterator

#include <cuda/std/cstddef>
#include <cuda/std/iterator>

#include "test_iterators.h"
#include "test_macros.h"

using sized_it = random_access_iterator<int*>;
static_assert(cuda::std::sized_sentinel_for<sized_it, sized_it>);
static_assert(cuda::std::sized_sentinel_for<cuda::std::move_iterator<sized_it>, cuda::std::move_iterator<sized_it>>);

struct unsized_it
{
  using value_type      = int;
  using difference_type = cuda::std::ptrdiff_t;

  TEST_FUNC int& operator*() const;
  TEST_FUNC unsized_it& operator++();
  TEST_FUNC unsized_it operator++(int);
  TEST_FUNC friend bool operator==(const unsized_it&, const unsized_it&);
  TEST_FUNC friend bool operator!=(const unsized_it&, const unsized_it&);
  TEST_FUNC friend difference_type operator-(const unsized_it&, const unsized_it&);
};

template <>
inline constexpr bool cuda::std::disable_sized_sentinel_for<unsized_it, unsized_it> = true;

static_assert(cuda::std::forward_iterator<unsized_it>);
static_assert(!cuda::std::sized_sentinel_for<unsized_it, unsized_it>);
static_assert(
  !cuda::std::sized_sentinel_for<cuda::std::move_iterator<unsized_it>, cuda::std::move_iterator<unsized_it>>);

int main(int, char**)
{
  return 0;
}
