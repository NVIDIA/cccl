//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

static_assert(__cccl_lib_ranges_chunk == 202202L);
static_assert(!cuda::std::is_invocable_v<decltype(views::chunk), int, int>);
static_assert(!cuda::std::is_invocable_v<decltype(views::chunk), int (&)[2], int*>);

TEST_FUNC constexpr bool test()
{
  int values[] = {1, 2, 3, 4, 5};
  ranges::chunk_view chunks{values, 2};
  using View = decltype(chunks);
  static_assert(cuda::std::same_as<View, decltype(views::chunk(values, 2))>);
  static_assert(ranges::random_access_range<const View>);
  static_assert(ranges::common_range<View>);
  static_assert(ranges::borrowed_range<View>);
  static_assert(!ranges::contiguous_range<View>);
  static_assert(
    cuda::std::same_as<typename ranges::iterator_t<View>::iterator_category, cuda::std::input_iterator_tag>);
  assert(chunks.base().begin() == values);
  assert(chunks.size() == 3);
  assert(chunks.begin().base() == values);
  assert(chunks[2].size() == 1);
  assert(chunks[2][0] == 5);
  assert(cuda::std::as_const(chunks).size() == 3);
  auto it = chunks.end();
  assert((*--it)[0] == 5);
  assert((*--it)[0] == 3);
  assert((*(it++))[0] == 3);
  assert(it == 2 + chunks.begin());
  assert(chunks.end() - it == 1);
  assert(chunks.begin() - chunks.end() == -3);
  assert(it[-1][1] == 4);
  it -= 2;
  assert(it == chunks.begin());
  assert(it < chunks.end());
  it += 3;
  assert(it == chunks.end());
  it -= 2;
  assert((*it)[0] == 3);
  assert(cuda::std::move(chunks).base().end() == values + 5);

  auto empty = views::empty<int> | views::chunk(2);
  assert(empty.empty());
  auto wide = values | views::chunk(12);
  assert(wide.size() == 1);
  assert((*wide.begin()).size() == 5);
  assert((*(wide.end() - 1))[4] == 5);
  auto single  = views::single(3) | views::chunk(1);
  using Single = decltype(single);
  static_assert(!ranges::borrowed_range<Single>);
  static_assert(cuda::std::convertible_to<ranges::iterator_t<Single>, ranges::iterator_t<const Single>>);
  ranges::iterator_t<const Single> pos = single.begin();
  assert((*pos)[0] == 3);
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
