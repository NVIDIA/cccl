//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// cuda::std::ranges::chunk_by_view and cuda::std::views::chunk_by

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/functional>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_convertible.h"
#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

static_assert(__cccl_lib_ranges_chunk_by == 202202L);

template <class View, class Pred>
_CCCL_CONCEPT CanFormChunkByView = _CCCL_REQUIRES_EXPR((View, Pred), )(typename(ranges::chunk_by_view<View, Pred>));

template <class View>
_CCCL_CONCEPT HasLvalueBase = _CCCL_REQUIRES_EXPR((View), View& view)((view.base()));

struct NonCopyable
{
  NonCopyable(const NonCopyable&) = delete;
  TEST_FUNC bool operator()(int, int) const;
};

using View      = ranges::subrange<int*>;
using InputOnly = ranges::subrange<cpp17_input_iterator<int*>, sentinel_wrapper<cpp17_input_iterator<int*>>>;
using Pred      = ranges::less_equal;
using ChunkBy   = decltype(views::chunk_by);

static_assert(CanFormChunkByView<View, Pred>);
static_assert(!test_convertible<ranges::chunk_by_view<View, Pred>, View, Pred>());
static_assert(!CanFormChunkByView<int[2], Pred>);
static_assert(!CanFormChunkByView<InputOnly, Pred>);
static_assert(!CanFormChunkByView<View, Pred&>);
static_assert(!CanFormChunkByView<View, NonCopyable>);
static_assert(!CanFormChunkByView<View, int>);
static_assert(!cuda::std::is_invocable_v<ChunkBy, InputOnly, Pred>);
static_assert(!cuda::std::is_invocable_v<ChunkBy, View, NonCopyable>);
static_assert(!cuda::std::is_invocable_v<ChunkBy, int, Pred>);
static_assert(!cuda::std::is_invocable_v<ChunkBy, View, int>);

struct Element
{
  int value;

  TEST_FUNC constexpr bool adjacent(const Element& next) const
  {
    return next.value == value + 1;
  }
};

TEST_FUNC constexpr bool test()
{
  int values[] = {1, 2, 2, 0, 3};
  Pred pred;
  ranges::chunk_by_view direct(values, pred);
  auto adapted = views::chunk_by(values, pred);
  auto piped   = values | views::chunk_by(pred);

  using Expected = ranges::chunk_by_view<ranges::ref_view<int[5]>, Pred>;
  static_assert(cuda::std::same_as<decltype(direct), Expected>);
  static_assert(cuda::std::same_as<decltype(adapted), Expected>);
  static_assert(cuda::std::same_as<decltype(piped), Expected>);
  static_assert(!cuda::std::default_initializable<Expected>);
  static_assert(cuda::std::same_as<decltype(direct.pred()), const Pred&>);
  static_assert(cuda::std::same_as<decltype(direct.base()), ranges::ref_view<int[5]>>);
  assert(direct.base().begin() == values);
  assert((*adapted.begin()).end() == values + 3);
  assert((*piped.begin()).end() == values + 3);

  auto reverse_chunks = views::chunk_by(pred) | views::reverse;
  auto reversed       = values | reverse_chunks;
  assert((*reversed.begin()).begin() == values + 3);

  // An owning view can only be moved out.
  auto owned = views::chunk_by(cuda::std::array<int, 2>{4, 5}, pred);
  static_assert(!HasLvalueBase<decltype(owned)>);
  auto base = cuda::std::move(owned).base();
  static_assert(cuda::std::same_as<decltype(base), ranges::owning_view<cuda::std::array<int, 2>>>);
  assert(*base.begin() == 4);

  // A pointer to a member function requires invoking the predicate through invoke.
  Element elements[] = {{1}, {2}, {3}, {8}};
  auto chunks        = elements | views::chunk_by(&Element::adjacent);
  assert((*chunks.begin()).end() == elements + 3);
  assert((*--chunks.end()).begin() == elements + 3);
  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif // TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  return 0;
}
