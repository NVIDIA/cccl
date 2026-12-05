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

// class enumerate_view::iterator

// friend constexpr auto iter_move(const iterator& i)
//   noexcept(noexcept(ranges::iter_move(i.current_)) &&
//             is_nothrow_move_constructible_v<range_rvalue_reference_t<Base>>);

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/memory>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "../../range.zip/types.h"
#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"

struct ThrowingMove
{
  ThrowingMove() = default;
  TEST_FUNC ThrowingMove(ThrowingMove&&) {} // NOLINT(performance-noexcept-move-constructor)
};

template <class Iterator, bool HasNoexceptIterMove>
TEST_FUNC constexpr void test()
{
  using Sentinel          = sentinel_wrapper<Iterator>;
  using View              = MinimalView<Iterator, Sentinel>;
  using EnumerateView     = cuda::std::ranges::enumerate_view<View>;
  using EnumerateIterator = cuda::std::ranges::iterator_t<EnumerateView>;

  cuda::std::array array{0, 1, 2, 3, 4};

  {
    // Underlying iter_move may not trow.
    View mv{Iterator(cuda::std::to_address(base(array.begin()))),
            Sentinel(Iterator(cuda::std::to_address(base(array.end()))))};
    EnumerateView ev{cuda::std::move(mv)};
    EnumerateIterator const it = ev.begin();

    auto&& result = iter_move(it);

    using DifferenceT = cuda::std::iter_difference_t<EnumerateIterator>;
    static_assert(cuda::std::is_same_v<decltype(result), cuda::std::tuple<DifferenceT, int&&>&&>);

    assert(cuda::std::get<0>(result) == 0);
    assert(&cuda::std::get<1>(result) == cuda::std::to_address(base(array.begin())));

    static_assert(noexcept(iter_move(it)) == HasNoexceptIterMove);
  }

#if !TEST_COMPILER(NVRTC)
  {
    // !is_nothrow_move_constructible_v<range_rvalue_reference_t<Base>>
    // underlying iter_move may throw.
    auto throwingMoveRange = cuda::std::views::iota(0, 9) | cuda::std::views::transform([](auto) noexcept {
                               return ThrowingMove{};
                             });
    cuda::std::ranges::enumerate_view v(throwingMoveRange);
    auto it = v.begin();
    static_assert(!noexcept(cuda::std::ranges::iter_move(it)));
  }
#endif // !TEST_COMPILER(NVRTC)

  // adltest::IterMoveSwapRange is only usable in constant expressions since C++20.
  if (TEST_STD_VER >= 2020 || !TEST_IS_CONSTANT_EVALUATED())
  {
    // Underlying iterator iter_move is called through ranges::iter_move.
    adltest::IterMoveSwapRange r1{};
    assert(r1.iter_move_called_times == 0);
    cuda::std::ranges::enumerate_view v(r1);
    auto it = v.begin();

    (void) cuda::std::ranges::iter_move(it);
    assert(r1.iter_move_called_times == 1);

    (void) cuda::std::ranges::iter_move(it);
    assert(r1.iter_move_called_times == 2);
  }
}

TEST_FUNC constexpr bool test()
{
  // clang-format off
  test<cpp17_input_iterator<int*>,                /* noexcept */ false>();
  test<cpp20_input_iterator<int*>,                /* noexcept */ false>();
  test<forward_iterator<int*>,                    /* noexcept */ false>();
  test<bidirectional_iterator<int*>,              /* noexcept */ false>();
  test<random_access_iterator<int*>,              /* noexcept */ false>();
  test<contiguous_iterator<int*>,                 /* noexcept */ false>();
  test<int*,                                      /* noexcept */ true>();
  test<MaybeNoexceptIterMoveInputIterator<true>,  /* noexcept */ true>();
  test<MaybeNoexceptIterMoveInputIterator<false>, /* noexcept */ false>();
  // clang-format on

  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020 || defined(_CCCL_BUILTIN_IS_CONSTANT_EVALUATED)
  static_assert(test());
#endif // TEST_STD_VER >= 2020 || defined(_CCCL_BUILTIN_IS_CONSTANT_EVALUATED)

  return 0;
}
