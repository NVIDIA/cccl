//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr auto size() requires sized_range<V>;
// constexpr auto size() const requires sized_range<const V>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "test_macros.h"
#include "types.h"

template <class View>
_CCCL_CONCEPT HasSize = _CCCL_REQUIRES_EXPR((View), View v)((v.size()));

static_assert(HasSize<cuda::std::ranges::as_rvalue_view<ConstSizedView>&>);
static_assert(HasSize<cuda::std::ranges::as_rvalue_view<ConstSizedView> const&>);
static_assert(HasSize<cuda::std::ranges::as_rvalue_view<NonConstSizedView>&>);
static_assert(!HasSize<cuda::std::ranges::as_rvalue_view<NonConstSizedView> const&>);
static_assert(!HasSize<cuda::std::ranges::as_rvalue_view<UnsizedView>&>);
static_assert(!HasSize<cuda::std::ranges::as_rvalue_view<UnsizedView> const&>);

TEST_FUNC constexpr bool test()
{
  int a[] = {1, 2, 3, 4, 5};

  {
    bool size_called = false;
    cuda::std::ranges::as_rvalue_view<ConstSizedView> view(ConstSizedView(a, a + 3, &size_called));
    decltype(auto) size = view.size();
    static_assert(cuda::std::same_as<decltype(size), cuda::std::size_t>);
    assert(size == 3);
    assert(size_called);

    size_called          = false;
    decltype(auto) csize = cuda::std::as_const(view).size();
    static_assert(cuda::std::same_as<decltype(csize), cuda::std::size_t>);
    assert(csize == 3);
    assert(size_called);
  }

  {
    bool size_called = false;
    cuda::std::ranges::as_rvalue_view<NonConstSizedView> view(NonConstSizedView(a, a + 5, &size_called));
    decltype(auto) size = view.size();
    static_assert(cuda::std::same_as<decltype(size), int>);
    assert(size == 5);
    assert(size_called);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
