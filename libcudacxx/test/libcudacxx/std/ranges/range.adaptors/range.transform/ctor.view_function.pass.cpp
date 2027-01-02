//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr explicit transform_view(View, F); // explicit since C++23

#include <cuda/std/cassert>
#include <cuda/std/ranges>

#include "test_convertible.h"
#include "test_macros.h"

struct Range : cuda::std::ranges::view_base
{
  TEST_FUNC constexpr explicit Range(int* b, int* e)
      : begin_(b)
      , end_(e)
  {}
  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr int* end() const
  {
    return end_;
  }

private:
  int* begin_;
  int* end_;
};

struct F
{
  TEST_FUNC constexpr int operator()(int i) const
  {
    return i + 100;
  }
};

static_assert(!test_convertible<cuda::std::ranges::transform_view<Range, F>, Range, F>(),
              "This constructor must be explicit");

TEST_FUNC constexpr bool test()
{
  int buff[] = {1, 2, 3, 4, 5, 6, 7, 8};

  {
    Range range(buff, buff + 8);
    F f{};
    cuda::std::ranges::transform_view<Range, F> view(range, f);
    assert(view[0] == 101);
    assert(view[1] == 102);
    // ...
    assert(view[7] == 108);
  }

  {
    Range range(buff, buff + 8);
    F f{};
    cuda::std::ranges::transform_view<Range, F> view{range, f};
    assert(view[0] == 101);
    assert(view[1] == 102);
    // ...
    assert(view[7] == 108);
  }

  return true;
}

int main(int, char**)
{
  test();
#ifdef _CCCL_BUILTIN_ADDRESSOF
  static_assert(test());
#endif // _CCCL_BUILTIN_ADDRESSOF

  return 0;
}
