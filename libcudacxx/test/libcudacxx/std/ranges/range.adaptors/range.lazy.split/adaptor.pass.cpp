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

struct Counted
{
  int n;
  int* calls;
  TEST_FUNC friend constexpr bool operator==(Counted x, Counted y)
  {
    ++*x.calls;
    return x.n == y.n;
  }
  TEST_FUNC friend constexpr bool operator!=(Counted x, Counted y)
  {
    return !(x == y);
  }
};

TEST_FUNC constexpr bool test()
{
  int calls       = 0;
  Counted elems[] = {{1, &calls}, {2, &calls}, {0, &calls}, {3, &calls}};
  auto parts      = elems | views::lazy_split(Counted{0, &calls});
  auto it         = parts.begin();
  auto first      = *it;
  auto inner      = first.begin();
  assert(calls == 0);
  assert(inner != first.end());
  assert(calls == 1);
  ++it;
  // Forward bases let an earlier token outlive the outer iterator's position.
  assert((*inner).n == 1);
  ++inner;
  assert((*inner).n == 2);
  assert(++inner == first.end());
  assert((*(*it).begin()).n == 3);
  assert(++it == parts.end());
  return true;
}

int main(int, char**)
{
  test();
#if defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif
  return 0;
}
