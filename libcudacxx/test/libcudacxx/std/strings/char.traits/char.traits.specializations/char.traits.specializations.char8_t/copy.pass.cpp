//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/__string_>
#include <cuda/std/cassert>
#include <cuda/std/cstddef>

#include "test_macros.h"

TEST_FUNC constexpr bool test()
{
#if _CCCL_HAS_CHAR8_T()
  char8_t s1[]  = {1, 2, 3};
  char8_t s2[3] = {0};
  assert(cuda::std::char_traits<char8_t>::copy(s2, s1, 3) == s2);
  assert(s2[0] == char8_t(1));
  assert(s2[1] == char8_t(2));
  assert(s2[2] == char8_t(3));
  assert(cuda::std::char_traits<char8_t>::copy(NULL, s1, 0) == NULL);
  assert(cuda::std::char_traits<char8_t>::copy(s1, NULL, 0) == s1);
#endif // _CCCL_HAS_CHAR8_T()

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
