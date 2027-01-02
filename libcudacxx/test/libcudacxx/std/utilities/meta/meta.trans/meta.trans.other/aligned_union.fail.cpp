//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Test the incomplete type error independently of the C++23 deprecation.
// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_IGNORE_DEPRECATED_API

// type_traits

// aligned_union<size_t Len, class ...Types>

#include <cuda/std/type_traits>

class A; // Incomplete

int main(int, char**)
{
  using T1 = cuda::std::aligned_union<10, A>::type;

  return 0;
}
