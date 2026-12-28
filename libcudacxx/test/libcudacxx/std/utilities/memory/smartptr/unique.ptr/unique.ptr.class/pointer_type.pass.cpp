//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: dynamic allocation is not supported in tile mode

// <memory>

// unique_ptr

// Test unique_ptr::pointer type

#include <cuda/std/__memory_>
#include <cuda/std/type_traits>

#include "test_macros.h"

struct Deleter
{
  struct pointer
  {};
};

#if !TEST_COMPILER(GCC) && !TEST_COMPILER(MSVC)
struct D2
{
private:
  using pointer = void;
};
#endif // !TEST_COMPILER(GCC) && !TEST_COMPILER(MSVC)

#if !TEST_CUDA_COMPILER(NVRTC) // A class static data member with non-const type is considered a host variable
struct D3
{
  static long pointer;
};
#endif // !TEST_CUDA_COMPILER(NVRTC)

template <bool IsArray>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 void test_basic()
{
  using VT = typename cuda::std::conditional<IsArray, int[], int>::type;
  {
    using P = cuda::std::unique_ptr<VT>;
    static_assert((cuda::std::is_same<typename P::pointer, int*>::value));
  }
  {
    using P = cuda::std::unique_ptr<VT, Deleter>;
    static_assert((cuda::std::is_same<typename P::pointer, Deleter::pointer>::value));
  }
#if !TEST_COMPILER(GCC) && !TEST_COMPILER(MSVC)
  {
    using P = cuda::std::unique_ptr<VT, D2>;
    static_assert(cuda::std::is_same<typename P::pointer, int*>::value);
  }
#endif // !TEST_COMPILER(GCC) && !TEST_COMPILER(MSVC)
#if !TEST_CUDA_COMPILER(NVRTC)
  {
    using P = cuda::std::unique_ptr<VT, D3>;
    static_assert(cuda::std::is_same<typename P::pointer, int*>::value);
  }
#endif // !TEST_CUDA_COMPILER(NVRTC)
}

TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 bool test()
{
  test_basic</*IsArray*/ false>();
  test_basic<true>();

  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2023
  static_assert(test());
#endif // TEST_STD_VER >= 2023

  return 0;
}
