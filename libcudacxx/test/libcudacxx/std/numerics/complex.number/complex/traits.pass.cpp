//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/complex>

// template<class T>
// class complex
// {
// public:
//   using value_type = T;
//   ...
// };

#include <cuda/std/complex>
#include <cuda/std/type_traits>

#include "cuda_fp_types.h"
#include "test_macros.h"

// TODO(cccl 4.0): `complex<__half>` and `complex<__nv_bfloat16>` become trivially copyable
template <class T, bool TriviallyCopyable = true>
TEST_FUNC void test()
{
  using C = cuda::std::complex<T>;

  static_assert(cuda::std::is_default_constructible_v<C>);
  static_assert(!cuda::std::is_trivially_default_constructible_v<C> || _CCCL_TILE_COMPILATION());
  static_assert(cuda::std::is_nothrow_default_constructible_v<C>);

  static_assert(cuda::std::is_copy_constructible_v<C>);
  static_assert(cuda::std::is_trivially_copy_constructible_v<C> == TriviallyCopyable);
  static_assert(cuda::std::is_nothrow_copy_constructible_v<C>);

  static_assert(cuda::std::is_move_constructible_v<C>);
  static_assert(cuda::std::is_trivially_move_constructible_v<C> == TriviallyCopyable);
  static_assert(cuda::std::is_nothrow_move_constructible_v<C>);

  static_assert(cuda::std::is_copy_assignable_v<C>);
  static_assert(cuda::std::is_trivially_copy_assignable_v<C>);
  static_assert(cuda::std::is_nothrow_copy_assignable_v<C>);

  static_assert(cuda::std::is_move_assignable_v<C>);
  static_assert(cuda::std::is_trivially_move_assignable_v<C>);
  static_assert(cuda::std::is_nothrow_move_assignable_v<C>);

  static_assert(cuda::std::is_trivially_destructible_v<C>);
  static_assert(cuda::std::is_trivially_copyable_v<C> == TriviallyCopyable);
}

int main(int, char**)
{
  test<float>();
  test<double>();
#if _CCCL_HAS_LONG_DOUBLE()
  test<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()
#if _LIBCUDACXX_HAS_NVFP16()
  test<__half, CCCL_MAJOR_VERSION >= 4>();
#endif // _LIBCUDACXX_HAS_NVFP16()
#if _LIBCUDACXX_HAS_NVBF16()
  test<__nv_bfloat16, CCCL_MAJOR_VERSION >= 4>();
#endif // _LIBCUDACXX_HAS_NVBF16()

  return 0;
}
