//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cuda/__complex_>
#include <cuda/std/array>
#include <cuda/std/complex>
#include <cuda/std/tuple>
#include <cuda/std/utility>
#include <cuda/type_traits>

#include "test_macros.h"

template <class T>
TEST_FUNC void test_is_trivially_copyable()
{
  static_assert(cuda::is_trivially_copyable<T>{});
  static_assert(cuda::is_trivially_copyable<const T>{});
  static_assert(cuda::is_trivially_copyable_v<T>);
  static_assert(cuda::is_trivially_copyable_v<const T>);
}

template <class T>
struct AggregateWrapper
{
  T x;
};

template <class First, class Second>
struct AggregatePair
{
  First x;
  Second y;
};

struct TrivialPod
{
  int x;
  float y;
};

template <class T>
struct WithCopyAssignment
{
  T x;
  T y;

  // This test requires a user-provided copy assignment.
  // NOLINTNEXTLINE(modernize-use-equals-default)
  TEST_FUNC WithCopyAssignment& operator=(const WithCopyAssignment& other)
  {
    x = other.x;
    y = other.y;
    return *this;
  }
};

struct WithMoveAssignment
{
  int x;
  TEST_FUNC WithMoveAssignment& operator=(WithMoveAssignment&&) noexcept;
};

struct WithDefaultedCopyAssignment
{
  int x;
  WithDefaultedCopyAssignment& operator=(const WithDefaultedCopyAssignment&) = default;
};

struct WithDeletedCopyAssignment
{
  int x;
  WithDeletedCopyAssignment& operator=(const WithDeletedCopyAssignment&) = delete;
};

template <class T>
struct WithDefaultedConstructors
{
  T x;
  WithDefaultedConstructors(const WithDefaultedConstructors&) = default;
  WithDefaultedConstructors(WithDefaultedConstructors&&)      = default;
  TEST_FUNC WithDefaultedConstructors& operator=(const WithDefaultedConstructors&);
};

class NonTriviallyCopyable
{
public:
  TEST_FUNC NonTriviallyCopyable(const NonTriviallyCopyable&) {} // NOLINT
};

template <class T>
TEST_FUNC void test_is_trivially_copyable_compositions()
{
  test_is_trivially_copyable<T[4]>();
  test_is_trivially_copyable<cuda::std::array<T, 4>>();
  test_is_trivially_copyable<cuda::std::pair<T, T>>();
  test_is_trivially_copyable<cuda::std::tuple<T, T>>();
  test_is_trivially_copyable<cuda::std::complex<T>>();
  test_is_trivially_copyable<cuda::complex<T>>();

  test_is_trivially_copyable<AggregateWrapper<T>>();
  test_is_trivially_copyable<AggregateWrapper<AggregateWrapper<T>>>();
  static_assert(!cuda::is_trivially_copyable_v<WithCopyAssignment<T>>);
  static_assert(!cuda::is_trivially_copyable_v<AggregateWrapper<WithCopyAssignment<T>>>);
}

TEST_FUNC void test_composite_types()
{
  test_is_trivially_copyable<int[4]>();

  test_is_trivially_copyable<TrivialPod>();
  test_is_trivially_copyable<TrivialPod[2]>();
  test_is_trivially_copyable<WithDefaultedCopyAssignment>();
  test_is_trivially_copyable<WithDeletedCopyAssignment>();

  // cuda::std::array, pair, tuple, complex, and aggregate wrappers of trivially copyable types
  test_is_trivially_copyable_compositions<int>();
  test_is_trivially_copyable_compositions<float>();
  test_is_trivially_copyable<cuda::std::tuple<>>();

  // non-trivially copyable types
  static_assert(!cuda::is_trivially_copyable_v<NonTriviallyCopyable>);
  static_assert(!cuda::is_trivially_copyable_v<WithMoveAssignment>);
  static_assert(!cuda::is_trivially_copyable_v<WithDefaultedConstructors<int>>);
  static_assert(!cuda::is_trivially_copyable_v<const WithCopyAssignment<int>>);
  static_assert(!cuda::is_trivially_copyable_v<cuda::std::array<WithCopyAssignment<int>, 2>>);
}

TEST_FUNC void test_extended_fp_types()
{
#if _CCCL_HAS_NVFP16()
  test_is_trivially_copyable_compositions<__half>();
  test_is_trivially_copyable_compositions<__half2>();
#  if _CCCL_COMPILER(MSVC)
  static_assert(
    cuda::is_trivially_copyable_v<AggregateWrapper<const __half2>>
    == cuda::std::is_trivially_copyable_v<AggregateWrapper<const __half2>>); // NOLINT(cccl-prefer-cuda-traits)
#  else // _CCCL_COMPILER(MSVC)
  test_is_trivially_copyable<AggregateWrapper<const __half2>>();
#  endif // _CCCL_COMPILER(MSVC)
  static_assert(!cuda::is_trivially_copyable_v<WithDefaultedConstructors<__half2>>);
  test_is_trivially_copyable<AggregatePair<int, AggregateWrapper<__half2>>>();
  static_assert(!cuda::is_trivially_copyable_v<AggregatePair<__half2, WithCopyAssignment<int>>>);
#endif // _CCCL_HAS_NVFP16()

#if _CCCL_HAS_NVBF16()
  test_is_trivially_copyable_compositions<__nv_bfloat16>();
  test_is_trivially_copyable_compositions<__nv_bfloat162>();
#endif // _CCCL_HAS_NVBF16()
}

int main(int, char**)
{
  test_composite_types();
  test_extended_fp_types();
  return 0;
}
