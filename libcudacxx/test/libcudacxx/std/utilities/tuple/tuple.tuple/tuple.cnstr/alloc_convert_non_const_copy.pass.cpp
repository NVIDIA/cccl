//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// test_allocator and the uses-allocator constructors in copy_move_types.h are host-only.
// UNSUPPORTED: nvrtc

// <cuda/std/tuple>

// template <class... Types>
// template<class Alloc, class... UTypes>
//   constexpr explicit(see below)
//     tuple<Types...>::tuple(allocator_arg_t, const Alloc& a, tuple<UTypes...>&);
//
// Constraints:
//  sizeof...(Types) equals sizeof...(UTypes) &&
//  (is_constructible_v<Types, decltype(get<I>(FWD(u)))> && ...) is true &&
//  (
//    sizeof...(Types) is not 1 ||
//    (
//      !is_convertible_v<decltype(u), T> &&
//      !is_constructible_v<T, decltype(u)> &&
//      !is_same_v<T, U>
//    )
//  )

#include <cuda/std/cassert>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include <nv/target>

#include "copy_move_types.h"
#include "test_allocator.h"
#include "test_macros.h"

struct ImplicitLvalue
{
  int* ptr_{};

  TEST_FUNC constexpr ImplicitLvalue(int& x)
      : ptr_(&x)
  {}

  TEST_FUNC ImplicitLvalue(const int&) = delete;
};

struct ExplicitLvalue
{
  int* ptr_{};

  TEST_FUNC explicit constexpr ExplicitLvalue(int& x)
      : ptr_(&x)
  {}

  TEST_FUNC ExplicitLvalue(const int&) = delete;
};

// test: The expression inside explicit is equivalent to:
// !(is_convertible_v<decltype(get<I>(FWD(u))), Types> && ...)
static_assert(ImplicitlyConstructible<cuda::std::tuple<ConvertibleFrom<MutableCopy>>,
                                      cuda::std::allocator_arg_t,
                                      const test_allocator<int>&,
                                      cuda::std::tuple<MutableCopy>&>);

static_assert(ImplicitlyConstructible<cuda::std::tuple<ConvertibleFrom<MutableCopy>, ConvertibleFrom<MutableCopy>>,
                                      cuda::std::allocator_arg_t,
                                      const test_allocator<int>&,
                                      cuda::std::tuple<MutableCopy, MutableCopy>&>);

static_assert(!ImplicitlyConstructible<cuda::std::tuple<ExplicitConstructibleFrom<MutableCopy>>,
                                       cuda::std::allocator_arg_t,
                                       const test_allocator<int>&,
                                       cuda::std::tuple<MutableCopy>&>);

static_assert(
  !ImplicitlyConstructible<cuda::std::tuple<ExplicitConstructibleFrom<MutableCopy>, ConvertibleFrom<MutableCopy>>,
                           cuda::std::allocator_arg_t,
                           const test_allocator<int>&,
                           cuda::std::tuple<MutableCopy, MutableCopy>&>);

bool test()
{
  {
    using Source = cuda::std::tuple<int>;
    using Dest   = cuda::std::tuple<int&>;

    static_assert(cuda::std::is_constructible_v<Dest, cuda::std::allocator_arg_t, const test_allocator<int>&, Source&>);
    static_assert(
      !cuda::std::is_constructible_v<Dest, cuda::std::allocator_arg_t, const test_allocator<int>&, const Source&>);

    Source src(42);
    Dest dst(cuda::std::allocator_arg, test_allocator<int>{}, src);
    assert(&cuda::std::get<0>(dst) == &cuda::std::get<0>(src));
  }
  {
    using Source = cuda::std::tuple<int>;
    using Dest   = cuda::std::tuple<ExplicitLvalue>;

    static_assert(cuda::std::is_constructible_v<Dest, cuda::std::allocator_arg_t, const test_allocator<int>&, Source&>);
    static_assert(
      !cuda::std::is_constructible_v<Dest, cuda::std::allocator_arg_t, const test_allocator<int>&, const Source&>);

    Source src(42);
    Dest dst(cuda::std::allocator_arg, test_allocator<int>{}, src);
    assert(cuda::std::get<0>(dst).ptr_ == &cuda::std::get<0>(src));
  }

  // test implicit conversions.
  // sizeof...(Types) == 1
  {
    cuda::std::tuple<MutableCopy> t1{1};
    cuda::std::tuple<ConvertibleFrom<MutableCopy>> t2 = {cuda::std::allocator_arg, test_allocator<int>{}, t1};
    assert(cuda::std::get<0>(t2).v.val == 1);
    assert(cuda::std::get<0>(t2).alloc_constructed);
  }

  // test implicit conversions.
  // sizeof...(Types) > 1
  {
    cuda::std::tuple<MutableCopy, int> t1{1, 2};
    cuda::std::tuple<ConvertibleFrom<MutableCopy>, int> t2 = {cuda::std::allocator_arg, test_allocator<int>{}, t1};
    assert(cuda::std::get<0>(t2).v.val == 1);
    assert(cuda::std::get<1>(t2) == 2);
    assert(cuda::std::get<0>(t2).alloc_constructed);
  }

  // test explicit conversions.
  // sizeof...(Types) == 1
  {
    cuda::std::tuple<MutableCopy> t1{1};
    cuda::std::tuple<ExplicitConstructibleFrom<MutableCopy>> t2{cuda::std::allocator_arg, test_allocator<int>{}, t1};
    assert(cuda::std::get<0>(t2).v.val == 1);
    assert(cuda::std::get<0>(t2).alloc_constructed);
  }

  // test explicit conversions.
  // sizeof...(Types) > 1
  {
    cuda::std::tuple<MutableCopy, int> t1{1, 2};
    cuda::std::tuple<ExplicitConstructibleFrom<MutableCopy>, int> t2{
      cuda::std::allocator_arg, test_allocator<int>{}, t1};
    assert(cuda::std::get<0>(t2).v.val == 1);
    assert(cuda::std::get<1>(t2) == 2);
    assert(cuda::std::get<0>(t2).alloc_constructed);
  }

  // test constraints

  // sizeof...(Types) != sizeof...(UTypes)
  static_assert(!cuda::std::is_constructible_v<cuda::std::tuple<int, int>,
                                               cuda::std::allocator_arg_t,
                                               const test_allocator<int>&,
                                               cuda::std::tuple<int>&>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::tuple<int>,
                                               cuda::std::allocator_arg_t,
                                               const test_allocator<int>&,
                                               cuda::std::tuple<int, int>&>);
  static_assert(!cuda::std::is_constructible_v<cuda::std::tuple<int, int, int>,
                                               cuda::std::allocator_arg_t,
                                               const test_allocator<int>&,
                                               cuda::std::tuple<int, int>&>);

  // !(is_constructible_v<Types, decltype(get<I>(FWD(u)))> && ...)
  static_assert(!cuda::std::is_constructible_v<cuda::std::tuple<int, NoConstructorFromInt>,
                                               cuda::std::allocator_arg_t,
                                               const test_allocator<int>&,
                                               cuda::std::tuple<int, int>&>);

  // sizeof...(Types) == 1 && other branch of "||" satisfied
  {
    cuda::std::tuple<TracedCopyMove> t1{};
    cuda::std::tuple<ConvertibleFrom<TracedCopyMove>> t2{cuda::std::allocator_arg, test_allocator<int>{}, t1};
    assert(nonConstCopyCtrCalled(cuda::std::get<0>(t2).v));
    assert(cuda::std::get<0>(t2).alloc_constructed);
  }

  // sizeof...(Types) == 1 && is_same_v<T, U>
  {
    cuda::std::tuple<TracedCopyMove> t1{};
    cuda::std::tuple<TracedCopyMove> t2{cuda::std::allocator_arg, test_allocator<int>{}, t1};
    assert(!nonConstCopyCtrCalled(cuda::std::get<0>(t2)));
    assert(cuda::std::get<0>(t2).alloc_constructed);
  }

  // sizeof...(Types) != 1
  {
    cuda::std::tuple<TracedCopyMove, TracedCopyMove> t1{};
    cuda::std::tuple<TracedCopyMove, TracedCopyMove> t2{cuda::std::allocator_arg, test_allocator<int>{}, t1};
    assert(nonConstCopyCtrCalled(cuda::std::get<0>(t2)));
    assert(cuda::std::get<0>(t2).alloc_constructed);
  }

  // These two test points cause gcc to ICE, because it cannot follow the (intentionally)
  // pathological construction chains and ends up thinking that __tuple_constructible is
  // self-referential.
#if !TEST_COMPILER(GCC, <, 13)
  // sizeof...(Types) == 1 && is_convertible_v<decltype(u), T>
  {
    cuda::std::tuple<CvtFromTupleRef> t1{};
    cuda::std::tuple<ConvertibleFrom<CvtFromTupleRef>> t2{cuda::std::allocator_arg, test_allocator<int>{}, t1};
    assert(!nonConstCopyCtrCalled(cuda::std::get<0>(t2).v));
    assert(cuda::std::get<0>(t2).alloc_constructed);
  }

  // sizeof...(Types) == 1 && is_constructible_v<decltype(u), T>
  {
    cuda::std::tuple<ExplicitCtrFromTupleRef> t1{};
    cuda::std::tuple<ConvertibleFrom<ExplicitCtrFromTupleRef>> t2{cuda::std::allocator_arg, test_allocator<int>{}, t1};
    assert(!nonConstCopyCtrCalled(cuda::std::get<0>(t2).v));
    assert(cuda::std::get<0>(t2).alloc_constructed);
  }
#endif // !TEST_COMPILER(GCC, <, 13)
  return true;
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, ({ test(); }))
  return 0;
}
