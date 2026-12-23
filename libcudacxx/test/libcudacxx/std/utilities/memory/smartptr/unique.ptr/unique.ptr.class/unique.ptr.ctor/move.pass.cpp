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

// UNSUPPORTED: enable-tile
// error: assertion failed

// <memory>

// unique_ptr

// Test unique_ptr move ctor

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/utility>

#include <nv/target>

#include "deleter_types.h"
#include "test_macros.h"
#include "unique_ptr_test_helper.h"

//=============================================================================
// TESTING unique_ptr(unique_ptr&&)
//
// Concerns
//   1 The moved from pointer is empty and the new pointer stores the old value.
//   2 The only requirement on the deleter is that it is MoveConstructible
//     or a reference.
//   3 The constructor works for explicitly moved values (i.e. cuda::std::move(x))
//   4 The constructor works for true temporaries (e.g. a return value)
//
// Plan
//  1 Explicitly construct unique_ptr<T, D> for various deleter types 'D'.
//    check that the value and deleter have been properly moved. (C-1,2,3)
//
//  2 Use the expression 'sink(source())' to move construct a unique_ptr<T, D>
//    from a temporary. 'source' should return the unique_ptr by value and
//    'sink' should accept the unique_ptr by value. (C-1,2,4)

template <class VT>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 cuda::std::unique_ptr<VT> source1()
{
  return cuda::std::unique_ptr<VT>(newValue<VT>(1));
}

template <class VT>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 cuda::std::unique_ptr<VT, Deleter<VT>> source2()
{
  return cuda::std::unique_ptr<VT, Deleter<VT>>(newValue<VT>(1), Deleter<VT>(5));
}

template <class VT>
TEST_HOST_DEVICE_FUNC cuda::std::unique_ptr<VT, NCDeleter<VT>&> source3()
{
  static NCDeleter<VT> d(5);
  return cuda::std::unique_ptr<VT, NCDeleter<VT>&>(newValue<VT>(1), d);
}

template <class VT>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 void sink1(cuda::std::unique_ptr<VT> p)
{
  assert(p.get() != nullptr);
}

template <class VT>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 void sink2(cuda::std::unique_ptr<VT, Deleter<VT>> p)
{
  assert(p.get() != nullptr);
  assert(p.get_deleter().state() == 5);
}

template <class VT>
TEST_HOST_DEVICE_FUNC void sink3(cuda::std::unique_ptr<VT, NCDeleter<VT>&> p)
{
  assert(p.get() != nullptr);
  assert(p.get_deleter().state() == 5);
  assert(&p.get_deleter() == &source3<VT>().get_deleter());
}

template <class ValueT>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 void test_sfinae()
{
  using U = cuda::std::unique_ptr<ValueT>;
  { // Ensure unique_ptr is non-copyable
    static_assert((!cuda::std::is_constructible<U, U const&>::value));
    static_assert((!cuda::std::is_constructible<U, U&>::value));
  }
}

template <bool IsArray>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 void test_basic()
{
  using VT               = typename cuda::std::conditional<!IsArray, A, A[]>::type;
  const int expect_alive = IsArray ? 5 : 1;
  {
    using APtr = cuda::std::unique_ptr<VT>;
    APtr s(newValue<VT>(expect_alive));
    A* p    = s.get();
    APtr s2 = cuda::std::move(s);
    assert(s2.get() == p);
    assert(s.get() == 0);
    if (!TEST_IS_CONSTANT_EVALUATED_CXX23())
    {
      assert(A_count == expect_alive);
    }
  }
  if (!TEST_IS_CONSTANT_EVALUATED_CXX23())
  {
    assert(A_count == 0);
  }
  {
    using MoveDel = Deleter<VT>;
    using APtr    = cuda::std::unique_ptr<VT, MoveDel>;
    MoveDel d(5);
    APtr s(newValue<VT>(expect_alive), cuda::std::move(d));
    assert(d.state() == 0);
    assert(s.get_deleter().state() == 5);
    A* p    = s.get();
    APtr s2 = cuda::std::move(s);
    assert(s2.get() == p);
    assert(s.get() == 0);
    if (!TEST_IS_CONSTANT_EVALUATED_CXX23())
    {
      assert(A_count == expect_alive);
    }
    assert(s2.get_deleter().state() == 5);
    assert(s.get_deleter().state() == 0);
  }
  if (!TEST_IS_CONSTANT_EVALUATED_CXX23())
  {
    assert(A_count == 0);
  }
  {
    using NonCopyDel = NCDeleter<VT>;
    using APtr       = cuda::std::unique_ptr<VT, NonCopyDel&>;

    NonCopyDel d;
    APtr s(newValue<VT>(expect_alive), d);
    A* p    = s.get();
    APtr s2 = cuda::std::move(s);
    assert(s2.get() == p);
    assert(s.get() == 0);
    if (!TEST_IS_CONSTANT_EVALUATED_CXX23())
    {
      assert(A_count == expect_alive);
    }
    d.set_state(6);
    assert(s2.get_deleter().state() == d.state());
    assert(s.get_deleter().state() == d.state());
  }
  if (!TEST_IS_CONSTANT_EVALUATED_CXX23())
  {
    assert(A_count == 0);
  }
  {
    sink1<VT>(source1<VT>());
    if (!TEST_IS_CONSTANT_EVALUATED_CXX23())
    {
      assert(A_count == 0);
    }
    sink2<VT>(source2<VT>());
    if (!TEST_IS_CONSTANT_EVALUATED_CXX23())
    {
      assert(A_count == 0);
    }
  }
  if (!TEST_IS_CONSTANT_EVALUATED_CXX23())
  {
    assert(A_count == 0);
  }
}

template <class VT>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 void test_noexcept()
{
  {
    using U = cuda::std::unique_ptr<VT>;
    static_assert(cuda::std::is_nothrow_move_constructible<U>::value);
  }
  {
    using U = cuda::std::unique_ptr<VT, Deleter<VT>>;
    static_assert(cuda::std::is_nothrow_move_constructible<U>::value);
  }
  {
    using U = cuda::std::unique_ptr<VT, NCDeleter<VT>&>;
    static_assert(cuda::std::is_nothrow_move_constructible<U>::value);
  }
  {
    using U = cuda::std::unique_ptr<VT, const NCConstDeleter<VT>&>;
    static_assert(cuda::std::is_nothrow_move_constructible<U>::value);
  }
}

TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 bool test()
{
  {
    test_basic</*IsArray*/ false>();
    test_sfinae<int>();
    test_noexcept<int>();
  }
  {
    test_basic</*IsArray*/ true>();
    test_sfinae<int[]>();
    test_noexcept<int[]>();
  }

  return true;
}

template <bool IsArray>
TEST_HOST_DEVICE_FUNC void test_sink3()
{
  NV_IF_TARGET(NV_IS_HOST, ({
                 using VT = typename cuda::std::conditional<!IsArray, A, A[]>::type;
                 sink3<VT>(source3<VT>());
                 assert(A_count == 0);
               }))
}

int main(int, char**)
{
  test_sink3</*IsArray*/ false>();
  test_sink3</*IsArray*/ true>();
  test();
#if TEST_STD_VER >= 2023
  static_assert(test());
#endif // TEST_STD_VER >= 2023

  return 0;
}
