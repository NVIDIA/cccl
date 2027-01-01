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

// constexpr unique_ptr(nullptr_t);  // constexpr since C++23

#include <cuda/std/__memory_>
#include <cuda/std/cassert>

#include "deleter_types.h"
#include "test_macros.h"
#include "unique_ptr_test_helper.h"

#if !TEST_CUDA_COMPILER(NVRTC) // no dynamic initialization
_CCCL_CONSTINIT cuda::std::unique_ptr<int> global_static_unique_ptr_single(nullptr);
_CCCL_CONSTINIT cuda::std::unique_ptr<int[]> global_static_unique_ptr_runtime(nullptr);
#endif // TEST_CUDA_COMPILER(NVRTC)

struct NonDefaultDeleter
{
  NonDefaultDeleter() = delete;
  TEST_HOST_DEVICE_FUNC void operator()(void*) const {}
};

template <class VT>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 void test_basic()
{
  {
    using U1 = cuda::std::unique_ptr<VT>;
    using U2 = cuda::std::unique_ptr<VT, Deleter<VT>>;
    static_assert(cuda::std::is_nothrow_constructible<U1, decltype(nullptr)>::value);
    static_assert(cuda::std::is_nothrow_constructible<U2, decltype(nullptr)>::value);
  }
  {
    cuda::std::unique_ptr<VT> p(nullptr);
    assert(p.get() == 0);
  }
  {
    cuda::std::unique_ptr<VT, NCDeleter<VT>> p(nullptr);
    assert(p.get() == 0);
    assert(p.get_deleter().state() == 0);
  }
  {
    cuda::std::unique_ptr<VT, DefaultCtorDeleter<VT>> p(nullptr);
    assert(p.get() == 0);
    assert(p.get_deleter().state() == 0);
  }
}

template <class VT>
TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 void test_sfinae()
{
  { // the constructor does not participate in overload resolution when
    // the deleter is a pointer type
    using U = cuda::std::unique_ptr<VT, void (*)(void*)>;
    static_assert(!cuda::std::is_constructible<U, decltype(nullptr)>::value);
  }
  { // the constructor does not participate in overload resolution when
    // the deleter is not default constructible
    using Del = CDeleter<VT>;
    using U1  = cuda::std::unique_ptr<VT, NonDefaultDeleter>;
    using U2  = cuda::std::unique_ptr<VT, Del&>;
    using U3  = cuda::std::unique_ptr<VT, Del const&>;
    static_assert(!cuda::std::is_constructible<U1, decltype(nullptr)>::value);
    static_assert(!cuda::std::is_constructible<U2, decltype(nullptr)>::value);
    static_assert(!cuda::std::is_constructible<U3, decltype(nullptr)>::value);
  }
}

#if !_CCCL_CUDA_COMPILATION()
DEFINE_AND_RUN_IS_INCOMPLETE_TEST({
  {
    doIncompleteTypeTest(0, nullptr);
  }
  checkNumIncompleteTypeAlive(0);
  {
    doIncompleteTypeTest<IncompleteType, NCDeleter<IncompleteType>>(0, nullptr);
  }
  checkNumIncompleteTypeAlive(0);
  {
    doIncompleteTypeTest<IncompleteType[]>(0, nullptr);
  }
  checkNumIncompleteTypeAlive(0);
  {
    doIncompleteTypeTest<IncompleteType[], NCDeleter<IncompleteType[]>>(0, nullptr);
  }
  checkNumIncompleteTypeAlive(0);
})
#endif // !_CCCL_CUDA_COMPILATION()

TEST_HOST_DEVICE_FUNC TEST_CONSTEXPR_CXX23 bool test()
{
  {
    test_basic<int>();
    test_sfinae<int>();
  }
  {
    test_basic<int[]>();
    test_sfinae<int[]>();
  }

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
