//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: libcpp-has-no-threads, pre-sm-60
// UNSUPPORTED: windows && pre-sm-70
//  ... test crashes clang

// UNSUPPORTED: force-tile
// error: asm statement is unsupported in tile code

// <cuda/std/atomic>

// template <class Integral>
//     Integral
//     atomic_fetch_sub_explicit(volatile atomic<Integral>* obj, Integral op,
//                               memory_order m);
// template <class Integral>
//     Integral
//     atomic_fetch_sub_explicit(atomic<Integral>* obj, Integral op,
//                               memory_order m);
//
// template <class T>
//     T*
//     atomic_fetch_sub_explicit(volatile atomic<T*>* obj, ptrdiff_t op,
//                               memory_order m);
// template <class T>
//     T*
//     atomic_fetch_sub_explicit(atomic<T*>* obj, ptrdiff_t op, memory_order m);

#include <cuda/std/atomic>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>

#include <nv/target>

#include "atomic_helpers.h"
#include "cuda_space_selector.h"
#include "test_macros.h"

template <class T, template <typename, typename> class Selector, cuda::thread_scope>
struct TestFn
{
  TEST_HOST_DEVICE_FUNC void operator()() const
  {
    {
      using A = cuda::std::atomic<T>;
      Selector<A, constructor_initializer> sel;
      A& t = *sel.construct();
      cuda::std::atomic_init(&t, T(3));
      assert(cuda::std::atomic_fetch_sub_explicit(&t, T(2), cuda::std::memory_order_seq_cst) == T(3));
      assert(t == T(1));
    }
    {
      using A = cuda::std::atomic<T>;
      Selector<volatile A, constructor_initializer> sel;
      volatile A& t = *sel.construct();
      cuda::std::atomic_init(&t, T(3));
      assert(cuda::std::atomic_fetch_sub_explicit(&t, T(2), cuda::std::memory_order_seq_cst) == T(3));
      assert(t == T(1));
    }
  }
};

template <class T, template <typename, typename> class Selector>
TEST_HOST_DEVICE_FUNC void testp()
{
  {
    using A = cuda::std::atomic<T>;
    using X = typename cuda::std::remove_pointer<T>::type;
    Selector<A, constructor_initializer> sel;
    A& t = *sel.construct();
    cuda::std::atomic_init(&t, T(3 * sizeof(X)));
    assert(cuda::std::atomic_fetch_sub_explicit(&t, 2, cuda::std::memory_order_seq_cst) == T(3 * sizeof(X)));
    assert(t == T(1 * sizeof(X)));
  }
  {
    using A = cuda::std::atomic<T>;
    using X = typename cuda::std::remove_pointer<T>::type;
    Selector<volatile A, constructor_initializer> sel;
    volatile A& t = *sel.construct();
    cuda::std::atomic_init(&t, T(3 * sizeof(X)));
    assert(cuda::std::atomic_fetch_sub_explicit(&t, 2, cuda::std::memory_order_seq_cst) == T(3 * sizeof(X)));
    assert(t == T(1 * sizeof(X)));
  }
}

int main(int, char**)
{
  NV_DISPATCH_TARGET(
    NV_IS_HOST,
    (TestEachIntegralType<TestFn, local_memory_selector>()();
     TestEachFloatingPointType<TestFn, local_memory_selector>()();
     testp<int*, local_memory_selector>();
     testp<const int*, local_memory_selector>();),
    NV_PROVIDES_SM_70,
    (TestEachIntegralType<TestFn, local_memory_selector>()();
     TestEachFloatingPointType<TestFn, local_memory_selector>()();
     testp<int*, local_memory_selector>();
     testp<const int*, local_memory_selector>();))

  NV_IF_TARGET(
    NV_IS_DEVICE,
    (TestEachIntegralType<TestFn, shared_memory_selector>()();
     TestEachFloatingPointType<TestFn, shared_memory_selector>()();
     testp<int*, shared_memory_selector>();
     testp<const int*, shared_memory_selector>();
     TestEachIntegralType<TestFn, global_memory_selector>()();
     TestEachFloatingPointType<TestFn, global_memory_selector>()();
     testp<int*, global_memory_selector>();
     testp<const int*, global_memory_selector>();))

  return 0;
}
