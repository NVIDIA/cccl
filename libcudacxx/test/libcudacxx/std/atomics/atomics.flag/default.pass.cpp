//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: libcpp-has-no-threads, pre-sm-60
// UNSUPPORTED: windows && pre-sm-70

// UNSUPPORTED: force-tile
// error: asm statement is unsupported in tile code

// <cuda/std/atomic>

// struct atomic_flag

// atomic_flag() = default;

#include <cuda/std/atomic>
#include <cuda/std/cassert>

#include "test_macros.h"

#if !TEST_COMPILER(MSVC)
#  include "placement_new.h"
#endif // !TEST_COMPILER(MSVC)

#include <nv/target>

#include "cuda_space_selector.h"

template <template <typename, typename> class Selector>
TEST_HOST_DEVICE_FUNC void test()
{
  Selector<cuda::std::atomic_flag, default_initializer> sel;
  cuda::std::atomic_flag& f = *sel.construct();
  f.clear();
  assert(f.test_and_set() == 0);

  NV_DISPATCH_TARGET(
    NV_IS_HOST,
    ({
      using A                                     = cuda::std::atomic_flag;
      alignas(alignof(A)) char storage[sizeof(A)] = {1};
      A& zero                                     = *new (storage) A();
      assert(!zero.test_and_set());
      zero.~A();
    }),
    NV_PROVIDES_SM_70,
    ({
      using A                                     = cuda::std::atomic_flag;
      alignas(alignof(A)) char storage[sizeof(A)] = {1};
      A& zero                                     = *opaque_local_address(new (storage) A());
      assert(!zero.test_and_set());
      zero.~A();
    }))
}

int main(int, char**)
{
  NV_DISPATCH_TARGET(NV_IS_HOST, (test<local_memory_selector>();), NV_PROVIDES_SM_70, (test<local_memory_selector>();))

  NV_IF_TARGET(NV_IS_DEVICE, (test<shared_memory_selector>(); test<global_memory_selector>();))

  return 0;
}
