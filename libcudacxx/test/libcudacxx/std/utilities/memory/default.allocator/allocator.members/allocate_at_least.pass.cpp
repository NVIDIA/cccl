//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <memory>

// allocation_result<T*> allocate_at_least(size_t n)

// The test counts allocations in a global that tile code cannot access
// UNSUPPORTED: force-tile

#include <cuda/std/__memory_>
#include <cuda/std/cassert>
#include <cuda/std/concepts>

#include <nv/target>

#include "count_new.h"
#include "test_macros.h"

// Not a tile variable: tile code cannot read or write it.
TEST_GLOBAL_VARIABLE int AlignedType_constructed = 0;

template <cuda::std::size_t Align>
struct alignas(Align) AlignedType
{
  char data[Align];

  TEST_HOST_DEVICE_FUNC AlignedType()
  {
    ++AlignedType_constructed;
  }
  TEST_HOST_DEVICE_FUNC AlignedType(AlignedType const&)
  {
    ++AlignedType_constructed;
  }
  TEST_HOST_DEVICE_FUNC ~AlignedType()
  {
    --AlignedType_constructed;
  }
};

template <cuda::std::size_t Align>
TEST_HOST_DEVICE_FUNC void test_aligned()
{
  using T                 = AlignedType<Align>;
  AlignedType_constructed = 0;
  globalMemCounter.reset();
  cuda::std::allocator<T> a;
  const bool IsOverAlignedType = Align > __STDCPP_DEFAULT_NEW_ALIGNMENT__;
  const bool ExpectAligned     = IsOverAlignedType;
  {
    assert(globalMemCounter.checkOutstandingNewEq(0));
    assert(AlignedType_constructed == 0);
    globalMemCounter.last_new_size  = 0;
    globalMemCounter.last_new_align = 0;
    decltype(auto) ap               = a.allocate_at_least(3);
    static_assert(cuda::std::same_as<cuda::std::allocation_result<T*>, decltype(ap)>);
    assert(ap.count >= 3);
    NV_IF_TARGET(NV_IS_HOST, DoNotOptimize(ap);)
    assert(globalMemCounter.checkOutstandingNewEq(1));
    assert(globalMemCounter.checkNewCalledEq(1));
    assert(globalMemCounter.checkAlignedNewCalledEq(ExpectAligned));
    assert(globalMemCounter.checkLastNewSizeEq(3 * sizeof(T)));
    assert(globalMemCounter.checkLastNewAlignEq(ExpectAligned ? Align : 0));
    assert(AlignedType_constructed == 0);
    globalMemCounter.last_delete_align = 0;
    a.deallocate(ap.ptr, 3);
    assert(globalMemCounter.checkOutstandingNewEq(0));
    assert(globalMemCounter.checkDeleteCalledEq(1));
    assert(globalMemCounter.checkAlignedDeleteCalledEq(ExpectAligned));
    assert(globalMemCounter.checkLastDeleteAlignEq(ExpectAligned ? Align : 0));
    assert(AlignedType_constructed == 0);
  }
}

template <cuda::std::size_t Align>
TEST_FUNC _CCCL_CONSTEXPR_CXX20_ALLOCATION bool test_aligned_constexpr()
{
  using T = AlignedType<Align>;
  cuda::std::allocator<T> a;
  decltype(auto) ap = a.allocate_at_least(3);
  static_assert(cuda::std::same_as<cuda::std::allocation_result<T*>, decltype(ap)>);
  assert(ap.count >= 3);
  a.deallocate(ap.ptr, 3);

  return true;
}

int main(int, char**)
{
  test_aligned<1>();
  test_aligned<2>();
  test_aligned<4>();
  test_aligned<8>();
  test_aligned<16>();
  test_aligned<__STDCPP_DEFAULT_NEW_ALIGNMENT__>();
  test_aligned<__STDCPP_DEFAULT_NEW_ALIGNMENT__ * 2>();
  test_aligned<__STDCPP_DEFAULT_NEW_ALIGNMENT__ * 4>();

#ifdef _CCCL_HAS_CONSTEXPR_ALLOCATION
  static_assert(test_aligned_constexpr<1>());
  static_assert(test_aligned_constexpr<2>());
  static_assert(test_aligned_constexpr<4>());
  static_assert(test_aligned_constexpr<8>());
  static_assert(test_aligned_constexpr<16>());
  static_assert(test_aligned_constexpr<__STDCPP_DEFAULT_NEW_ALIGNMENT__>());
  static_assert(test_aligned_constexpr<__STDCPP_DEFAULT_NEW_ALIGNMENT__ * 2>());
  static_assert(test_aligned_constexpr<__STDCPP_DEFAULT_NEW_ALIGNMENT__ * 4>());
#endif // _CCCL_HAS_CONSTEXPR_ALLOCATION
  return 0;
}
