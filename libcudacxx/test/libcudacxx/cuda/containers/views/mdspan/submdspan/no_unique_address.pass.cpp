//===----------------------------------------------------------------------===//
//
// Part of the libcu++ Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: nvrtc

#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/mdspan>

#include <nv/target>

#include "test_macros.h"

template <size_t ExpectedSize, class OffsetType, class ExtentType, class StrideType>
TEST_FUNC void test(cuda::std::extent_slice<OffsetType, ExtentType, StrideType> slice, size_t expected_size)
{
  using extent_slice = cuda::std::extent_slice<OffsetType, ExtentType, StrideType>;
  assert(slice.offset == 42);
  assert(slice.extent == 1337);
  assert(slice.stride == 7);
  assert(sizeof(extent_slice) == expected_size);
  static_assert(sizeof(extent_slice) == ExpectedSize, "Size mismatch");
}

template <size_t ExpectedSize, class OffsetType, class ExtentType, class StrideType>
__global__ void test_kernel(cuda::std::extent_slice<OffsetType, ExtentType, StrideType> slice, size_t expected_size)
{
  test<ExpectedSize>(slice, expected_size);
}

void test()
{
  { // all non_empty
    using extent_slice = cuda::std::extent_slice<int, int, int>;
    extent_slice slice{42, 1337, 7};
    test<sizeof(extent_slice)>(slice, sizeof(extent_slice));
    test_kernel<sizeof(extent_slice)><<<1, 1>>>(slice, sizeof(extent_slice));
  }

  { // OffsetType empty
    using extent_slice = cuda::std::extent_slice<cuda::std::integral_constant<int, 42>, int, int>;
    extent_slice slice{{}, 1337, 7};
    test<sizeof(extent_slice)>(slice, sizeof(extent_slice));
    test_kernel<sizeof(extent_slice)><<<1, 1>>>(slice, sizeof(extent_slice));
  }

  { // ExtentType empty
    using extent_slice = cuda::std::extent_slice<int, cuda::std::integral_constant<int, 1337>, int>;
    extent_slice slice{42, {}, 7};
    test<sizeof(extent_slice)>(slice, sizeof(extent_slice));
    test_kernel<sizeof(extent_slice)><<<1, 1>>>(slice, sizeof(extent_slice));
  }

  { // StrideType empty
    using extent_slice = cuda::std::extent_slice<int, int, cuda::std::integral_constant<int, 7>>;
    extent_slice slice{42, 1337, {}};
    test<sizeof(extent_slice)>(slice, sizeof(extent_slice));
    test_kernel<sizeof(extent_slice)><<<1, 1>>>(slice, sizeof(extent_slice));
  }

  { // OffsetType + StrideType empty
    using extent_slice =
      cuda::std::extent_slice<cuda::std::integral_constant<int, 42>, int, cuda::std::integral_constant<int, 7>>;
    extent_slice slice{{}, 1337, {}};
    test<sizeof(extent_slice)>(slice, sizeof(extent_slice));
    test_kernel<sizeof(extent_slice)><<<1, 1>>>(slice, sizeof(extent_slice));
  }

  { // All empty
    using extent_slice =
      cuda::std::extent_slice<cuda::std::integral_constant<int, 42>,
                              cuda::std::integral_constant<int, 1337>,
                              cuda::std::integral_constant<int, 7>>;
    extent_slice slice{};
    test<sizeof(extent_slice)>(slice, sizeof(extent_slice));
    // cannot call a kernel with an Empty parameter type
    // test_kernel<sizeof(extent_slice)><<<1, 1>>>(slice, sizeof(extent_slice));
  }
}

int main(int arg, char** argv)
{
  NV_IF_TARGET(NV_IS_HOST, (test();))
  return 0;
}
