//===----------------------------------------------------------------------===//
//
// Part of the libcu++ Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#define _CCCL_DISABLE_MDSPAN_ACCESSOR_DETECT_INVALIDITY
#include <cuda/mdspan>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>

#include <nv/target>

#include "test_macros.h"

template <typename Mdspan>
TEST_FUNC void test_submdspan(int* ptr)
{
  Mdspan md{ptr, cuda::std::dims<1>{4}};
  auto submd = cuda::std::submdspan(md, cuda::std::pair{1, 3});
  if constexpr (cuda::is_device_accessible_v<Mdspan>)
  {
    NV_IF_TARGET(NV_IS_DEVICE, (assert(submd(0) == 2); assert(submd(1) == 3);))
  }
  if constexpr (cuda::is_host_accessible_v<Mdspan>)
  {
    NV_IF_TARGET(NV_IS_HOST, (assert(submd(0) == 2); assert(submd(1) == 3);))
  }
  unused(submd);
}

#if !_CCCL_TILE_COMPILATION() // error: a non-__tile__ variable ("managed_array") cannot be used in tile code
_CCCL_DEVICE __managed__ int managed_array[] = {1, 2, 3, 4};
#endif // !_CCCL_TILE_COMPILATION()

TEST_FUNC void test_submdspan()
{
  int array[] = {1, 2, 3, 4};
  test_submdspan<cuda::host_mdspan<int, cuda::std::dims<1>>>(array);
  test_submdspan<cuda::device_mdspan<int, cuda::std::dims<1>>>(array);
#if !_CCCL_TILE_COMPILATION() // error: a non-__tile__ variable ("managed_array") cannot be used in tile code
  test_submdspan<cuda::managed_mdspan<int, cuda::std::dims<1>>>(managed_array);
#endif // !_CCCL_TILE_COMPILATION()
}

int main(int, char**)
{
  test_submdspan();
  return 0;
}
