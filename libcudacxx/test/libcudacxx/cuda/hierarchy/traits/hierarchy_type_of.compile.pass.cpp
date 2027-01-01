//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/hierarchy>
#include <cuda/std/type_traits>

#include "test_macros.h"

using Hierarchy = decltype(cuda::hierarchy{cuda::gpu_thread, cuda::block_dims<128>()});

template <class Result>
struct Wrapper
{
  TEST_FUNC Result hierarchy() const;
};

static_assert(cuda::std::is_same_v<cuda::__hierarchy_type_of<Hierarchy>, Hierarchy>);
static_assert(cuda::std::is_same_v<cuda::__hierarchy_type_of<const Hierarchy&>, Hierarchy>);
static_assert(cuda::std::is_same_v<cuda::__hierarchy_type_of<Wrapper<Hierarchy>>, Hierarchy>);
static_assert(cuda::std::is_same_v<cuda::__hierarchy_type_of<Wrapper<const Hierarchy&>>, Hierarchy>);

static_assert(cuda::gpu_thread.static_count(cuda::block, Wrapper<Hierarchy>{}) == 128);
static_assert(cuda::gpu_thread.static_count(cuda::block, Wrapper<const Hierarchy&>{}) == 128);

int main(int, char**)
{
  return 0;
}
