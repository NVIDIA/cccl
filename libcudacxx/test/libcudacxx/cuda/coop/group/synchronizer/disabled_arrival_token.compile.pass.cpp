//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#define _CCCL_ENABLE_GROUPS 1

#include <cuda/__coop/group>
#include <cuda/std/type_traits>

using DisabledToken = cuda::__coop::disabled_arrival_token;

static_assert(!cuda::std::is_aggregate_v<DisabledToken>);
static_assert(!cuda::std::is_default_constructible_v<DisabledToken>);
static_assert(!cuda::std::is_copy_constructible_v<DisabledToken>);
static_assert(!cuda::std::is_move_constructible_v<DisabledToken>);
static_assert(!cuda::std::is_copy_assignable_v<DisabledToken>);
static_assert(!cuda::std::is_move_assignable_v<DisabledToken>);

int main(int, char**)
{
  return 0;
}
