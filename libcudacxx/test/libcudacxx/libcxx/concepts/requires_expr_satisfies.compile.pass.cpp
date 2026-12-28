//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/concepts>
#include <cuda/std/utility>

template <class T>
_CCCL_CONCEPT has_integral_sum = _CCCL_REQUIRES_EXPR((T), T t)(_Satisfies(cuda::std::integral) t + t);

static_assert(has_integral_sum<int>);
static_assert(!has_integral_sum<double>);

template <class T>
_CCCL_CONCEPT has_mutable_pair_member =
  _CCCL_REQUIRES_EXPR((T), T t)(_Satisfies(::cuda::std::same_as, cuda::std::pair<int, long>&) t.value);

struct pair_holder
{
  cuda::std::pair<int, long> value;
};

static_assert(has_mutable_pair_member<pair_holder>);
static_assert(!has_mutable_pair_member<const pair_holder>);
static_assert(!has_mutable_pair_member<int>);

template <class Func, class First, class Second>
_CCCL_CONCEPT callable_with =
  _CCCL_REQUIRES_EXPR((Func, First, Second), Func f)(_Satisfies(cuda::std::invocable, First, Second) f);

using function_ptr = void (*)(int*, char*);
static_assert(callable_with<function_ptr, int*, char*>);
static_assert(!callable_with<function_ptr, char*, int*>);

int main(int, char**)
{
  return 0;
}
