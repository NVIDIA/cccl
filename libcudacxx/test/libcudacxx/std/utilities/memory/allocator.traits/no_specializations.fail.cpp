//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <memory>

// MSVC downgrades the no_specializations attribute to a warning
// which is currently ignored in .fail
// FORCE_ALL_WARNINGS.
// TREAT_WARNINGS_AS_ERRORS.

#include <cuda/std/__memory_>

#if _CCCL_HAS_ATTRIBUTE_NO_SPECIALIZATIONS()

struct Alloc
{
  using value_type = int;
};

template <>
// expected-error@+1 {{Users are not allowed to specialize this cccl entity}}
struct cuda::std::allocator_traits<Alloc>
{};

#else // ^^^ _CCCL_HAS_ATTRIBUTE_NO_SPECIALIZATIONS() ^^^ / vvv !_CCCL_HAS_ATTRIBUTE_NO_SPECIALIZATIONS() vvv
// expected-error@+1 {{no_specializations attribute not supported}}
static_assert(false, "no_specializations attribute not supported");
#endif // ^^^ !_CCCL_HAS_ATTRIBUTE_NO_SPECIALIZATIONS() ^^^

int main(int, char**)
{
  return 0;
}
