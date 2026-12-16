//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___HOST_STDLIB_FUNCTIONAL_HASH_H
#define _CUDA_STD___HOST_STDLIB_FUNCTIONAL_HASH_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

// Provides `::std::hash` and its specializations for the fundamental types through the smallest header of the host
// standard library. Specializations of `::std::hash` are also compiled for the device, so this is not host only.
// IWYU pragma: begin_exports
#if _CCCL_HOST_STD_LIB(LIBSTDCXX)
#  include <bits/functional_hash.h> // for ::std::hash
#elif _CCCL_HOST_STD_LIB(LIBCXX) && __has_include(<__functional/hash.h>)
#  include <__functional/hash.h> // for ::std::hash
#elif _CCCL_HOST_STD_LIB(STL)
#  include <type_traits> // for ::std::hash
#elif _CCCL_HOSTED()
#  include <functional>
#endif // host standard library
// IWYU pragma: end_exports

#endif // _CUDA_STD___HOST_STDLIB_FUNCTIONAL_HASH_H
