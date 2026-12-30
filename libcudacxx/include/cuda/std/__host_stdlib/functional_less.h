//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___HOST_STDLIB_FUNCTIONAL_LESS_H
#define _CUDA_STD___HOST_STDLIB_FUNCTIONAL_LESS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

// Provides `::std::less<>`, which orders unrelated pointers, through the smallest header of the host standard library.
// That header only defines `::std::less<>` on every library, the other comparison function objects must not be used.
#if _CCCL_HOST_COMPILATION()
// IWYU pragma: begin_exports
#  if _CCCL_HOST_STD_LIB(LIBSTDCXX)
#    include <bits/stl_function.h> // for ::std::less
#  elif _CCCL_HOST_STD_LIB(LIBCXX) && __has_include(<__functional/operations.h>)
#    include <__functional/operations.h> // for ::std::less
#  elif _CCCL_HOST_STD_LIB(STL)
#    include <type_traits> // for ::std::less
#  else // ^^^ _CCCL_HOST_STD_LIB(STL) ^^^ / vvv other host standard library vvv
#    include <functional>
#  endif // ^^^ other host standard library ^^^
// IWYU pragma: end_exports
#endif // _CCCL_HOST_COMPILATION()

#endif // _CUDA_STD___HOST_STDLIB_FUNCTIONAL_LESS_H
