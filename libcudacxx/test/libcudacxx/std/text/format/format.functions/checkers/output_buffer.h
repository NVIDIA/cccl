//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef TEST_FORMAT_OUTPUT_BUFFER_H
#define TEST_FORMAT_OUTPUT_BUFFER_H

#include <cuda/std/cstddef>
#include <cuda/std/inplace_vector>

// NVCC can unroll zero-initialization of the entire inplace_vector for every argument pack.
// The buffer tests deliberately exceed the formatter's 256-character internal buffer.
#ifdef TEST_FORMAT_LARGE_BUFFER
inline constexpr cuda::std::size_t test_format_buffer_size = 2048;
#else
inline constexpr cuda::std::size_t test_format_buffer_size = 256;
#endif // TEST_FORMAT_LARGE_BUFFER

template <class CharT>
using test_format_buffer = cuda::std::inplace_vector<CharT, test_format_buffer_size>;

#endif // TEST_FORMAT_OUTPUT_BUFFER_H
