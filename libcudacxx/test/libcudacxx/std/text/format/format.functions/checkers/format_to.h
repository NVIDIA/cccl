//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/__format_>
#include <cuda/std/algorithm>
#include <cuda/std/cassert>
#include <cuda/std/iterator>
#include <cuda/std/string_view>
#include <cuda/std/utility>

#include <nv/target>

#include "format_functions_common.h"
#include "output_buffer.h"
#include "test_macros.h"

// Marking checkers with _CCCL_NOINLINE greatly improves ptxas compile times.

template <class CharT, class... Args>
TEST_HOST_DEVICE_FUNC _CCCL_NOINLINE bool
check(cuda::std::basic_string_view<CharT> expected, test_format_string<CharT, Args...> fmt, Args&&... args)
{
  assert(expected.size() < test_format_buffer_size && "Update the size of the buffer.");
  {
    test_format_buffer<CharT> out(expected.size(), CharT{' '});
    auto it = cuda::std::format_to(out.begin(), fmt, cuda::std::forward<Args>(args)...);
    if (it != out.end())
    {
      return false;
    }
    if (!cuda::std::equal(out.begin(), it, expected.begin(), expected.end()))
    {
      return false;
    }
  }
#ifndef TEST_FORMAT_LIMITED_ITERATOR_TESTING
  // format_to does not consume these arguments. Preserve their value categories for each output iterator.
  // NOLINTBEGIN(bugprone-use-after-move)
  {
    test_format_buffer<CharT> out{};
    cuda::std::format_to(cuda::std::__back_insert_iterator{out}, fmt, cuda::std::forward<Args>(args)...);
    if (!cuda::std::equal(out.begin(), out.end(), expected.begin(), expected.end()))
    {
      return false;
    }
  }
  {
    CharT out[test_format_buffer_size];
    CharT* it = cuda::std::format_to(out, fmt, cuda::std::forward<Args>(args)...);
    if (cuda::std::distance(out, it) != int(expected.size()))
    {
      return false;
    }
    if (cuda::std::basic_string_view<CharT>{out, it} != expected)
    {
      return false;
    }
  }
  {
    CharT out[test_format_buffer_size];
    CharT* it = cuda::std::format_to(out, cuda::std::dynamic_format(fmt.get()), cuda::std::forward<Args>(args)...);
    if (cuda::std::distance(out, it) != int(expected.size()))
    {
      return false;
    }
    if (cuda::std::basic_string_view<CharT>{out, it} != expected)
    {
      return false;
    }
  }
  // NOLINTEND(bugprone-use-after-move)
#endif // !TEST_FORMAT_LIMITED_ITERATOR_TESTING
  return true;
}

template <class CharT, class... Args>
TEST_HOST_DEVICE_FUNC bool check_exception(
  [[maybe_unused]] cuda::std::string_view what,
  [[maybe_unused]] cuda::std::basic_string_view<CharT> fmt,
  [[maybe_unused]] Args&&... args)
{
  // After P2216 most exceptions thrown by std::format become ill-formed.
  // Therefore this tests does nothing.
  // A basic ill-formed test is done in format.verify.cpp
  // The exceptions are tested by other functions that don't use the basic-format-string as fmt argument.

#if _CCCL_HAS_EXCEPTIONS()
  NV_IF_TARGET(NV_IS_HOST, ({
                 try
                 {
                   CharT out[test_format_buffer_size];
                   cuda::std::format_to(out, cuda::std::dynamic_format(fmt), cuda::std::forward<Args>(args)...);
                   return false;
                 }
                 catch (const cuda::std::format_error& e)
                 {
                   if (e.what() != what)
                   {
                     return false;
                   }
                 }
                 catch (...)
                 {
                   return false;
                 }
               }))
#endif // _CCCL_HAS_EXCEPTIONS()
  return true;
}
