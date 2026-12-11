// SPDX-FileCopyrightText: Copyright (c) 2008-2013, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

THRUST_NAMESPACE_BEGIN

namespace random::detail
{
template <typename T, int W, int Idx = W - 1>
struct linear_feedback_shift_engine_wordmask
{
  static constexpr T value = (T(1u) << Idx) | linear_feedback_shift_engine_wordmask<T, W, Idx - 1>::value;
}; // end linear_feedback_shift_engine_wordmask

template <typename T, int W>
struct linear_feedback_shift_engine_wordmask<T, W, 0>
{
  static constexpr T value = 0;
}; // end linear_feedback_shift_engine_wordmask
} // namespace random::detail

THRUST_NAMESPACE_END
