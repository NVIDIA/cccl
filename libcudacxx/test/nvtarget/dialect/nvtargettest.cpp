//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <nv/target>

// Exercise the standalone header without pulling in the CCCL preprocessor helpers.
#define TEST_NO_MATCH    NV_NO_TARGET, (result = -1;)
#define TEST_FOUR_MISSES TEST_NO_MATCH, TEST_NO_MATCH, TEST_NO_MATCH, TEST_NO_MATCH

// NVC++ implements `if target` with a non-constexpr builtin in CUDA mode.
#if defined(__cpp_constexpr) && __cpp_constexpr >= 201304L && !defined(_NVHPC_CUDA)
#  define TEST_CONSTEXPR_TARGET
constexpr
#endif
  int test_target_macros()
{
  int result = 0;
  NV_IF_TARGET(NV_IS_HOST, (constexpr int values[] = {1, 2}; result = values[0] + values[1];))
  NV_IF_TARGET(NV_NO_TARGET, (result = -1;))
  NV_IF_TARGET(NV_IS_DEVICE, result = -1;, (NV_IF_ELSE_TARGET(NV_IS_HOST, ++result;, ())))

  NV_DISPATCH_TARGET()
  NV_DISPATCH_TARGET(TEST_NO_MATCH)
  NV_DISPATCH_TARGET(NV_ANY_TARGET, (result *= 2;), NV_IS_HOST, (result = -1;))

  // Exercise the last handler with a match in the seventeenth pair.
  NV_DISPATCH_TARGET(TEST_FOUR_MISSES, TEST_FOUR_MISSES, TEST_FOUR_MISSES, TEST_FOUR_MISSES, NV_IS_HOST, (++result;))
  return result;
}

#ifdef TEST_CONSTEXPR_TARGET
static_assert(test_target_macros() == 9, "Incorrect target selection");
#endif
