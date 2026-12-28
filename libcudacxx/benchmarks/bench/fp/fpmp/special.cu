//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// fpmp error functions, their inverses, the normal distribution and the Boys function.
// The operations and their inputs: libcudacxx/test/support/fpmp/ops.h.

#include "fpmp/ops.h"
#include "fpmp_bench.cuh"
#include <nvbench/nvbench.cuh>

FPB_REGISTER(fpmp_test::ops_special);
