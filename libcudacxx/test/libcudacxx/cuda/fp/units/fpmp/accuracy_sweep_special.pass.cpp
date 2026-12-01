//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: nvrtc
// UNSUPPORTED: fast-math
// UNSUPPORTED: enable-tile
// UNSUPPORTED: force-tile

// The accuracy sweep of the fpmp error functions, their inverses, the normal distribution and the Boys function against
// its baseline: see accuracy_sweep.h for the rules and libcudacxx/test/support/fpmp/ops.h for the functions and their
// input ranges.

#include "accuracy_sweep.h"

FPMP_SWEEP_MAIN(fpmp_test::ops_special)
