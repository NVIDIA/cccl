//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// fp64emu core arithmetic: add, sub, mul, div, fma, sqrt across wide exponents.

#include "fpemu_bench.cuh"
#include <nvbench/nvbench.cuh>

FPEMU_OP2(add, a + b, __dadd_rn(a, b), (fpemu_bench::logr(-100, 100, false)), (fpemu_bench::logr(-100, 100, false)))
FPEMU_OP2(sub, a - b, __dsub_rn(a, b), (fpemu_bench::logr(1, 100, false)), (fpemu_bench::logr(-100, -1, false)))
FPEMU_OP2(mul, a* b, __dmul_rn(a, b), (fpemu_bench::logr(-150, 150, true)), (fpemu_bench::logr(-150, 150, true)))
FPEMU_OP2(div, a / b, __ddiv_rn(a, b), (fpemu_bench::logr(-150, 150, true)), (fpemu_bench::logr(-150, 150, true)))
FPEMU_OP3(fma,
          (cuda::fma(a, b, c)),
          (__fma_rn(a, b, c)),
          (fpemu_bench::logr(-100, 100, true)),
          (fpemu_bench::logr(-100, 100, true)),
          (fpemu_bench::logr(-100, 100, true)))
FPEMU_OP1(sqrt, cuda::sqrt(a), __dsqrt_rn(a), (fpemu_bench::logr(-300, 300, false)))

using ops =
  nvbench::type_list<fpemu_bench::op_add,
                     fpemu_bench::op_sub,
                     fpemu_bench::op_mul,
                     fpemu_bench::op_div,
                     fpemu_bench::op_fma,
                     fpemu_bench::op_sqrt>;
FPEMU_REGISTER(ops);
