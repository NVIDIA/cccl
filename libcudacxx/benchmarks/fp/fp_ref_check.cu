//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// The host side of fp_ref_check.py: evaluates the binary128 reference of every function of the
// fpmp catalogue (libcudacxx/test/support/fpmp/ops.h, through ref_math.h on libquadmath) on a
// grid over its accuracy input range and prints one line per point,
//
//   <func> <a> [<b> [<c>]] <hi> <mid> <lo>
//
// as C99 hexadecimal floats: the arguments are doubles, the result is the exact sum of the
// three doubles. The script recomputes every point with mpmath and reports the error of the
// reference. Built by the script with nvcc, host code only: the CUDA host math library
// provides the double seeds of the inverse functions.

#define FPMP_SWEEP_FP128_HOST 1
#include <cstdio>

#include "fpmp/ops.h"

namespace
{
using fpmp_test::ref::quad;

// point i of n over an accuracy range: uniform in value or in the exponent, every other point
// negated when the range has a sign
double point(const fpmp_test::input_range& r, int i, int n)
{
  const double u = static_cast<double>(i) / static_cast<double>(n - 1);
  double v       = r.log_scale ? r.lo * std::exp2(u * std::log2(r.hi / r.lo)) : r.lo + (u * (r.hi - r.lo));
  if (r.with_sign && (i & 1))
  {
    v = -v;
  }
  return v;
}

void print_quad(quad q)
{
  const double hi  = static_cast<double>(q);
  const double mid = static_cast<double>(q - hi);
  const double lo  = static_cast<double>(q - hi - mid);
  std::printf(" %a %a %a\n", hi, mid, lo);
}

template <class Op>
void check_op()
{
  if constexpr (Op::arity == 1)
  {
    const int n = 1024;
    for (int i = 0; i < n; ++i)
    {
      const double a = point(Op::in0(), i, n);
      std::printf("%s %a", Op::name, a);
      print_quad(Op::reference(quad{a}));
    }
  }
  else if constexpr (Op::arity == 2)
  {
    const int n = 48;
    for (int i = 0; i < n; ++i)
    {
      for (int j = 0; j < n; ++j)
      {
        const double a = point(Op::in0(), i, n);
        const double b = point(Op::in1(), j, n);
        std::printf("%s %a %a", Op::name, a, b);
        print_quad(Op::reference(quad{a}, quad{b}));
      }
    }
  }
  else
  {
    const int n = 16;
    for (int i = 0; i < n; ++i)
    {
      for (int j = 0; j < n; ++j)
      {
        for (int k = 0; k < n; ++k)
        {
          const double a = point(Op::in0(), i, n);
          const double b = point(Op::in1(), j, n);
          const double c = point(Op::in2(), k, n);
          std::printf("%s %a %a %a", Op::name, a, b, c);
          print_quad(Op::reference(quad{a}, quad{b}, quad{c}));
        }
      }
    }
  }
}

template <class... Ops>
void check(fpmp_test::type_list<Ops...>)
{
  (check_op<Ops>(), ...);
}
} // namespace

int main()
{
  check(fpmp_test::ops_arith{});
  check(fpmp_test::ops_explog{});
  check(fpmp_test::ops_pow{});
  check(fpmp_test::ops_trig{});
  check(fpmp_test::ops_invtrig{});
  check(fpmp_test::ops_hyperbolic{});
  check(fpmp_test::ops_special{});
  check(fpmp_test::ops_rounding{});
  return 0;
}
