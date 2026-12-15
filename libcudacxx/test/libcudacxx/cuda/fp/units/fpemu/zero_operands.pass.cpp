// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: fpemu / fpemu_unpacked with a zero operand or a wide exponent gap.
//
//  The kernels align and normalize mantissas with shifts whose count follows the
//  exponents. A zero operand, or two operands far apart, asks for a count beyond
//  the width of the mantissa, which the kernels have to bring into range: such a
//  shift is undefined, and an optimizer that knows the operands folds it to an
//  arbitrary value. The operands are therefore given both as constants and as
//  values read at run time.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/fpemu>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>

#include "test_macros.h"

// The checks are macros, so that literal operands reach the kernels as constants: through
// a function parameter the compiler would not fold them.

// Identities that hold at every accuracy level for an operand of ordinary size.
#define TEST_ZERO(FP, x, zero)                       \
  {                                                  \
    assert((double) FP(FP(x) + FP(zero)) == (x));    \
    assert((double) FP(FP(zero) + FP(x)) == (x));    \
    assert((double) FP(FP(x) - FP(zero)) == (x));    \
    assert((double) FP(FP(zero) - FP(x)) == -(x));   \
    assert((double) FP(FP(x) * FP(zero)) == 0.0);    \
    assert((double) FP(FP(zero) * FP(x)) == 0.0);    \
    assert((double) FP(FP(zero) / FP(x)) == 0.0);    \
    assert((double) FP(FP(zero) + FP(zero)) == 0.0); \
    assert((double) FP(FP(zero) * FP(zero)) == 0.0); \
  }

// The small operand lies below the last bit of the large one. Not for the low accuracy
// level, which keeps a single-precision mantissa and is approximate at the ends of the range.
#define TEST_GAP(FP, big, one, tiny, zero)                              \
  {                                                                     \
    assert((double) FP(FP(big) + FP(one)) == (big));                    \
    assert((double) FP(FP(one) + FP(big)) == (big));                    \
    assert((double) FP(FP(-(big)) - FP(one)) == -(big));                \
    assert((double) FP(FP((big) * (big)) + FP(tiny)) == (big) * (big)); \
    assert((double) FP(FP(one) + FP(tiny)) == (one));                   \
    assert((double) FP(FP(tiny) + FP(zero)) == (tiny));                 \
    assert((double) FP(fma(FP(big), FP(zero), FP(one))) == (one));      \
    assert((double) FP(fma(FP(big), FP(one), FP(zero))) == (big));      \
    assert((double) FP(fma(FP(one), FP(one), FP(tiny))) == (one));      \
    assert((double) FP(sqrt(FP(zero))) == 0.0);                         \
  }

template <class FP>
TEST_HOST_DEVICE_FUNC void test_all(double x, double big, double one, double tiny, double zero)
{
  // Operands the compiler knows.
  TEST_ZERO(FP, 3.5, 0.0);
  // Operands read at run time.
  TEST_ZERO(FP, x, zero);

  if constexpr (!cuda::std::is_same_v<FP, cuda::fp64emu_low>
                && !cuda::std::is_same_v<FP, cuda::fpemu_unpacked<double, cuda::fpemu_accuracy::low>>)
  {
    TEST_ZERO(FP, -0x1p-1000, 0.0);
    TEST_ZERO(FP, -tiny, zero);
    TEST_GAP(FP, 0x1p+100, 1.0, 0x1p-1074, 0.0);
    TEST_GAP(FP, big, one, tiny, zero);
  }
}

int main(int, char**)
{
  // Read through volatiles, so that the compiler does not know these operands.
  volatile double x    = 3.5;
  volatile double big  = 0x1p+100;
  volatile double one  = 1.0;
  volatile double tiny = 0x1p-1074;
  volatile double zero = 0.0;

  test_all<cuda::fp64emu>(x, big, one, tiny, zero);
  test_all<cuda::fp64emu_high>(x, big, one, tiny, zero);
  test_all<cuda::fp64emu_low>(x, big, one, tiny, zero);
  test_all<cuda::fpemu_unpacked<double>>(x, big, one, tiny, zero);
  test_all<cuda::fpemu_unpacked<double, cuda::fpemu_accuracy::high>>(x, big, one, tiny, zero);
  test_all<cuda::fpemu_unpacked<double, cuda::fpemu_accuracy::low>>(x, big, one, tiny, zero);

  return 0;
}
