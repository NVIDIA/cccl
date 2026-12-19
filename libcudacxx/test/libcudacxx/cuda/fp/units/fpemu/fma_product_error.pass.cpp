// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: fp64emu and fp64emu_unpacked fma when the result is far below
//  the product.
//
//  fma(a, b, -(a * b)) returns the rounding error of the product a * b. That
//  error is exactly representable, so every rounding mode must return it
//  bit-exactly. It lies 53 or more binades below the product, so the 128-bit
//  intermediate mantissa has a zero upper word and the normalization has to
//  count the leading zeros of the lower word. Exact cancellations are checked
//  as well. The packed and the unpacked types share the fma core.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/fpemu>
#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>

#include "test_macros.h"

TEST_HOST_DEVICE_FUNC bool same_bits(double x, double y)
{
  return cuda::std::bit_cast<cuda::std::uint64_t>(x) == cuda::std::bit_cast<cuda::std::uint64_t>(y);
}

// fma(a, b, c) must be exact: ref is the exact result, the same in every rounding mode
TEST_HOST_DEVICE_FUNC void test_exact(double da, double db, double dc, double ref)
{
  const cuda::fp64emu a = da;
  const cuda::fp64emu b = db;
  const cuda::fp64emu c = dc;
  assert(same_bits((double) fma(a, b, c), ref));
  assert(same_bits((double) cuda::std::fma(a, b, c), ref));
  assert(same_bits((double) cuda::__fma_rn(a, b, c), ref));
  assert(same_bits((double) cuda::__fma_rz(a, b, c), ref));
  assert(same_bits((double) cuda::__fma_ru(a, b, c), ref));
  assert(same_bits((double) cuda::__fma_rd(a, b, c), ref));

  const auto ua = static_cast<cuda::fp64emu_unpacked>(da);
  const auto ub = static_cast<cuda::fp64emu_unpacked>(db);
  const auto uc = static_cast<cuda::fp64emu_unpacked>(dc);
  assert(same_bits((double) fma(ua, ub, uc), ref));
  assert(same_bits((double) cuda::__fma_rn(ua, ub, uc), ref));
}

// fma(a, b, c) with a * b == -c exactly: +0, and -0 when rounding toward negative infinity
TEST_HOST_DEVICE_FUNC void test_exact_cancellation(double da, double db, double dc)
{
  const cuda::fp64emu a = da;
  const cuda::fp64emu b = db;
  const cuda::fp64emu c = dc;
  assert(same_bits((double) fma(a, b, c), 0.0));
  assert(same_bits((double) cuda::__fma_rn(a, b, c), 0.0));
  assert(same_bits((double) cuda::__fma_rz(a, b, c), 0.0));
  assert(same_bits((double) cuda::__fma_ru(a, b, c), 0.0));
  assert(same_bits((double) cuda::__fma_rd(a, b, c), -0.0));

  const auto ua = static_cast<cuda::fp64emu_unpacked>(da);
  const auto ub = static_cast<cuda::fp64emu_unpacked>(db);
  const auto uc = static_cast<cuda::fp64emu_unpacked>(dc);
  assert(same_bits((double) fma(ua, ub, uc), 0.0));
  assert(same_bits((double) cuda::__fma_rn(ua, ub, uc), 0.0));
}

TEST_HOST_DEVICE_FUNC void test_product_error(double da, double db)
{
  const double dp  = da * db;
  const double ref = cuda::std::fma(da, db, -dp);
  assert(ref != 0.0);
  test_exact(da, db, -dp, ref);
  test_exact(-da, db, dp, -ref);
}

int main(int, char**)
{
  // product error 2^-104, 2^-62 and 2^-60 below a product of about 1
  test_product_error(0x1.0000000000001p+0, 0x1.0000000000001p+0);
  test_product_error(0x1.00000002p+0, 0x1.00000002p+0);
  test_product_error(0x1.00000004p+0, 0x1.00000004p+0);
  // the same far from 1
  test_product_error(0x1.0000000000001p+500, 0x1.0000000000003p-480);
  test_product_error(0x1.00000002p-300, 0x1.00000006p-200);
  // a subnormal product error: 2^-1042, whose bits are 0x0000000100000000
  test_product_error(0x1.0000000000001p-469, 0x1.0000000000001p-469);
  // ordinary products
  test_product_error(0.1, 0.3);
  test_product_error(1.2345, 2.3456);
  test_product_error(1.0 / 3.0, 3.0);
  test_product_error(0x1.fffffffffffffp+0, 0x1.fffffffffffffp+0);

  test_exact_cancellation(2.0, 3.0, -6.0);
  test_exact_cancellation(0x1.8p+1000, 0x1p-1000, -1.5);
  test_exact_cancellation(0x1p-500, 0x1p-500, -0x1p-1000);

  return 0;
}
