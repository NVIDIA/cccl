// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// UNSUPPORTED: enable-tile
// UNSUPPORTED: force-tile
// error: device math intrinsics are unsupported in tile code

// fp32mp2 and fp64mp2 sinh, cosh, tanh, asinh, acosh and atanh. fp32mp2: within a few u^2 (u = 2^-24) of an MPFR
// reference over the whole range of each, including small arguments, the arguments where a
// function changes path, sinh and cosh between the overflow thresholds of exp and their own,
// and acosh and atanh next to 1; the results that must be exact; the C99 Annex F special
// values; and the domains of acosh and atanh decided on both limbs.
//
// sinh, tanh and atanh have two fp32mp2 kernels: fp32mp2 and fp32mp2_low get the fast one, and
// fp32mp2_high one with a smaller worst-case error. Every check runs on all three types, the
// accuracy check against the bound of the kernel the type gets.
//
// fp64mp2: the same kernels with double limbs, one for every level, checked the same way against
// references of three doubles (u = 2^-53), with the thresholds of double limbs: sinh and cosh
// are finite up to ln(2^1025) = 710.476, and tanh rounds to 1 before 38.

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>

#include "test_macros.h"

enum hyp_fn
{
  fn_sinh,
  fn_cosh,
  fn_tanh,
  fn_asinh,
  fn_acosh,
  fn_atanh,
  fn_count
};

template <class T>
TEST_HOST_DEVICE_FUNC T call(hyp_fn fn, T x)
{
  switch (fn)
  {
    case fn_sinh:
      return cuda::sinh(x);
    case fn_cosh:
      return cuda::cosh(x);
    case fn_tanh:
      return cuda::tanh(x);
    case fn_asinh:
      return cuda::asinh(x);
    case fn_acosh:
      return cuda::acosh(x);
    default:
      return cuda::atanh(x);
  }
}

struct hyp_case
{
  hyp_fn fn;
  float x_hi;
  float x_lo;
  double ref_hi;
  double ref_lo;
};

// Relative error of r in units of u^2 = 2^-48. r.hi() - ref_hi is exact, as the two are
// within a factor of 2, so the measurement itself errs by about 2^-53 of the reference.
template <class T>
TEST_HOST_DEVICE_FUNC double rel_err_u2(T r, hyp_case c)
{
  double d = ((static_cast<double>(r.hi()) - c.ref_hi) + static_cast<double>(r.lo())) - c.ref_lo;
  return cuda::std::fabs(d) / cuda::std::fabs(c.ref_hi) * 0x1p48;
}

// The largest error MPFR sweeps of 2M to 4M arguments per range found, rounded up. Default and low
// level: 6.2 for sinh, 3.5 for cosh, 7.4 for tanh, 5.2 for asinh, 4.9 for acosh and 8.3 for atanh.
// High level: 3.8 for sinh, 2.3 for tanh and 2.8 for atanh; cosh, asinh and acosh have one kernel.
template <class T>
TEST_HOST_DEVICE_FUNC void test_accuracy(bool high)
{
  const double tolerance_default[fn_count] = {7.5, 4.5, 9.0, 6.0, 5.5, 9.0};
  const double tolerance_high[fn_count]    = {4.5, 4.5, 3.0, 6.0, 5.5, 3.5};
  const double* tolerance                  = high ? tolerance_high : tolerance_default;
  // MPFR 4.2.2, 256-bit precision: the function, x, and its value. Small arguments, the worst
  // arguments of the sweeps, the arguments where a function changes path, and the ends of each
  // range.
  const hyp_case cases[] = {
    {fn_sinh, 0x1p-20f, 0x1.8p-46f, 0x1.00000060002abp-20, -0x1.55495554c84cdp-74},
    {fn_sinh, -0x1.69933cp-9f, -0x1.e86b0cp-34f, -0x1.69935b02137fp-9, 0x1.0e98ab16d7582p-63},
    {fn_sinh, 0x1.5c28f6p-2f, 0x1.12e0bep-30f, 0x1.62e821d2479e9p-2, -0x1.09949201ebd32p-60},
    {fn_sinh, -0x1.fdd2f2p-2f, 0x1.f7100ap-27f, -0x1.099314be4e3b8p-1, 0x1.32882b3176352p-57},
    {fn_sinh, 0x1.4p+1f, -0x1.01b2b2p-25f, 0x1.83368c1582809p+2, -0x1.53ee5d7c9874p-52},
    {fn_sinh, 0x1.0c9976p+3f, 0x0p+0f, 0x1.14348b4eae196p+11, 0x1.a544177164e14p-43},
    {fn_sinh, -0x1.0c948cp+3f, -0x1.04c726p-24f, -0x1.140a255780eap+11, 0x1.a28bb4fe7020ep-43},
    {fn_sinh, 0x1.44p+4f, 0x1.ad7f2ap-22f, 0x1.290d7e9b12fedp+28, 0x1.1161cc6ecbc8dp-26},
    {fn_sinh, 0x1.0d33cap+6f, -0x1.539e2ap-20f, 0x1.1146244382c31p+96, 0x1.889305844535ep+41},
    {fn_sinh, 0x1.63p+6f, 0x1.0c6f7ap-20f, 0x1.070c7a21b2ed7p+127, -0x1.ff4ac5aaa5c3cp+73},
    {fn_sinh, 0x1.65999ap+6f, -0x1.0c6f7ap-19f, 0x1.f7e13e3e06012p+127, 0x1.59caac17fdac7p+73},
    {fn_sinh, -0x1.65a3d8p+6f, 0x0p+0f, -0x1.fcf22f89549efp+127, 0x1.416ab84e3261bp+71},
    {fn_cosh, 0x1p-10f, 0x0p+0f, 0x1.00000800000abp+0, -0x1.5553e93e93814p-54},
    {fn_cosh, 0x1.c46f3cp-6f, 0x1.25a28p-32f, 0x1.0018fd2ffa4adp+0, 0x1.58e59f2dc228cp-54},
    {fn_cosh, 0x1p+0f, 0x0p+0f, 0x1.8b07551d9f55p+0, 0x1.30af4a040065bp-54},
    {fn_cosh, -0x1.cac826p+1f, 0x0p+0f, 0x1.206d844b273bdp+4, 0x1.705dc35eacef1p-50},
    {fn_cosh, 0x1.9714dep+2f, -0x1.acb3dcp-24f, 0x1.214fc598bccbep+8, -0x1.a1981e51b256p-47},
    {fn_cosh, 0x1.44p+4f, 0x1.ad7f2ap-22f, 0x1.290d7e9b12fedp+28, 0x1.2cf5a9d3e19d1p-26},
    {fn_cosh, 0x1.3c533p+6f, 0x1.9d3364p-19f, 0x1.108013f7b52aep+113, 0x1.893f6cd8bfcap+59},
    {fn_cosh, 0x1.63p+6f, 0x1.0c6f7ap-20f, 0x1.070c7a21b2ed7p+127, -0x1.ff4ac5aaa5c3cp+73},
    {fn_cosh, -0x1.65999ap+6f, 0x1.0c6f7ap-19f, 0x1.f7e13e3e06012p+127, 0x1.59caac17fdac7p+73},
    {fn_tanh, 0x1p-20f, 0x1.8p-46f, 0x1.0000005fffaabp-20, -0x1.556d554cd5cccp-74},
    {fn_tanh, 0x1.04d1c2p-16f, -0x1.5dc54cp-41f, 0x1.04d1c150c31b9p-16, -0x1.777793a609e48p-70},
    {fn_tanh, 0x1.fffffep-13f, 0x1.c25c26p-44f, 0x1.fffffd58da0fep-13, 0x1.0a6ef2ff2490dp-68},
    {fn_tanh, 0x1.0f7e5cp-12f, -0x1.80c2eep-37f, 0x1.0f7e5ad9d5f3dp-12, -0x1.a20b8011b691bp-66},
    {fn_tanh, 0x1.020ddcp-4f, -0x1.db12eap-31f, 0x1.01b697d03b135p-4, -0x1.5445590f4e711p-58},
    {fn_tanh, 0x1p-2f, 0x1.12e0bep-30f, 0x1.f597ea89ee3d9p-3, 0x1.44b2f05304c4ap-58},
    {fn_tanh, -0x1.1b9d82p-1f, -0x1.c03a96p-27f, -0x1.01c616242d472p-1, 0x1.aa382a81061d8p-55},
    {fn_tanh, 0x1.7ffffep-1f, 0x1.12e0bep-30f, 0x1.45323d28db57dp-1, -0x1.ce191ba942f7p-55},
    {fn_tanh, 0x1.8p-1f, 0x0p+0f, 0x1.45323e552f228p-1, 0x1.39d5832bf78fbp-56},
    {fn_tanh, -0x1.4p+1f, 0x1.01b2b2p-25f, -0x1.f9258259cccd5p-1, -0x1.2aeaaa7ab1cb1p-55},
    {fn_tanh, 0x1.1578p+3f, 0x1.f3e538p-23f, 0x1.fffffe06ac27dp-1, -0x1.03b7c5909f49ap-55},
    {fn_tanh, 0x1.14p+4f, -0x1.0c6f7ap-21f, 0x1.fffffffffffedp-1, 0x1.17e3a07efd05fp-55},
    {fn_asinh, 0x1p-20f, 0x1.8p-46f, 0x1.0000005fffd55p-20, 0x1.5549555a1da23p-74},
    {fn_asinh, 0x1.1f2af4p-5f, 0x1.d3b888p-30f, 0x1.1f1be8a670985p-5, 0x1.5afa63c5b3035p-60},
    {fn_asinh, -0x1.139d86p-1f, -0x1.96b926p-26f, -0x1.07ca0a5bce622p-1, -0x1.8ac71353064cap-58},
    {fn_asinh, 0x1.7ffffep-1f, 0x1.12e0bep-30f, 0x1.62e42e5ce93cfp-1, -0x1.0ba71868679f1p-56},
    {fn_asinh, 0x1.8p-1f, 0x0p+0f, 0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56},
    {fn_asinh, -0x1.32c856p+0f, -0x1.97cap-26f, -0x1.03d2604cc602ep+0, -0x1.dc613c5dc5db7p-54},
    {fn_asinh, 0x1.f75eaep+4f, 0x1.0c6f7ap-21f, 0x1.0918c229a8e9fp+2, -0x1.c33eca61f69f1p-54},
    {fn_asinh, -0x1.a676f8p+22f, -0x1.66bf8ep-3f, -0x1.0717d0155074dp+4, -0x1.a825589d54b1p-50},
    {fn_asinh, 0x1.fffffep+24f, 0x1p+0f, 0x1.205966eab4f12p+4, 0x1.2dca04964b171p-50},
    {fn_asinh, 0x1.03664p+25f, -0x1p+0f, 0x1.208f6f478a0cap+4, 0x1.daaa169a4d257p-50},
    {fn_asinh, -0x1.c105acp+93f, 0x1.b1ae4ep+68f, -0x1.06def48ae0c78p+6, 0x1.c8de0f77ddabbp-50},
    {fn_asinh, 0x1.c363ccp+127f, 0x0p+0f, 0x1.6528f3ed1f546p+6, 0x1.34ca6cb2fa927p-48},
    {fn_acosh, 0x1p+0f, 0x1.4484cp-100f, 0x1.979e8af2d9e33p-50, -0x1.4887c9558c8e6p-104},
#if !TEST_HAS_CUDA_FAST_MATH // subnormal operand, result or low limb: flushed to zero on the device
    {fn_acosh, 0x1p+0f, 0x1p-149f, 0x1p-74, -0x1.5555555555555p-227},
#endif // !TEST_HAS_CUDA_FAST_MATH
    {fn_acosh, 0x1.00009p+0f, 0x1.08173cp-25f, 0x1.1003c1e02345cp-8, -0x1.1186fdde3446p-62},
    {fn_acosh, 0x1.10b41ep+0f, 0x1.19119p-28f, 0x1.6fee485e34c62p-2, 0x1.f7b6ec9d411e3p-56},
    {fn_acosh, 0x1.214a1cp+0f, -0x1.1b0a1ap-25f, 0x1.025b73e4ba11bp-1, 0x1.e0aeb41b52becp-55},
    {fn_acosh, 0x1.3ffffep+0f, 0x1.12e0bep-30f, 0x1.62e42aa5c245ep-1, 0x1.4a5cd47c45e61p-57},
    {fn_acosh, 0x1.4p+0f, 0x0p+0f, 0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56},
    {fn_acosh, 0x1.4de87ep+0f, 0x1.9839d8p-25f, 0x1.85f3776df8a48p-1, -0x1.6195fa55eb12p-57},
    {fn_acosh, 0x1.1a3404p+5f, 0x1.e34ce4p-22f, 0x1.10647786bb04fp+2, 0x1.214a307122b6ap-52},
    {fn_acosh, 0x1.16d8aap+23f, -0x1.7c1f1p-2f, 0x1.0b8947ccf804ep+4, -0x1.b9fe0f2b58e4ap-50},
    {fn_acosh, 0x1.fffffep+24f, 0x1p+0f, 0x1.205966eab4f12p+4, 0x1.5b94082c962d5p-51},
    {fn_acosh, 0x1.03664p+25f, -0x1p+0f, 0x1.208f6f478a0cap+4, 0x1.5dff4de54e11cp-50},
    {fn_acosh, 0x1.10db32p+50f, 0x1.c9c38p+24f, 0x1.1b506ecb1e475p+5, 0x1.95ff71ef502b8p-56},
    {fn_acosh, 0x1.c363ccp+127f, 0x0p+0f, 0x1.6528f3ed1f546p+6, 0x1.34ca6cb2fa927p-48},
    {fn_atanh, 0x1p-20f, 0x1.8p-46f, 0x1.0000006000555p-20, 0x1.556d55622b224p-74},
    {fn_atanh, 0x1.fffffep-3f, 0x1.12e0bep-30f, 0x1.058aeea95373fp-2, 0x1.c5c5c03059dap-56},
    {fn_atanh, 0x1.000cbp-2f, 0x1.fa9914p-27f, 0x1.0598794a3dc14p-2, -0x1.0ec165e912646p-56},
    {fn_atanh, -0x1.046a8p-2f, -0x1.e77a04p-27f, -0x1.0a423424a8dc2p-2, 0x1.f0557c23c577ap-56},
    {fn_atanh, 0x1p-1f, 0x0p+0f, 0x1.193ea7aad030bp-1, -0x1.a256f99caabebp-55},
    {fn_atanh, -0x1.8b2154p-1f, 0x0p+0f, -0x1.064d046926b8cp+0, 0x1.00739b32837f7p-54},
    {fn_atanh, 0x1.f26618p-1f, -0x1.2d720ep-26f, 0x1.13b55238a2a11p+1, -0x1.dc6db0ed8a208p-53},
    {fn_atanh, 0x1.fffffep-1f, 0x1.ad7f2ap-26f, 0x1.1df57403ceb02p+3, 0x1.977ad5c7b2fd5p-52},
    {fn_atanh, 0x1p+0f, -0x1.b7cdfep-34f, 0x1.7b8104260ed23p+3, -0x1.704dd0c08c1a8p-51},
    {fn_atanh, 0x1p+0f, -0x1.4484cp-100f, 0x1.1715325f48c8fp+5, 0x1.5c62747f6235p-49},
#if !TEST_HAS_CUDA_FAST_MATH // subnormal operand, result or low limb: flushed to zero on the device
    {fn_atanh, -0x1p+0f, 0x1.16c2p-133f, -0x1.732fac73bfc14p+5, 0x1.a03bd492c3fabp-49},
    {fn_atanh, 0x1p+0f, -0x1p-149f, 0x1.9fe3682cd3be4p+5, 0x1.4aa84b6b3b125p-49},
#endif // !TEST_HAS_CUDA_FAST_MATH
  };
  for (hyp_case c : cases)
  {
    const T r = call(c.fn, T(c.x_hi, c.x_lo));
    assert(rel_err_u2(r, c) <= tolerance[c.fn]);
  }
}

struct hyp_case_fp64
{
  hyp_fn fn;
  double x_hi;
  double x_lo;
  double ref_hi;
  double ref_lo;
  double ref_lo2;
};

// Relative error of r in units of u^2 = 2^-106. The high limbs are equal or an ulp apart and
// their difference is exact; the sum of the low limbs' difference rounds by at most 2^-108 of
// the reference.
template <class T>
TEST_HOST_DEVICE_FUNC double rel_err_u2(T r, hyp_case_fp64 c)
{
  const double d = (((r.hi() - c.ref_hi) + r.lo()) - c.ref_lo) - c.ref_lo2;
  return cuda::std::fabs(d) / cuda::std::fabs(c.ref_hi) * 0x1p106;
}

// The largest error MPFR sweeps of 4M to 16M arguments per range found, rounded up:
// 5.4 for sinh, 3.8 for cosh, 8.2 for tanh, 6 for asinh, 6.4 for acosh and 7.5 for
// atanh.
template <class T>
TEST_HOST_DEVICE_FUNC void test_accuracy_fp64()
{
  const double tolerance[fn_count] = {6.0, 4.5, 9.0, 6.5, 7.0, 8.5};
  // mpmath 1.3, 2400-bit precision: the function, x, and its value. The worst arguments of the
  // sweeps, small arguments, the arguments where a function changes path, and the ends of each
  // range with a normal low limb.
  const hyp_case_fp64 cases[] = {
    {fn_sinh,
     0x1.ab3616c018f1dp-9,
     -0x1.951948fbf4e04p-65,
     0x1.ab3648528d428p-9,
     -0x1.012d3b883c979p-63,
     0x1.8ede273727806p-119},
    {fn_sinh,
     -0x1.a477760a72dp-9,
     0x1.9941ac39cdb35p-63,
     -0x1.a477a54d495cep-9,
     -0x1.3c8fffb69ddefp-64,
     0x1.0d33d399b304dp-119},
    {fn_sinh,
     0x1.25e16e3a6e4bp+4,
     -0x1.d3686bbcd77aap-61,
     0x1.69b9e6d42ed7ep+25,
     -0x1.a5bb096d7a4c7p-32,
     -0x1.97c7b5470cf81p-88},
    {fn_cosh,
     0x1.0bc5a7809f473p+3,
     -0x1.84869bdf11e7cp-51,
     0x1.0d27cae1a1239p+11,
     0x1.c1fa561eb8cdp-43,
     -0x1.405ed51b6194ap-99},
    {fn_cosh,
     0x1.9e27ad86b8bep-5,
     0x1.bc9fb78f82a46p-60,
     0x1.0053c51c98211p+0,
     -0x1.98813d0555f69p-54,
     -0x1.905485641eb7p-110},
    {fn_cosh,
     0x1.9ac2d4714cb45p-7,
     0x1.0c8de5a417e05p-61,
     0x1.0005262db4bc3p+0,
     0x1.95810ccf21187p-54,
     -0x1.347c1df11d7e1p-109},
    {fn_tanh,
     0x1.03f1179ed6deap-27,
     -0x1.354b0881b523fp-81,
     0x1.03f1179ed6deap-27,
     -0x1.8ea1137b59884p-81,
     0x1.f7d5e0fb8537ep-136},
    {fn_tanh,
     0x1.0c9b8b516e8p-7,
     -0x1.e1e5bf2c05648p-61,
     0x1.0c9a010a64228p-7,
     0x1.f37dfc8366fe9p-62,
     -0x1.672ccf59876c7p-117},
    {fn_tanh,
     0x1.001cd7b7024bp-10,
     0x1.ece5667d945f9p-64,
     0x1.001cd25fdf687p-10,
     0x1.d23b2a171d548p-64,
     -0x1.abad0075a18a2p-118},
    {fn_asinh,
     0x1.0c7e7b66655e6p-1,
     0x1.bec4e7f8706cp-55,
     0x1.018027e97e704p-1,
     0x1.92bd44917301ep-55,
     -0x1.b020f6acaf61ap-113},
    {fn_asinh,
     -0x1.20e9818302da8p-1,
     -0x1.29d7558851b93p-55,
     -0x1.136f023bbd09ap-1,
     0x1.f09c57749e6f7p-57,
     0x1.2f00d6fd6b85ep-112},
    {fn_asinh,
     0x1.7dadc0c77ca4cp-1,
     -0x1.f134f2f796157p-55,
     0x1.610845b7124ap-1,
     -0x1.1614a295e82fdp-55,
     0x1.e1797b320c5d2p-110},
    {fn_acosh,
     0x1.239ff9ba8455p+0,
     0x1.b50d0c23c97d8p-54,
     0x1.0b12924ff5cbdp-1,
     -0x1.9b6f5af7caeeap-59,
     0x1.e51d97d97fe2bp-114},
    {fn_acosh,
     0x1.000000020adc9p+0,
     0x1.e32672a45defcp-54,
     0x1.02b37ff4f7c07p-15,
     -0x1.f11344f458a5bp-69,
     -0x1.b475d8e0b3b1p-123},
    {fn_acosh,
     0x1.427033403c12ap+0,
     0x1.3104fb4cf0bffp-54,
     0x1.69536d1c91f35p-1,
     0x1.c90f984fd002dp-57,
     -0x1.fcd27f0c4c15bp-112},
    {fn_atanh,
     -0x1.09a7a29028bc6p-1,
     0x1.a15e1561b9eb4p-55,
     -0x1.2648d8b3e169dp-1,
     -0x1.27425ec3b1d69p-56,
     -0x1.bd70702568d3fp-111},
    {fn_atanh,
     0x1.063ae9c729ba7p-1,
     -0x1.fe55f30d4e56dp-55,
     0x1.219eca021c97fp-1,
     0x1.7d66f145340a2p-55,
     0x1.cbf7d5e1075d3p-111},
    {fn_atanh,
     0x1.75aa9b182b507p-3,
     -0x1.c481fb3539b81p-57,
     0x1.79e5cd9fe505ep-3,
     -0x1.e4d0a5d98a3bdp-59,
     -0x1.5baddf91f9d95p-113},
    {fn_sinh, 0x1p-40, 0x1.8p-96, 0x1p-40, 0x1.8000002aaaaabp-96, -0x1.5555552555555p-150},
    {fn_sinh, 0x1.5c28f5c28f5c3p-2, 0x1p-58, 0x1.62e8217f125c5p-2, 0x1.88ccc3b91068p-56, -0x1.ecf70d2ec9bf9p-111},
    {fn_sinh, -0x1.4p+1, 0x1p-54, -0x1.83368cdb0b6d2p+2, -0x1.c7855046a4099p-52, -0x1.6e1009af725edp-107},
    {fn_sinh, 0x1.5e4p+9, 0x1p-45, 0x1.8625c7d4f5786p+1009, -0x1.e7e153010f67p+955, 0x1.841ed23e5bd34p+900},
    {fn_sinh, 0x1.632p+9, -0x1p-46, 0x1.987d23750adcp+1023, -0x1.844c087053334p+969, 0x1.a987bffe8fe42p+915},
    {fn_sinh, -0x1.633c28f5c28f6p+9, 0x1p-46, -0x1.fd02278f9df1cp+1023, -0x1.53b835da0f17ep+966, -0x1.037963121d54ap+912},
    {fn_cosh, 0x1p-20, 0x1p-76, 0x1.00000000008p+0, 0x1.557555555560cp-85, -0x1.27ce7d27c56b4p-139},
    {fn_cosh, 0x1p+0, 0x0p+0, 0x1.8b07551d9f55p+0, 0x1.30af4a040065bp-54, -0x1.b099561407223p-108},
    {fn_cosh, 0x1.632p+9, -0x1p-46, 0x1.987d23750adcp+1023, -0x1.844c087053334p+969, 0x1.a987bffe8fe42p+915},
    {fn_cosh, -0x1.62f3333333333p+9, 0x1p-46, 0x1.1fdb71f933572p+1023, -0x1.eef995138e98ap+959, 0x1.db4abc8ff4fd8p+905},
    {fn_tanh, 0x1p-40, 0x1.8p-96, 0x1p-40, 0x1.7fffffaaaaaabp-96, -0x1.555555b555555p-150},
    {fn_tanh, 0x1.fffffffffffffp-28, 0x1p-82, 0x1.fffffffffffffp-28, 0x1.5555555555559p-84, -0x1.99999999999ap-138},
    {fn_tanh, 0x1p-27, 0x0p+0, 0x1p-27, -0x1.5555555555555p-83, -0x1.999999999999ap-138},
    {fn_tanh, 0x1p-2, 0x1p-57, 0x1.f597ea69a1c86p-3, 0x1.6af60be183a57p-58, -0x1.4a57888fd859fp-112},
    {fn_tanh, 0x1.7ffffffffffffp-1, 0x1p-55, 0x1.45323e552f228p-1, -0x1.2d42c9517e9f2p-55, -0x1.7a9e39b9d7818p-113},
    {fn_tanh, 0x1.8p-1, 0x0p+0, 0x1.45323e552f228p-1, 0x1.39d5832bf78fbp-56, 0x1.1448060b1351ep-112},
    {fn_tanh, -0x1.4p+1, 0x1p-54, -0x1.f9258260a71c2p-1, 0x1.dfb70c3afeeb1p-56, 0x1.c72da42d999cp-112},
    {fn_tanh, 0x1.31p+4, 0x1p-51, 0x1p+0, -0x1.ff068955ef6bbp-55, 0x1.b8a91bedd0806p-109},
    {fn_tanh, 0x1.2cp+5, -0x1p-50, 0x1p+0, -0x1.bd109d9d94be8p-108, -0x1.18c4073267e04p-162},
    {fn_asinh, 0x1p-40, 0x1.8p-96, 0x1p-40, 0x1.7fffffd555555p-96, 0x1.5555552555556p-150},
    {fn_asinh, 0x1.7ffffffffffffp-1, 0x1p-55, 0x1.62e42fefa39efp-1, -0x1.9081748c9a647p-55, -0x1.7f2cc1aefab94p-113},
    {fn_asinh, 0x1.8p-1, 0x0p+0, 0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56, 0x1.7b57a079a1934p-111},
    {fn_asinh, -0x1.8p+0, 0x1p-54, -0x1.31dc0090b63d8p+0, -0x1.129ebde8cc019p-54, -0x1.ba3b2ebb45e0dp-109},
    {fn_asinh, 0x1.2a05f2p+33, 0x1p-21, 0x1.7b810429a7c2ap+4, 0x1.82c03cfad789dp-50, 0x1.5eb21db7ea315p-104},
    {fn_asinh, 0x1.fffffffffffffp+53, 0x1p-1, 0x1.30fc1931f09cap+5, -0x1.c42f4028d4ae5p-49, 0x1.24ffa6f4436d4p-104},
    {fn_asinh, 0x1.0000000000001p+54, -0x1p+0, 0x1.30fc1931f09cap+5, -0x1.a02f4028d4ae5p-49, 0x1.ddff4de886da9p-105},
    {fn_asinh, -0x1.7e43c8800759cp+996, 0x1p+942, -0x1.59bbfd8b83e44p+9, 0x1.3b39df0a0d8a3p-45, -0x1.460510aad1b1dp-99},
    {fn_acosh, 0x1p+0, 0x1p-130, 0x1.6a09e667f3bcdp-65, -0x1.bdd3413b26456p-119, 0x1.57d3e3353e1fep-173},
    {fn_acosh, 0x1p+0, 0x1p-110, 0x1.6a09e667f3bcdp-55, -0x1.bdd3413b26456p-109, 0x1.504904366c58bp-163},
    {fn_acosh, 0x1.000000004p+0, 0x1p-56, 0x1.6a09e93bfffbep-17, 0x1.4de9359b6bef1p-71, -0x1.9874999a1c585p-125},
    {fn_acosh, 0x1.3ffffffffffffp+0, 0x1p-55, 0x1.62e42fefa39edp-1, -0x1.fdc18dee254fbp-57, -0x1.096600b5c6c82p-111},
    {fn_acosh, 0x1.4p+0, 0x0p+0, 0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56, 0x1.7b57a079a1934p-111},
    {fn_acosh, 0x1p+1, 0x1p-53, 0x1.5124271980435p+0, -0x1.a32de2cbdaabap-56, -0x1.8e7a69ba3ab2cp-110},
    {fn_acosh, 0x1.2a05f2p+33, 0x1p-21, 0x1.7b810429a7c2ap+4, 0x1.82bfde8853579p-50, -0x1.c6e13aada8dd7p-105},
    {fn_acosh, 0x1.fffffffffffffp+53, 0x1p-1, 0x1.30fc1931f09cap+5, -0x1.c42f4028d4ae5p-49, 0x1.1cffa6f4436d4p-104},
    {fn_acosh, 0x1.0000000000001p+54, -0x1p+0, 0x1.30fc1931f09cap+5, -0x1.a02f4028d4ae5p-49, 0x1.cdff4de886da9p-105},
    {fn_acosh, 0x1.7e43c8800759cp+996, 0x1p+942, 0x1.59bbfd8b83e44p+9, -0x1.3a8e6e0bf5c29p-45, -0x1.1d4f7df3d0485p-104},
    {fn_atanh, 0x1p-40, 0x1.8p-96, 0x1p-40, 0x1.8000005555555p-96, 0x1.555555b555556p-150},
    {fn_atanh, 0x1p-2, 0x1p-57, 0x1.058aefa811452p-2, -0x1.b5b390d72decdp-57, -0x1.1547b6c58b8dfp-113},
    {fn_atanh, -0x1p-1, 0x1p-56, -0x1.193ea7aad030ap-1, -0x1.b2fe5bb8aa96ap-55, -0x1.299278530b4a1p-109},
    {fn_atanh, 0x1.8p-1, 0x1p-55, 0x1.f2272ae325a58p-1, -0x1.947722449e90ap-57, -0x1.a4fca38b0502p-116},
    {fn_atanh, 0x1.fffffffffffffp-1, 0x1p-56, 0x1.2c82015a548c6p+4, 0x1.3cf1fa3ccc137p-50, 0x1.7b765f94fa129p-104},
    {fn_atanh, 0x1p+0, -0x1p-60, 0x1.52417db067f38p+4, -0x1.0c725f1a63879p-56, 0x1.31e89e7dc00a5p-111},
    {fn_atanh, -0x1p+0, 0x1p-200, -0x1.16a529a32777dp+6, 0x1.781e7c37fda4ep-49, 0x1.8f1419804011bp-103},
  };
  for (hyp_case_fp64 c : cases)
  {
    const T r = call(c.fn, T(c.x_hi, c.x_lo));
    assert(rel_err_u2(r, c) <= tolerance[c.fn]);
  }
}

template <class F>
struct exact_case
{
  hyp_fn fn;
  F x_hi;
  F x_lo;
  F r; // expected high limb, compared bit for bit (NaN matches any NaN)
};

template <class F>
TEST_HOST_DEVICE_FUNC bool same(F x, F y)
{
  if (cuda::std::isnan(y))
  {
    return cuda::std::isnan(x);
  }
  return x == y && cuda::std::signbit(x) == cuda::std::signbit(y);
}

// The high limb is the expected one. The low limb is zero if `exact_pair` or if the result is
// zero, infinite or subnormal, and NaN if the result is NaN.
template <class T, class F, int N>
TEST_HOST_DEVICE_FUNC void check_exact(const exact_case<F> (&cases)[N], bool exact_pair)
{
  for (const exact_case<F>& c : cases)
  {
    const T r = call(c.fn, T(c.x_hi, c.x_lo));
    assert(same(r.hi(), c.r));
    if (cuda::std::isnan(c.r))
    {
      assert(cuda::std::isnan(r.lo()));
    }
    else if (exact_pair || !cuda::std::isnormal(c.r))
    {
      assert(r.lo() == F(0));
    }
  }
}

// Exact results, with a zero low limb: cosh(0) = 1, acosh(1) = +0, tanh from 17.5 on, and the odd
// functions of an argument below 2^-25, which is the result itself. (The high-level atanh adds
// the x^3/3 term to its low limb there.)
template <class T>
TEST_HOST_DEVICE_FUNC void test_exact(bool high)
{
  const exact_case<float> cases[] = {
    {fn_cosh, 0.0f, 0.0f, 1.0f},
    {fn_cosh, -0.0f, 0.0f, 1.0f},
    {fn_cosh, 0x1p-30f, 0.0f, 1.0f},
    {fn_acosh, 1.0f, 0.0f, 0.0f},
    {fn_tanh, 17.5f, 0.0f, 1.0f},
    {fn_tanh, -20.0f, 0.0f, -1.0f},
    {fn_sinh, 0x1p-26f, 0.0f, 0x1p-26f},
    {fn_tanh, -0x1p-26f, 0.0f, -0x1p-26f},
    {fn_asinh, 0x1p-30f, 0.0f, 0x1p-30f},
  };
  check_exact<T>(cases, true);
  if (!high)
  {
    const exact_case<float> atanh_cases[] = {
      {fn_atanh, -0x1p-40f, 0.0f, -0x1p-40f},
    };
    check_exact<T>(atanh_cases, true);
  }
}

// The same for double limbs: tanh is +-1 from 38 on, and the odd functions return an argument
// below 2^-54.
template <class T>
TEST_HOST_DEVICE_FUNC void test_exact_fp64()
{
  const exact_case<double> cases[] = {
    {fn_cosh, 0.0, 0.0, 1.0},
    {fn_cosh, -0.0, 0.0, 1.0},
    {fn_cosh, 0x1p-60, 0.0, 1.0},
    {fn_acosh, 1.0, 0.0, 0.0},
    {fn_tanh, 38.0, 0.0, 1.0},
    {fn_tanh, -40.0, 0.0, -1.0},
    {fn_sinh, 0x1p-55, 0.0, 0x1p-55},
    {fn_tanh, -0x1p-55, 0.0, -0x1p-55},
    {fn_asinh, 0x1p-60, 0.0, 0x1p-60},
    {fn_atanh, -0x1p-70, 0.0, -0x1p-70},
  };
  check_exact<T>(cases, true);
}

template <class T, class F>
TEST_HOST_DEVICE_FUNC void test_special_values()
{
  const F inf  = cuda::std::numeric_limits<F>::infinity();
  const F nan  = cuda::std::numeric_limits<F>::quiet_NaN();
  const F maxn = (cuda::std::numeric_limits<F>::max)();
  const F minn = (cuda::std::numeric_limits<F>::min)();
#if TEST_HAS_CUDA_FAST_MATH
  // --use_fast_math flushes subnormals to zero on the device (FTZ): the smallest normal stands
  // in for the smallest subnormal there
  const F mind = minn;
#else
  const F mind = cuda::std::numeric_limits<F>::denorm_min();
#endif // TEST_HAS_CUDA_FAST_MATH
  const exact_case<F> cases[] = {
    // sinh: x itself for a zero or tiny x, +-inf at +-inf and past the range
    {fn_sinh, nan, F(0), nan},
    {fn_sinh, -nan, F(0), nan},
    {fn_sinh, inf, F(0), inf},
    {fn_sinh, -inf, F(0), -inf},
    {fn_sinh, maxn, F(0), inf},
    {fn_sinh, -maxn, F(0), -inf},
    {fn_sinh, F(0), F(0), F(0)},
    {fn_sinh, -F(0), F(0), -F(0)},
    {fn_sinh, mind, F(0), mind},
    {fn_sinh, -mind, F(0), -mind},
    {fn_sinh, -minn, F(0), -minn},
    // cosh: 1 for a zero or tiny x, +inf at +-inf and past the range
    {fn_cosh, nan, F(0), nan},
    {fn_cosh, -nan, F(0), nan},
    {fn_cosh, inf, F(0), inf},
    {fn_cosh, -inf, F(0), inf},
    {fn_cosh, maxn, F(0), inf},
    {fn_cosh, -maxn, F(0), inf},
    {fn_cosh, F(0), F(0), F(1)},
    {fn_cosh, -F(0), F(0), F(1)},
    {fn_cosh, mind, F(0), F(1)},
    {fn_cosh, -minn, F(0), F(1)},
    // tanh: x itself for a zero or tiny x, +-1 at +-inf
    {fn_tanh, nan, F(0), nan},
    {fn_tanh, -nan, F(0), nan},
    {fn_tanh, inf, F(0), F(1)},
    {fn_tanh, -inf, F(0), F(-1)},
    {fn_tanh, maxn, F(0), F(1)},
    {fn_tanh, -maxn, F(0), F(-1)},
    {fn_tanh, F(0), F(0), F(0)},
    {fn_tanh, -F(0), F(0), -F(0)},
    {fn_tanh, mind, F(0), mind},
    {fn_tanh, -mind, F(0), -mind},
    {fn_tanh, -minn, F(0), -minn},
    // asinh: x itself for a zero or tiny x, +-inf at +-inf
    {fn_asinh, nan, F(0), nan},
    {fn_asinh, -nan, F(0), nan},
    {fn_asinh, inf, F(0), inf},
    {fn_asinh, -inf, F(0), -inf},
    {fn_asinh, F(0), F(0), F(0)},
    {fn_asinh, -F(0), F(0), -F(0)},
    {fn_asinh, mind, F(0), mind},
    {fn_asinh, -mind, F(0), -mind},
    {fn_asinh, -minn, F(0), -minn},
    // acosh: +0 at 1, +inf at +inf, NaN below 1
    {fn_acosh, nan, F(0), nan},
    {fn_acosh, -nan, F(0), nan},
    {fn_acosh, inf, F(0), inf},
    {fn_acosh, -inf, F(0), nan},
    {fn_acosh, F(1), F(0), F(0)},
    {fn_acosh, F(0.5), F(0), nan},
    {fn_acosh, F(0), F(0), nan},
    {fn_acosh, -F(0), F(0), nan},
    {fn_acosh, mind, F(0), nan},
    {fn_acosh, F(-1), F(0), nan},
    {fn_acosh, F(-2), F(0), nan},
    {fn_acosh, -maxn, F(0), nan},
    // atanh: x itself for a zero or tiny x, +-inf at +-1, NaN beyond
    {fn_atanh, nan, F(0), nan},
    {fn_atanh, -nan, F(0), nan},
    {fn_atanh, F(1), F(0), inf},
    {fn_atanh, F(-1), F(0), -inf},
    {fn_atanh, F(1.5), F(0), nan},
    {fn_atanh, F(-2), F(0), nan},
    {fn_atanh, inf, F(0), nan},
    {fn_atanh, -inf, F(0), nan},
    {fn_atanh, maxn, F(0), nan},
    {fn_atanh, F(0), F(0), F(0)},
    {fn_atanh, -F(0), F(0), -F(0)},
    {fn_atanh, mind, F(0), mind},
    {fn_atanh, -mind, F(0), -mind},
    {fn_atanh, -minn, F(0), -minn},
    // acosh and atanh of a high limb of 1: the low limb decides the domain
    {fn_acosh, F(1), -mind, nan},
    {fn_acosh, F(1), -minn, nan},
    {fn_atanh, F(1), mind, nan},
    {fn_atanh, F(-1), -minn, nan},
  };
  check_exact<T>(cases, false);
}

// Results at the ends of the fp32mp2 range. sinh and cosh are finite past ln(2^128) = 88.72,
// where exp overflows, up to ln(2^129) = 89.416; tanh rounds to 1 before 17.5; acosh and atanh
// of a high limb of 1 depend on a subnormal low limb; and asinh and acosh are finite at FLT_MAX.
template <class T>
TEST_HOST_DEVICE_FUNC void test_range_ends()
{
  const float inf                 = cuda::std::numeric_limits<float>::infinity();
  const exact_case<float> cases[] = {
    {fn_sinh, 0x1.62e43p+6f, 0.0f, 0x1.000004p+127f},
    {fn_sinh, 89.0f, 0.0f, 0x1.51c2ccp+127f},
    {fn_sinh, 0x1.65a9f8p+6f, 0.0f, 0x1.ffffd8p+127f}, // the float below ln(2^129)
    {fn_sinh, 0x1.65a9fap+6f, 0.0f, inf}, // and the one above
    {fn_sinh, -89.0f, 0.0f, -0x1.51c2ccp+127f},
    {fn_sinh, 89.5f, 0.0f, inf},
    {fn_sinh, -1000.0f, 0.0f, -inf},
    {fn_cosh, 89.0f, 0.0f, 0x1.51c2ccp+127f},
    {fn_cosh, 0x1.65a9f8p+6f, 0.0f, 0x1.ffffd8p+127f},
    {fn_cosh, 0x1.65a9fap+6f, 0.0f, inf},
    {fn_cosh, -89.0f, 0.0f, 0x1.51c2ccp+127f},
    {fn_cosh, -1000.0f, 0.0f, inf},
    {fn_tanh, 17.25f, 0.0f, 1.0f},
#if !TEST_HAS_CUDA_FAST_MATH // subnormal operand, result or low limb: flushed to zero on the device
    {fn_acosh, 1.0f, 0x1p-149f, 0x1p-74f},
#endif // !TEST_HAS_CUDA_FAST_MATH
    {fn_acosh, 0x1.fffffep+127f, 0.0f, 0x1.65a9f8p+6f},
    {fn_asinh, -0x1.fffffep+127f, 0.0f, -0x1.65a9f8p+6f},
#if !TEST_HAS_CUDA_FAST_MATH // subnormal operand, result or low limb: flushed to zero on the device
    {fn_atanh, 1.0f, -0x1p-149f, 0x1.9fe368p+5f},
    {fn_atanh, -1.0f, 0x1p-149f, -0x1.9fe368p+5f},
#endif // !TEST_HAS_CUDA_FAST_MATH
  };
  check_exact<T>(cases, false);
}

// Results at the ends of the fp64mp2 range. sinh and cosh are finite past ln(2^1024) = 709.78,
// where exp overflows, up to ln(2^1025) = 710.476; tanh rounds to 1 before 38; acosh and atanh
// of a high limb of 1 depend on a subnormal low limb; and asinh and acosh are finite at DBL_MAX.
template <class T>
TEST_HOST_DEVICE_FUNC void test_range_ends_fp64()
{
  const double inf                 = cuda::std::numeric_limits<double>::infinity();
  const exact_case<double> cases[] = {
    {fn_sinh, 0x1.62e42fefa39fp+9, 0.0, 0x1.0000000000195p+1023},
    {fn_sinh, 710.0, 0.0, 0x1.3e21a464507f9p+1023},
    {fn_sinh, 0x1.633ce8fb9f87dp+9, 0.0, 0x1.ffffffffffd3bp+1023}, // the double below ln(2^1025)
    {fn_sinh, 0x1.633ce8fb9f87ep+9, 0.0, inf}, // and the one above
    {fn_sinh, -710.0, 0.0, -0x1.3e21a464507f9p+1023},
    {fn_sinh, 710.5, 0.0, inf},
    {fn_sinh, -1.0e4, 0.0, -inf},
    {fn_cosh, 710.0, 0.0, 0x1.3e21a464507f9p+1023},
    {fn_cosh, 0x1.633ce8fb9f87dp+9, 0.0, 0x1.ffffffffffd3bp+1023},
    {fn_cosh, 0x1.633ce8fb9f87ep+9, 0.0, inf},
    {fn_cosh, -710.0, 0.0, 0x1.3e21a464507f9p+1023},
    {fn_cosh, -1.0e4, 0.0, inf},
    {fn_tanh, 37.5, 0.0, 1.0},
#if !TEST_HAS_CUDA_FAST_MATH // subnormal operand, result or low limb: flushed to zero on the device
    {fn_acosh, 1.0, 0x1p-1074, 0x1.6a09e667f3bcdp-537},
#endif // !TEST_HAS_CUDA_FAST_MATH
    {fn_acosh, 0x1.fffffffffffffp+1023, 0.0, 0x1.633ce8fb9f87ep+9},
    {fn_asinh, -0x1.fffffffffffffp+1023, 0.0, -0x1.633ce8fb9f87ep+9},
#if !TEST_HAS_CUDA_FAST_MATH // subnormal operand, result or low limb: flushed to zero on the device
    {fn_atanh, 1.0, -0x1p-1074, 0x1.74910d52d3052p+8},
    {fn_atanh, -1.0, 0x1p-1074, -0x1.74910d52d3052p+8},
#endif // !TEST_HAS_CUDA_FAST_MATH
  };
  check_exact<T>(cases, false);
}

int main(int, char**)
{
  test_accuracy<cuda::fp32mp2>(false);
  test_accuracy<cuda::fp32mp2_low>(false);
  test_accuracy<cuda::fp32mp2_high>(true);
  test_exact<cuda::fp32mp2>(false);
  test_exact<cuda::fp32mp2_low>(false);
  test_exact<cuda::fp32mp2_high>(true);
  test_special_values<cuda::fp32mp2, float>();
  test_special_values<cuda::fp32mp2_low, float>();
  test_special_values<cuda::fp32mp2_high, float>();
  test_range_ends<cuda::fp32mp2>();
  test_range_ends<cuda::fp32mp2_low>();
  test_range_ends<cuda::fp32mp2_high>();

  test_accuracy_fp64<cuda::fp64mp2>();
  test_accuracy_fp64<cuda::fp64mp2_low>();
  test_accuracy_fp64<cuda::fp64mp2_high>();
  test_exact_fp64<cuda::fp64mp2>();
  test_exact_fp64<cuda::fp64mp2_low>();
  test_exact_fp64<cuda::fp64mp2_high>();
  test_special_values<cuda::fp64mp2, double>();
  test_special_values<cuda::fp64mp2_low, double>();
  test_special_values<cuda::fp64mp2_high, double>();
  test_range_ends_fp64<cuda::fp64mp2>();
  test_range_ends_fp64<cuda::fp64mp2_low>();
  test_range_ends_fp64<cuda::fp64mp2_high>();

  return 0;
}
