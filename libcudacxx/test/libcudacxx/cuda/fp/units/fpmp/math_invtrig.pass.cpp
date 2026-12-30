// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// UNSUPPORTED: enable-tile
// UNSUPPORTED: force-tile
// error: device math intrinsics are unsupported in tile code

// fp32mp2 and fp64mp2 asin, acos, atan and atan2: within a few u^2 (u = 2^-24 and 2^-53) of an
// MPFR reference over the whole range of each, including both sides of the table's first
// interval, x near +-1 for asin and acos (where acos is small), every octant of atan2, and
// atan2 operands near both ends of the exponent range, subnormal ones included (which gave NaN
// or lost the low limb); and the C99 Annex F special values, with the sign of zero. The low and
// the default accuracy levels share the table-driven kernel and its bounds, and so does every
// level of fp64mp2; fp32mp2_high has polynomial kernels behind the same entry code and is held
// to tighter bounds on the same arguments. The special values are checked at every level.

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>

#include "test_macros.h"

enum invtrig_fn
{
  fn_asin,
  fn_acos,
  fn_atan,
  fn_count
};

template <class T>
TEST_HOST_DEVICE_FUNC T call(invtrig_fn fn, T x)
{
  switch (fn)
  {
    case fn_asin:
      return cuda::asin(x);
    case fn_acos:
      return cuda::acos(x);
    default:
      return cuda::atan(x);
  }
}

struct unary_case
{
  invtrig_fn fn;
  float x_hi;
  float x_lo;
  double ref_hi;
  double ref_lo;
};

struct atan2_case
{
  float y_hi;
  float y_lo;
  float x_hi;
  float x_lo;
  double ref_hi;
  double ref_lo;
};

// Relative error of r in units of u^2 = 2^-48. r.hi() - ref_hi is exact, as the two are
// within a factor of 2, so the measurement itself errs by about 2^-53 of the reference.
template <class T>
TEST_HOST_DEVICE_FUNC double rel_err_u2(T r, double ref_hi, double ref_lo)
{
  double d = ((static_cast<double>(r.hi()) - ref_hi) + static_cast<double>(r.lo())) - ref_lo;
  return cuda::std::fabs(d) / cuda::std::fabs(ref_hi) * 0x1p48;
}

struct unary_case64
{
  invtrig_fn fn;
  double x_hi;
  double x_lo;
  double ref_hi;
  double ref_mid;
  double ref_lo;
};

struct atan2_case64
{
  double y_hi;
  double y_lo;
  double x_hi;
  double x_lo;
  double ref_hi;
  double ref_mid;
  double ref_lo;
};

// Relative error of r in units of u^2 = 2^-106, for a reference given as three limbs. The
// differences of the limbs are exact, as the two values are within a factor of 2 of each other.
template <class T>
TEST_HOST_DEVICE_FUNC double rel_err_u2_64(T r, double ref_hi, double ref_mid, double ref_lo)
{
  double d = ((r.hi() - ref_hi) + (r.lo() - ref_mid)) - ref_lo;
  return cuda::std::fabs(d) / cuda::std::fabs(ref_hi) * 0x1p106;
}

// `tolerance` holds the bounds for asin, acos, atan and atan2, in that order.
template <class T>
TEST_HOST_DEVICE_FUNC void test_accuracy(const double* tolerance)
{
  const double atan2_tolerance = tolerance[fn_count];
  const float inf              = cuda::std::numeric_limits<float>::infinity();
  // MPFR 4.2.2, 256-bit precision: the function, x, and its value. Small arguments, the worst
  // arguments of the sweeps, both sides of the first table interval, and the ends of each
  // range, where asin and atan reach +-pi/2.
  const unary_case cases[] = {
    {fn_asin, 0x1p-40f, 0x1.8p-66f, 0x1.0000006p-40, 0x1.555556d55555ep-123},
    {fn_asin, -0x1.8p-100f, 0x1p-126f, -0x1.7fffffcp-100, -0x1.1fffff7000002p-301},
    {fn_asin, 0x1.7f62b6p-5f, 0x1.2e5d9ep-30f, 0x1.7f869379dd7p-5, 0x1.79156bcac9b02p-59},
    {fn_asin, 0x1.83fc26p-5f, 0x1.f9217cp-30f, 0x1.8421528012b2bp-5, -0x1.8cb90a60a834bp-60},
    {fn_asin, -0x1.6debbap-3f, 0x1.848f8p-33f, -0x1.6fe57082ad52bp-3, -0x1.80730f666b583p-57},
    {fn_asin, 0x1.280354p-2f, 0x1.fc96a4p-27f, 0x1.2c4c8601338aap-2, -0x1.7fa7753e2a7adp-56},
    {fn_asin, 0x1p-1f, 0x0p+0f, 0x1.0c152382d7366p-1, -0x1.ee6913347c2a6p-55},
    {fn_asin, -0x1.11826ap-1f, 0x1.3ab114p-28f, -0x1.208ac9df3f27p-1, -0x1.cc08a2b5a95c8p-55},
    {fn_asin, -0x1.2bafecp-1f, -0x1.e1e04cp-27f, -0x1.4025103895667p-1, 0x1.b3215af1433ecp-55},
    {fn_asin, -0x1.457c6ap-1f, -0x1.221724p-26f, -0x1.60bbfc97ba4f6p-1, -0x1.096e22ca3cedbp-56},
    {fn_asin, 0x1.6a09e6p-1f, 0x1.9fcef4p-27f, 0x1.921fb54442d1dp-1, 0x1.12ae4ff8edc0ep-56},
    {fn_asin, -0x1.c8b07ap-1f, 0x1.23aaa2p-26f, -0x1.1a082be2fcb8dp+0, -0x1.4e9b5dd41fcd7p-54},
    {fn_asin, 0x1.e9be92p-1f, -0x1.57a058p-26f, 0x1.465dcc09feba9p+0, 0x1.6a48b7d2433e9p-55},
    {fn_asin, 0x1.fffffep-1f, 0x1.4p-27f, 0x1.920aec6813193p+0, -0x1.247539d9f408ap-54},
    {fn_asin, 0x1p+0f, -0x1p-40f, 0x1.921f9ea3a46bp+0, 0x1.4af6911701d82p-54},
    {fn_asin, -0x1p+0f, 0x1p-100f, -0x1.921fb54442d13p+0, 0x1.863c034df60c2p-54},
    {fn_asin, 0x1p+0f, 0x0p+0f, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54},
    {fn_asin, -0x1p+0f, 0x0p+0f, -0x1.921fb54442d18p+0, -0x1.1a62633145c07p-54},
    {fn_acos, 0x1p-40f, 0x1.8p-66f, 0x1.921fb54441d18p+0, 0x1.1a4a633145c07p-54},
    {fn_acos, 0x0p+0f, 0x0p+0f, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54},
    {fn_acos, -0x1.8p-100f, 0x1p-126f, 0x1.921fb54442d18p+0, 0x1.1a62633145c67p-54},
    {fn_acos, 0x1.c3602ap-2f, 0x1.6fd77p-29f, 0x1.1d43733b28b5bp+0, -0x1.a0b02506d76fap-55},
    {fn_acos, 0x1.fe538ap-2f, -0x1.b54884p-32f, 0x1.0c90c1ed203cdp+0, -0x1.dc32b6963ada7p-56},
    {fn_acos, -0x1.20038ep-1f, 0x1.876f12p-27f, 0x1.1588bdecc3eabp+1, 0x1.366bf28e80cc3p-53},
    {fn_acos, 0x1.6a09e6p-1f, 0x1.9fcef4p-27f, 0x1.921fb54442d13p-1, 0x1.ab6d9e6614a07p-55},
    {fn_acos, 0x1.6fa6f4p-1f, 0x1.6827a4p-26f, 0x1.8a1f50a420096p-1, -0x1.f5e2a14dbabe1p-59},
    {fn_acos, 0x1.b0b586p-1f, -0x1.9007f2p-26f, 0x1.20c1d68cb564ep-1, 0x1.f91e2f30cd55bp-57},
    {fn_acos, 0x1.dddab6p-1f, -0x1.6d08e8p-26f, 0x1.7816f933cfdd1p-2, -0x1.ad1b38f8b5691p-58},
    {fn_acos, 0x1.eee7e6p-1f, -0x1.456854p-29f, 0x1.0959a94cc57fdp-2, 0x1.45141f8fcd71cp-57},
    {fn_acos, 0x1.fed56cp-1f, 0x1.764012p-26f, 0x1.148594b19dd6cp-4, 0x1.a91044a284207p-60},
    {fn_acos, 0x1.fffffep-1f, 0x1.4p-27f, 0x1.4c8dc2fb858fbp-12, 0x1.79d0b39c90a9cp-66},
    {fn_acos, 0x1p+0f, -0x1p-40f, 0x1.6a09e667f3dafp-20, 0x1.21a43e8525b27p-74},
    {fn_acos, 0x1p+0f, -0x1p-100f, 0x1.6a09e667f3bcdp-50, -0x1.bdd3413b2644ep-104},
#if !TEST_HAS_CUDA_FAST_MATH
    // a subnormal low limb: --use_fast_math flushes it to zero on the device (FTZ), so this row
    // is left to the IEEE build
    {fn_acos, 0x1p+0f, -0x1p-140f, 0x1.6a09e667f3bcdp-70, -0x1.bdd3413b26456p-124},
#endif // !TEST_HAS_CUDA_FAST_MATH
    {fn_acos, -0x1p+0f, 0x1p-40f, 0x1.921fa9f3f39e4p+1, 0x1.32ac7a2423cc4p-53},
    {fn_acos, -0x1p-1f, 0x0p+0f, 0x1.0c152382d7366p+1, -0x1.ee6913347c2a6p-53},
    {fn_acos, -0x1p+0f, 0x0p+0f, 0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53},
    {fn_atan, 0x1p-40f, 0x1.8p-66f, 0x1.0000006p-40, -0x1.555556d55555ep-122},
    {fn_atan, -0x1.8p-100f, 0x1p-126f, -0x1.7fffffcp-100, 0x1.1fffff7000002p-300},
    {fn_atan, 0x1.7f62b6p-5f, 0x1.2e5d9ep-30f, 0x1.7f1b26fdcf748p-5, 0x1.4c62b1584cd1ep-60},
    {fn_atan, -0x1.091e06p-4f, -0x1.3cd42p-29f, -0x1.08bf7bf4c83c7p-4, -0x1.57a6e32ff4daep-58},
    {fn_atan, -0x1.43a57ap-2f, -0x1.c18958p-28f, -0x1.397903e9d4a35p-2, 0x1.b697b60281eefp-57},
    {fn_atan, -0x1.e8b0eap-2f, 0x1.f40c1cp-27f, -0x1.c7f571ffd7951p-2, 0x1.2b092e699065ep-58},
    {fn_atan, -0x1.7c934ep-1f, 0x1.e9771ep-26f, -0x1.474616109ca51p-1, -0x1.2c4fb8ab29a5dp-57},
    {fn_atan, -0x1.f9860ap-1f, -0x1.6c4b04p-26f, -0x1.8edd76c37a3c4p-1, 0x1.5c0e7da207fefp-55},
    {fn_atan, 0x1p+0f, 0x0p+0f, 0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55},
    {fn_atan, -0x1.013ef6p+0f, 0x1.fa1f62p-25f, -0x1.935de3e6e981ep-1, -0x1.1dac7dde5db88p-55},
    {fn_atan, -0x1.c20502p+0f, -0x1.cef0bp-25f, -0x1.0db7c80f2b07dp+0, -0x1.97e8c3704432fp-56},
    {fn_atan, 0x1.027bb4p+1f, 0x1.d5bb6ep-24f, 0x1.1c6a6bf768308p+0, -0x1.f30e75bc0b44dp-58},
    {fn_atan, -0x1.19471cp+4f, -0x1.4de56p-21f, -0x1.8393d1aff5e39p+0, 0x1.06ae753aeec5dp-57},
    {fn_atan, 0x1.08p+5f, 0x1.0c6f7ap-20f, 0x1.8a5e605413ccp+0, 0x1.a91b8fb219a89p-56},
    {fn_atan, 0x1.ec0e6ep+30f, -0x1.3c7414p+5f, 0x1.921fb5422e11p+0, 0x1.34e9430fdfb7ap-55},
    {fn_atan, 0x1p+59f, 0x1p+30f, 0x1.921fb54442d18p+0, 0x1.1262633185c07p-54},
    {fn_atan, -0x1p+61f, 0x0p+0f, -0x1.921fb54442d18p+0, -0x1.1862633145c07p-54},
    {fn_atan, 0x1.c363ccp+127f, 0x1.15add6p+103f, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54},
    {fn_atan, inf, 0x0p+0f, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54},
    {fn_atan, -inf, 0x0p+0f, -0x1.921fb54442d18p+0, -0x1.1a62633145c07p-54},
    // the worst arguments of the sweeps of the polynomial kernels
    {fn_asin, 0x1.332cdcp-1f, 0x1.0e19d4p-30f, 0x1.49710d48bddcfp-1, -0x1.71ad4c437d8c2p-60},
    {fn_asin, 0x1.0426dp-1f, 0x1.f791e4p-26f, 0x1.10e3ba02050bp-1, -0x1.e83fc97ba1343p-55},
    {fn_acos, 0x1.b631ccp-1f, 0x1.a2c938p-29f, 0x1.1653a47f86146p-1, 0x1.b66ad1b8c8c9ap-60},
    {fn_acos, 0x1.b8352p-1f, 0x1.dba91ep-27f, 0x1.1268f431612c7p-1, -0x1.92348da984f16p-55},
    {fn_acos, 0x1.edcca8p-1f, -0x1.4632d2p-29f, 0x1.11da58dddcb09p-2, 0x1.a28387dfe501p-60},
    {fn_atan, 0x1.2bf338p-1f, 0x1.30ad34p-28f, 0x1.0f54a4f804d21p-1, 0x1.b5f28771df89bp-55},
    {fn_atan, 0x1.de254ep+0f, 0x1.fbd1a8p-25f, 0x1.14486cfd0cda2p+0, 0x1.a5abe4c0ffa9dp-54},
  };
  for (unary_case c : cases)
  {
    const T r = call(c.fn, T(c.x_hi, c.x_lo));
    assert(rel_err_u2(r, c.ref_hi, c.ref_lo) <= tolerance[c.fn]);
  }
  // y, x, and atan2(y, x): the worst arguments of the sweeps, every octant, both sides of the
  // diagonal, ratios at both ends of the range, and operands near the ends of the exponent
  // range, subnormal ones included.
  const atan2_case cases2[] = {
    {0x1.03a3c8p-1f, -0x1.f8034ep-26f, 0x1.7fc9fp+0f, 0x1.eb29fp-25f, 0x1.4e014632613fap-2, 0x1.78b0574a62c8p-56},
    {-0x1.04629ap-1f, 0x1.a764d2p-26f, 0x1.0298dcp-1f, 0x1.a5e24ep-26f, -0x1.93e348a3fda19p-1, -0x1.d32b802a42778p-56},
    {0x1.114e6ap-1f, 0x1.ee5842p-26f, 0x1.0a19bp+2f, -0x1.0d4e98p-23f, 0x1.0580818f95adep-3, -0x1.0070c417941c8p-58},
    {0x1.8ab8d2p-4f, 0x1.5ab932p-29f, 0x1.29574ap+2f, -0x1.fa65b8p-23f, 0x1.53caf8f737016p-6, -0x1.942b0da2440e4p-62},
    {-0x1.160fd6p-3f, -0x1.5bd3a2p-28f, 0x1.676cap+2f, -0x1.c1dcc2p-23f, -0x1.8c05a5320b045p-6, 0x1.aa12190e93399p-60},
    {0x1.176d3ep-17f, 0x1.0adfbcp-42f, 0x1.034736p-12f, -0x1.e59becp-37f, 0x1.13ca23063f1a5p-5, -0x1.86e0851875fa5p-62},
    {0x1.8p+1f, 0x1.ad7f2ap-24f, -0x1p+2f, 0x1.421f6p-23f, 0x1.3fc1766ea4a34p+1, -0x1.cb6467d83e6dp-53},
    {-0x1.8p+1f, 0x1.ad7f2ap-24f, -0x1p+2f, 0x1.421f6p-23f, -0x1.3fc176b35cd2fp+1, -0x1.80fb6b5079c7bp-54},
    {0x1p+2f, -0x1.421f6p-23f, -0x1.8p+1f, 0x1.ad7f2ap-24f, 0x1.1b6e193307675p+1, 0x1.ce2bbe435779ap-54},
    {-0x1p+2f, -0x1.421f6p-23f, 0x1.8p+1f, 0x1.ad7f2ap-24f, -0x1.dac6706749c11p-1, -0x1.48135b0dd8b75p-55},
    {0x1p+0f, 0x0p+0f, 0x1p+0f, 0x0p+0f, 0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55},
    {0x1p+0f, 0x1p-30f, -0x1p+0f, 0x1p-31f, 0x1.2d97c7f1b21d2p+1, 0x1.a85394c9ea20ap-54},
    {0x1p-40f, 0x1.8p-66f, 0x1p+0f, 0x0p+0f, 0x1.0000006p-40, -0x1.555556d55555ep-122},
    {0x1p-40f, 0x1.8p-66f, -0x1p+0f, 0x0p+0f, 0x1.921fb54442518p+1, 0x1.1a56633145c07p-53},
    {0x1p+0f, 0x0p+0f, 0x1p-40f, 0x1.8p-66f, 0x1.921fb54441d18p+0, 0x1.1a4a633145c07p-54},
    {-0x1p+0f, 0x0p+0f, -0x1p-40f, 0x1.8p-66f, -0x1.921fb54443d18p+0, -0x1.1a4a633145c07p-54},
    {0x1.1b3a64p-99f, 0x1.5e6bap-124f, 0x1.148f82p-90f, -0x1.e2b75p-115f, 0x1.062be72d6077bp-9, 0x1.918b128fdcc2bp-66},
    {-0x1.2b4be6p-126f, 0x0p+0f, 0x1.07edcp-33f, -0x1.abb3fp-58f, -0x1.224e27c6a3058p-93, -0x1.a8d2c0a985f69p-147},
#if !TEST_HAS_CUDA_FAST_MATH
    // subnormal operands: --use_fast_math flushes them to zero on the device (FTZ), so these
    // rows are left to the IEEE build
    {0x1.1190ep-126f, 0x0p+0f, 0x1.0c2acep-117f, -0x1.f8p-142f, 0x1.052747583804fp-9, -0x1.9ad05263cae75p-63},
    {0x1p-149f, 0x0p+0f, 0x1p-148f, 0x0p+0f, 0x1.dac670561bb4fp-2, 0x1.a2b7f222f65e2p-56},
    {0x1.4p-140f, 0x0p+0f, -0x1.cp-141f, 0x0p+0f, 0x1.173c1f5810bb8p+1, -0x1.fa63753b6372ep-53},
    {0x1.2p-130f, 0x1p-149f, 0x1p-100f, 0x1.8p-126f, 0x1.20001f93fff43p-30, -0x1.e1e4e46bddbbep-84},
    {0x1.00baecp-107f, -0x1.9a02p-132f, 0x1.ffa1bep-66f, 0x1.aea9bp-91f, 0x1.00ea36e5373bdp-42, 0x1.847fbc674ad78p-97},
#endif // !TEST_HAS_CUDA_FAST_MATH
    {0x1.682978p+61f,
     0x1.f3d62cp+36f,
     0x1.41e276p+115f,
     -0x1.86f678p+90f,
     0x1.1e71505c17165p-54,
     -0x1.b97f3e8fe1136p-109},
    {0x1.8p+127f, 0x1p+100f, 0x1.fffffep+127f, 0x0p+0f, 0x1.4978fb3ca75f6p-1, -0x1.de2e147a73c5ap-55},
    {0x1.fffffep+127f, 0x0p+0f, -0x1.8p+127f, 0x1p+100f, 0x1.1b6e19670dcffp+1, 0x1.a18ba5a1990f9p-55},
    {0x1p+100f, 0x1p+70f, 0x1p-100f, 0x0p+0f, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54},
    {0x1p-100f, 0x0p+0f, -0x1p+100f, 0x1p+70f, 0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53},
    {0x1.8p-20f, 0x1p-46f, 0x1.4p+70f, 0x1p+44f, 0x1.33333328f5c29p-90, 0x1.6872afb7e9101p-146},
    // the worst arguments of the sweeps of the polynomial kernel
    {-0x1.373bf2p+2f, 0x1.674224p-23f, 0x1.0029a2p+3f, 0x1.f968fp-22f, -0x1.1781a6850f628p-1, -0x1.862dc6c1f97bcp-55},
    {0x1.004c32p-28f, -0x1.d8b1e8p-53f, 0x1.eda682p-3f, 0x1.e1d7aep-28f, 0x1.09d312dc06c99p-26, -0x1.251483053c965p-80},
  };
  for (atan2_case c : cases2)
  {
    const T r = cuda::atan2(T(c.y_hi, c.y_lo), T(c.x_hi, c.x_lo));
    assert(rel_err_u2(r, c.ref_hi, c.ref_lo) <= atan2_tolerance);
  }
}

// The same for fp64mp2, with references to 3 limbs (MPFR, 400-bit precision): small arguments,
// the worst arguments of the sweeps, x within 2^-100 of +-1 (where acos is small), atan beyond
// 2^120, every quadrant of atan2, ratios from 2^-1000 to 2^1000, and subnormal operands.
// `tolerance` is as above.
template <class T>
TEST_HOST_DEVICE_FUNC void test_accuracy64(const double* tolerance)
{
  const unary_case64 cases[] = {
    {fn_asin, 0x1.0000000000001p-40, -0x1p-94, 0x1.0000000000001p-40, -0x1.ffffffeaaaaabp-95, 0x1.5555561555555p-149},
    {fn_asin, -0x1.8p-300, 0x1p-360, -0x1.8p-300, 0x1p-360, 0x0p+0},
    {fn_asin,
     0x1.23e9ed48716aep-1,
     -0x1.adc54cc8c135bp-55,
     0x1.369eec6ce806bp-1,
     0x1.329f063fd2bbbp-58,
     -0x1.ba1bf95815bb7p-112},
    {fn_asin, 0x1.fp-6, 0x1.2345678p-60, 0x1.f01367372b111p-6, 0x1.089e3ab257afcp-66, 0x1.9537ccc0952bep-122},
    {fn_asin, -0x1.6debbap-3, 0x1.848f8p-59, -0x1.6fe57088d8fbfp-3, -0x1.734a2ea11ccc2p-60, 0x1.1042b7b8abe8ep-114},
    {fn_asin,
     0x1.6a09e667f3bcdp-1,
     -0x1.bdd3413b26456p-55,
     0x1.921fb54442d18p-1,
     0x1.1a62633145c06p-55,
     0x1.9d5b39455ca04p-109},
    {fn_asin,
     -0x1.c8b07a2b4e1dfp-1,
     0x1.23aaa2p-56,
     -0x1.1a082cb42b29ep+0,
     0x1.aa6a7efce4f15p-54,
     0x1.b1b1f21369309p-109},
    {fn_asin, 0x1.fffffe014p-1, 0x0p+0, 0x1.92091bb92721ap+0, -0x1.3711ab351956dp-56, 0x1.d2dec4ed3fc43p-110},
    {fn_asin, 0x1.fffffffffffffp-1, 0x1.8p-56, 0x1.921fb50a927bp+0, -0x1.164a9687099p-54, -0x1.66c2907b83e7p-108},
    {fn_asin, 0x1p+0, -0x1p-60, 0x1.921fb53e9aa9fp+0, -0x1.4d915997c4d54p-54, -0x1.38b7916eade87p-108},
    {fn_asin, -0x1p+0, 0x1p-100, -0x1.921fb54442d13p+0, 0x1.863c034df60c2p-54, 0x1.3e638e5aa3e1ap-109},
    {fn_asin, 0x1p+0, -0x1p-80, 0x1.921fb54441678p+0, -0x1.5f3799bdec81cp-54, 0x1.4f9c2fe70a253p-110},
    {fn_asin, 0x1p+0, 0x0p+0, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54, -0x1.f1976b7ed8fbcp-110},
    {fn_asin, -0x1p+0, 0x0p+0, -0x1.921fb54442d18p+0, -0x1.1a62633145c07p-54, 0x1.f1976b7ed8fbcp-110},
    {fn_acos, 0x1.0000000000001p-40, -0x1p-94, 0x1.921fb54441d18p+0, 0x1.1a62633142c07p-54, -0x1.f1a2162983a66p-110},
    {fn_acos, 0x0p+0, 0x0p+0, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54, -0x1.f1976b7ed8fbcp-110},
    {fn_acos, -0x1.8p-300, 0x1p-360, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54, -0x1.f1976b7ed8fbcp-110},
    {fn_acos, 0x1.c3602ap-2, 0x1.6fd77p-59, 0x1.1d437347f7211p+0, -0x1.408ac0f1ae3e1p-55, 0x1.c7a7cc306080dp-109},
    {fn_acos, -0x1.20038ep-1, 0x1.876f12p-57, 0x1.1588be0a5b074p+1, 0x1.06d3f7bfd76c5p-55, 0x1.2458fd7c22c41p-110},
    {fn_acos,
     0x1.fffffef78d8a7p-1,
     -0x1.948c2a05910d3p-55,
     0x1.0430746ee02b8p-12,
     0x1.a33fcfa6bd95ep-66,
     0x1.9c69eee07cb43p-120},
    {fn_acos, 0x1.fffffffffffffp-1, 0x1.8p-56, 0x1.cd82b446159f3p-27, 0x1.c27a839d4b96bp-81, 0x1.bcda812d584f1p-136},
    {fn_acos, 0x1.fffffffffep-1, 0x0p+0, 0x1.6a09e667f3dafp-20, 0x1.21a43e8525b27p-74, 0x1.93a380dfa855cp-131},
    {fn_acos, 0x1p+0, -0x1p-60, 0x1.6a09e667f3bcdp-30, -0x1.bd5a9343ae497p-84, -0x1.0856832d017b2p-140},
    {fn_acos, 0x1p+0, -0x1p-100, 0x1.6a09e667f3bcdp-50, -0x1.bdd3413b2644ep-104, -0x1.f2b8f94c660a6p-160},
    {fn_acos, -0x1p+0, 0x1p-100, 0x1.921fb54442d15p+1, 0x1.ca132ff1a7da2p-53, 0x1.72342ef97be82p-107},
    {fn_acos, -0x1p+0, 0x1p-60, 0x1.921fb5416ebdbp+1, 0x1.e66884ccc0759p-53, 0x1.257149d8cdec5p-107},
    {fn_acos, -0x1.fffffffffffffp-1, -0x1.4p-55, 0x1.921fb529ba5efp+1, 0x1.b06962897b6b9p-57, 0x1.4bf2e366281cp-111},
    {fn_acos, -0x1p+0, 0x0p+0, 0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53, -0x1.f1976b7ed8fbcp-109},
    {fn_acos, -0x1p-1, 0x0p+0, 0x1.0c152382d7366p+1, -0x1.ee6913347c2a6p-53, -0x1.4bba47a9e5fd2p-109},
    {fn_atan, 0x1.0000000000001p-40, -0x1p-94, 0x1.0000000000001p-40, -0x1.0000001555555p-94, -0x1.5555561555555p-148},
    {fn_atan, -0x1.8p-300, 0x1p-360, -0x1.8p-300, 0x1p-360, 0x0p+0},
    {fn_atan,
     0x1.5ba142a5007acp-1,
     -0x1.fea04bc8defap-55,
     0x1.31644d43594f5p-1,
     0x1.932ad8abfe2e1p-56,
     -0x1.8b0b6e0a7cdfep-116},
    {fn_atan, -0x1.091e06p-4, -0x1.3cd42p-59, -0x1.08bf7b57075d2p-4, -0x1.1679c136a91f1p-60, -0x1.9038b3d6b2221p-114},
    {fn_atan, 0x1p+0, 0x0p+0, 0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55, -0x1.f1976b7ed8fbcp-111},
    {fn_atan, -0x1.013ef6p+0, 0x1.fa1f62p-55, -0x1.935de4e2beab2p-1, 0x1.3720fd870a63ap-56, -0x1.bdf6bd6954b96p-110},
    {fn_atan, 0x1.027bb4p+1, 0x1.d5bb6ep-54, 0x1.1c6a6b9ae737dp+0, 0x1.520936a214424p-55, 0x1.895b2af3ae446p-109},
    {fn_atan, 0x1.08p+5, 0x1.0c6f7ap-50, 0x1.8a5e605023121p+0, 0x1.dcedd578512b9p-54, -0x1.468e19422f186p-108},
    {fn_atan, 0x1.ec0e6d61c5f6p+30, 0x0p+0, 0x1.921fb5422e11p+0, 0x1.34e9430fdfb7ap-55, 0x1.cb344ff81b898p-111},
    {fn_atan, 0x1.2345678000004p+90, 0x0p+0, 0x1.921fb54442d18p+0, 0x1.1a62633137b07p-54, -0x1.f20ef37bc5efcp-110},
    {fn_atan, -0x1p+119, 0x1p+60, -0x1.921fb54442d18p+0, -0x1.1a62633145c07p-54, 0x1.f2176b7ed8fbcp-110},
    {fn_atan, 0x1p+121, 0x0p+0, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54, -0x1.f1b76b7ed8fbcp-110},
    {fn_atan, -0x1.fffffffffffffp+1023, 0x0p+0, -0x1.921fb54442d18p+0, -0x1.1a62633145c07p-54, 0x1.f1976b7ed8fbcp-110},
    {fn_atan,
     -0x1.691ed9fe767dap+1,
     -0x1.55d14269368cfp-53,
     -0x1.3aebce2d0de3dp+0,
     -0x1.98a3f942ab4ffp-57,
     -0x1.b639734852cf1p-111},
    {fn_atan,
     -0x1.62e589a68ce4p-1,
     -0x1.b42b5943860dep-56,
     -0x1.36553737769f3p-1,
     -0x1.30aa99519bd5p-57,
     -0x1.2a21353e15ddap-111},
    // within 2^-500 of +-1, where (1 - x)(1 + x) is scaled before its root is taken
    {fn_acos, 0x1p+0, -0x1p-600, 0x1.6a09e667f3bcdp-300, -0x1.bdd3413b26456p-354, 0x1.57d3e3adec175p-408},
    {fn_acos, 0x1p+0, -0x1p-1000, 0x1.6a09e667f3bcdp-500, -0x1.bdd3413b26456p-554, 0x1.57d3e3adec175p-608},
    {fn_asin, 0x1p+0, -0x1p-1000, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54, -0x1.f1976b7ed8fbcp-110},
    {fn_acos, -0x1p+0, 0x1p-1000, 0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53, -0x1.f1976b7ed8fbcp-109},
    {fn_asin, -0x1p+0, 0x1p-600, -0x1.921fb54442d18p+0, -0x1.1a62633145c07p-54, 0x1.f1976b7ed8fbcp-110},
    // a subnormal low limb; --use_fast_math flushes only float subnormals to zero on the device
    {fn_acos, 0x1p+0, -0x1p-1074, 0x1.6a09e667f3bcdp-537, -0x1.bdd3413b26456p-591, 0x1.57d3e3adec175p-645},
    {fn_asin, 0x1p+0, -0x1p-1074, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54, -0x1.f1976b7ed8fbcp-110},
  };
  for (unary_case64 c : cases)
  {
    const T r = call(c.fn, T(c.x_hi, c.x_lo));
    assert(rel_err_u2_64(r, c.ref_hi, c.ref_mid, c.ref_lo) <= tolerance[c.fn]);
  }
  const atan2_case64 cases2[] = {
    {0x1.03a3c8p-1,
     -0x1.f8034ep-56,
     0x1.7fc9fp+0,
     0x1.eb29fp-55,
     0x1.4e014826f1282p-2,
     -0x1.cf9a79497f4bp-58,
     0x1.76e1a1a08d515p-112},
    {-0x1.04629ap-1,
     0x1.a764d2p-56,
     0x1.0298dcp-1,
     0x1.a5e24ep-56,
     -0x1.93e34a44efa1ap-1,
     0x1.99caf75dd82c4p-55,
     0x1.a44fca200b3efp-109},
    {0x1.114e6ap-1,
     0x1.ee5842p-56,
     0x1.0a19bp+2,
     -0x1.0d4e98p-53,
     0x1.05808022c1cf3p-3,
     -0x1.d4cc6445c0882p-59,
     0x1.ec398043cb2fep-114},
    {0x1.8ab8d2p-4,
     0x1.5ab932p-59,
     0x1.29574ap+2,
     -0x1.fa65b8p-53,
     0x1.53caf740c1665p-6,
     0x1.9e5fc186b2083p-60,
     -0x1.5542fc4575b33p-116},
    {0x1.8p+1,
     0x1.ad7f2ap-54,
     -0x1p+2,
     0x1.421f6p-53,
     0x1.3fc176b7a856p+1,
     -0x1.4c92125bc5cf2p-55,
     0x1.fe9fb57136587p-110},
    {-0x1.8p+1,
     0x1.ad7f2ap-54,
     -0x1p+2,
     0x1.421f6p-53,
     -0x1.3fc176b7a856p+1,
     0x1.cd8a9d1b9f1cbp-58,
     0x1.12bb4bf01f7d8p-114},
    {0x1p+2,
     -0x1.421f6p-53,
     -0x1.8p+1,
     0x1.ad7f2ap-54,
     0x1.1b6e192ebbe44p+1,
     0x1.b5ffe9b2c5999p-53,
     -0x1.587351b7b11f7p-107},
    {-0x1p+2,
     -0x1.421f6p-53,
     0x1.8p+1,
     0x1.ad7f2ap-54,
     -0x1.dac670561bb4fp-1,
     -0x1.b3e5fe4bec20bp-55,
     0x1.c36b537d999ffp-110},
    {0x1p+0, 0x0p+0, 0x1p+0, 0x0p+0, 0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55, -0x1.f1976b7ed8fbcp-111},
    {0x1p+0, 0x1p-60, -0x1p+0, 0x1p-61, 0x1.2d97c7f3321d2p+1, 0x1.a49394c9e8a0ap-54, 0x1.456a37b06ea1ap-108},
    {0x1.0000000000001p-40,
     -0x1p-94,
     0x1p+0,
     0x0p+0,
     0x1.0000000000001p-40,
     -0x1.0000001555555p-94,
     -0x1.5555561555555p-148},
    {0x1.0000000000001p-40,
     -0x1p-94,
     -0x1p+0,
     0x0p+0,
     0x1.921fb54442518p+1,
     0x1.1a62633144407p-53,
     -0x1.f18cc0d42e511p-109},
    {0x1p+0,
     0x0p+0,
     0x1.0000000000001p-40,
     -0x1p-94,
     0x1.921fb54441d18p+0,
     0x1.1a62633142c07p-54,
     -0x1.f182162983a66p-110},
    {-0x1p+0,
     0x0p+0,
     -0x1.ffffffffffffep-41,
     -0x1p-94,
     -0x1.921fb54443d18p+0,
     -0x1.1a62633142c07p-54,
     0x1.f1acc0d42e511p-110},
    {0x1.c9b93a76ddad1p-43,
     0x1.72ca9f21cd47ep-99,
     0x1.3a00c2fc75e79p-43,
     0x1.3093346cfbb3fp-100,
     0x1.f0651bc6a0a4bp-1,
     -0x1.7b08c6f32d727p-55,
     0x1.3b5d72938891ep-109},
    {0x1.1b3a64p-299,
     0x1.5e6bap-354,
     0x1.148f82p-290,
     -0x1.e2b75p-345,
     0x1.062be5a664a8p-9,
     0x1.a749f6fb8b493p-65,
     -0x1.861ff89772fe9p-121},
    {-0x1.2b4be6p-500,
     0x0p+0,
     0x1.07edbf2a2608p-33,
     0x0p+0,
     -0x1.224e27c6a3058p-467,
     -0x1.a8d2c0a985f69p-521,
     -0x1.a976daacd52eap-575},
    {0x0.0000000000001p-1022,
     0x0p+0,
     0x0.0000000000002p-1022,
     0x0p+0,
     0x1.dac670561bb4fp-2,
     0x1.a2b7f222f65e2p-56,
     -0x1.5cbf247afa9e3p-111},
    {0x0.0000000005p-1022,
     0x0p+0,
     -0x0.00000000038p-1022,
     0x0p+0,
     0x1.173c1f5810bb8p+1,
     -0x1.fa63753b6372ep-53,
     0x1.0c2b0867f6734p-107},
    {0x0.0120000000001p-1022,
     0x0p+0,
     0x1.0000000000001p-300,
     -0x1p-354,
     0x1.20000000000ffp-730,
     0x1.3fffffffffa05p-785,
     0x1.00000000047c3p-841},
    {0x1.682978p+861,
     0x1.f3d62cp+800,
     0x1.41e276p+915,
     -0x1.86f678p+850,
     0x1.1e714ee75e67bp-54,
     -0x1.12b16037c75fep-111,
     0x1.339e71caf2e8fp-168},
    {0x1.8p+1023,
     0x1p+960,
     0x1.fffffffffffffp+1023,
     0x0p+0,
     0x1.4978fa3269ee2p-1,
     -0x1.821c2182fa396p-55,
     -0x1.289ab15ccc6aep-113},
    {0x1.fffffffffffffp+1023,
     0x0p+0,
     -0x1.8p+1023,
     0x1p+960,
     0x1.1b6e192ebbe45p+1,
     -0x1.d37ecc8aab0a5p-53,
     0x1.7fa313ed19b8bp-107},
    {0x1p+1000, 0x1p+940, 0x1p-1000, 0x0p+0, 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54, -0x1.f1976b7ed8fbcp-110},
    {0x1p-1000, 0x0p+0, -0x1p+1000, 0x1p+940, 0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53, -0x1.f1976b7ed8fbcp-109},
    {0x1.8p-20, 0x1p-76, 0x1.4p+270, 0x1p+214, 0x1.3333333333333p-290, 0x1.851eb851eb852p-345, -0x1.374bc6a7ef9dbp-401},
    {0x1.2d6090523bc84p-1,
     -0x1.ca3d259707851p-55,
     -0x1.476c88d5f302p-6,
     -0x1.5b534deda8aacp-60,
     0x1.9acfda915aed3p+0,
     0x1.c45ef76185607p-54,
     -0x1.91a789fd63c73p-109},
    {0x1.22c0a5628cebap+50,
     -0x1.96ea7e53395a5p-4,
     0x1.0b92ac95b875p+132,
     -0x1.fc8b5f962049ap+78,
     0x1.162d51806993ap-82,
     0x1.f8c1db008da83p-136,
     0x1.baa55f3d3268bp-190},
    {0x1.14be2c6216c24p+10,
     0x1.fa71ae8b76a83p-44,
     -0x1.0d99bfb2d914dp+38,
     0x1.d93460abffac5p-16,
     0x1.921fb53c0c901p+1,
     -0x1.fecaca1ccf4e2p-53,
     0x1.07af764d17babp-108},
  };
  for (atan2_case64 c : cases2)
  {
    const T r = cuda::atan2(T(c.y_hi, c.y_lo), T(c.x_hi, c.x_lo));
    assert(rel_err_u2_64(r, c.ref_hi, c.ref_mid, c.ref_lo) <= tolerance[fn_count]);
  }
}

template <class F>
TEST_HOST_DEVICE_FUNC bool same(F x, F y)
{
  if (cuda::std::isnan(y))
  {
    return cuda::std::isnan(x);
  }
  return x == y && cuda::std::signbit(x) == cuda::std::signbit(y);
}

// r is k pi/4 for a nonzero k: the high limb to within 4 ulp, and the sign.
template <class T, class F>
TEST_HOST_DEVICE_FUNC bool is_quarter_turns(T r, int k)
{
  const double ref = 0.78539816339744830962 * k;
  const double eps = static_cast<double>(cuda::std::numeric_limits<F>::epsilon());
  return cuda::std::fabs(static_cast<double>(r.hi()) - ref) <= 4.0 * eps * cuda::std::fabs(ref)
      && cuda::std::signbit(r.hi()) == (k < 0);
}

template <class F>
struct exact_case
{
  invtrig_fn fn;
  F x_hi;
  F x_lo;
  F r; // expected high limb, compared bit for bit (NaN matches any NaN)
};

// asin and atan of a zero or tiny x is x itself, sign included; NaN, and for asin and acos
// any |x| > 1, gives NaN in both limbs, also when only the low limb puts |x| above 1.
template <class T, class F>
TEST_HOST_DEVICE_FUNC void test_special_values()
{
  const F inf  = cuda::std::numeric_limits<F>::infinity();
  const F nan  = cuda::std::numeric_limits<F>::quiet_NaN();
  const F maxn = (cuda::std::numeric_limits<F>::max)();
  const F minn = (cuda::std::numeric_limits<F>::min)();
#if TEST_HAS_CUDA_FAST_MATH
  // --use_fast_math flushes float subnormals to zero on the device (FTZ): the smallest normal
  // stands in for the smallest subnormal there. double subnormals are kept.
  const F mind = sizeof(F) == sizeof(float) ? minn : cuda::std::numeric_limits<F>::denorm_min();
#else
  const F mind = cuda::std::numeric_limits<F>::denorm_min();
#endif // TEST_HAS_CUDA_FAST_MATH
  const F above1              = F(1) + cuda::std::numeric_limits<F>::epsilon();
  const exact_case<F> cases[] = {
    {fn_asin, nan, F(0), nan},     {fn_asin, -nan, F(0), nan},    {fn_asin, F(0), F(0), F(0)},
    {fn_asin, -F(0), F(0), -F(0)}, {fn_asin, mind, F(0), mind},   {fn_asin, -mind, F(0), -mind},
    {fn_asin, minn, F(0), minn},   {fn_asin, -minn, F(0), -minn}, {fn_asin, above1, F(0), nan},
    {fn_asin, -above1, F(0), nan}, {fn_asin, F(1), mind, nan},    {fn_asin, F(-1), -mind, nan},
    {fn_asin, F(2), F(0), nan},    {fn_asin, maxn, F(0), nan},    {fn_asin, -maxn, F(0), nan},
    {fn_asin, inf, F(0), nan},     {fn_asin, -inf, F(0), nan},    {fn_acos, nan, F(0), nan},
    {fn_acos, -nan, F(0), nan},    {fn_acos, F(1), F(0), F(0)},   {fn_acos, above1, F(0), nan},
    {fn_acos, -above1, F(0), nan}, {fn_acos, F(1), mind, nan},    {fn_acos, F(-1), -mind, nan},
    {fn_acos, F(-2), F(0), nan},   {fn_acos, maxn, F(0), nan},    {fn_acos, -maxn, F(0), nan},
    {fn_acos, inf, F(0), nan},     {fn_acos, -inf, F(0), nan},    {fn_atan, nan, F(0), nan},
    {fn_atan, -nan, F(0), nan},    {fn_atan, F(0), F(0), F(0)},   {fn_atan, -F(0), F(0), -F(0)},
    {fn_atan, mind, F(0), mind},   {fn_atan, -mind, F(0), -mind}, {fn_atan, minn, F(0), minn},
    {fn_atan, -minn, F(0), -minn},
  };
  for (const exact_case<F>& c : cases)
  {
    const T r = call(c.fn, T(c.x_hi, c.x_lo));
    assert(same(r.hi(), c.r));
    if (cuda::std::isnan(c.r))
    {
      assert(cuda::std::isnan(r.lo()));
    }
    else
    {
      assert(r.lo() == F(0));
    }
  }

  // +-pi/2 at the ends of the domain, and pi at acos(-1)
  assert((is_quarter_turns<T, F>(cuda::asin(T(F(1))), 2)));
  assert((is_quarter_turns<T, F>(cuda::asin(T(F(-1))), -2)));
  assert((is_quarter_turns<T, F>(cuda::acos(T(F(0))), 2)));
  assert((is_quarter_turns<T, F>(cuda::acos(T(-F(0))), 2)));
  assert((is_quarter_turns<T, F>(cuda::acos(T(F(-1))), 4)));
  assert((is_quarter_turns<T, F>(cuda::atan(T(inf)), 2)));
  assert((is_quarter_turns<T, F>(cuda::atan(T(-inf)), -2)));
  assert((is_quarter_turns<T, F>(cuda::atan(T(maxn)), 2)));
  assert((is_quarter_turns<T, F>(cuda::atan(T(-maxn)), -2)));
}

template <class F>
struct atan2_special
{
  F y;
  F x;
  int k; // expected result: k pi/4, with the sign of y for k = 0
};

// C99 F.10.1.4, with zeros, subnormals, the largest finite value and infinities on either
// side. The sign of the result is the sign of y, also for a zero y.
template <class T, class F>
TEST_HOST_DEVICE_FUNC void test_atan2_special_values()
{
  const F inf  = cuda::std::numeric_limits<F>::infinity();
  const F nan  = cuda::std::numeric_limits<F>::quiet_NaN();
  const F maxn = (cuda::std::numeric_limits<F>::max)();
  const F minn = (cuda::std::numeric_limits<F>::min)();
#if TEST_HAS_CUDA_FAST_MATH
  // --use_fast_math flushes float subnormals to zero on the device (FTZ): the smallest normal
  // stands in for the smallest subnormal there. double subnormals are kept.
  const F mind = sizeof(F) == sizeof(float) ? minn : cuda::std::numeric_limits<F>::denorm_min();
#else
  const F mind = cuda::std::numeric_limits<F>::denorm_min();
#endif // TEST_HAS_CUDA_FAST_MATH
  const F zero                   = F(0);
  const atan2_special<F> cases[] = {
    // y = +-0: +-0 for x > 0 or +0, +-pi for x < 0 or -0
    {zero, zero, 0},
    {zero, mind, 0},
    {zero, minn, 0},
    {zero, F(1), 0},
    {zero, maxn, 0},
    {zero, inf, 0},
    {zero, -zero, 4},
    {zero, -mind, 4},
    {zero, -minn, 4},
    {zero, F(-1), 4},
    {zero, -maxn, 4},
    {zero, -inf, 4},
    // x = +-0 and y != 0: +-pi/2
    {mind, zero, 2},
    {mind, -zero, 2},
    {minn, zero, 2},
    {F(1), -zero, 2},
    {maxn, zero, 2},
    // y infinite: +-pi/2 for finite x, +-pi/4 for +inf, +-3pi/4 for -inf
    {inf, zero, 2},
    {inf, -zero, 2},
    {inf, mind, 2},
    {inf, F(-1), 2},
    {inf, maxn, 2},
    {inf, -maxn, 2},
    {inf, inf, 1},
    {inf, -inf, 3},
    // x infinite and y finite: +-0 for +inf, +-pi for -inf
    {mind, inf, 0},
    {F(1), inf, 0},
    {maxn, inf, 0},
    {mind, -inf, 4},
    {F(1), -inf, 4},
    {maxn, -inf, 4},
    // subnormal and extreme finite operands
    {mind, mind, 1},
    {mind, -mind, 3},
    {minn, minn, 1},
    {maxn, maxn, 1},
    {maxn, -maxn, 3},
    {mind, maxn, 0},
    {mind, -maxn, 4},
    {maxn, mind, 2},
    {maxn, -mind, 2},
    {mind, F(-1), 4},
    {F(1), mind, 2},
  };
  for (const atan2_special<F>& c : cases)
  {
    for (int negate = 0; negate < 2; ++negate)
    {
      const F y = negate ? -c.y : c.y;
      const T r = cuda::atan2(T(y), T(c.x));
      if (c.k == 0)
      {
        assert(same(r.hi(), negate ? -zero : zero));
        assert(r.lo() == zero);
      }
      else
      {
        assert((is_quarter_turns<T, F>(r, negate ? -c.k : c.k)));
      }
    }
  }

  const F operands[] = {zero, -zero, mind, F(-1), maxn, inf, -inf, nan};
  for (F v : operands)
  {
    const T a = cuda::atan2(T(nan), T(v));
    const T b = cuda::atan2(T(v), T(nan));
    assert(cuda::std::isnan(a.hi()) && cuda::std::isnan(a.lo()));
    assert(cuda::std::isnan(b.hi()) && cuda::std::isnan(b.lo()));
  }
}

int main(int, char**)
{
  // asin, acos, atan, atan2: the largest error MPFR sweeps of 2M to 4M arguments per range
  // found, on the host and on an sm_89 device, rounded up. Table-driven kernel (low and
  // default): 6.5 for asin, 7.8 for acos, 4.1 for atan, 6.4 for atan2. Polynomial kernels
  // (high): 2.8 for asin, 3.4 for acos, 1.9 for atan, 3.4 for atan2.
  const double table_tolerance[fn_count + 1] = {8.0, 8.0, 5.0, 7.0};
  const double high_tolerance[fn_count + 1]  = {4.0, 4.5, 3.0, 4.5};
  test_accuracy<cuda::fp32mp2>(table_tolerance);
  test_accuracy<cuda::fp32mp2_low>(table_tolerance);
  test_accuracy<cuda::fp32mp2_high>(high_tolerance);
  test_special_values<cuda::fp32mp2, float>();
  test_special_values<cuda::fp32mp2_low, float>();
  test_special_values<cuda::fp32mp2_high, float>();
  test_atan2_special_values<cuda::fp32mp2, float>();
  test_atan2_special_values<cuda::fp32mp2_low, float>();
  test_atan2_special_values<cuda::fp32mp2_high, float>();

  // fp64mp2: the largest error of the same kind of sweeps, rounded up: 6.0 for asin, 5.5 for
  // acos, 3.8 for atan, 6.4 for atan2
  const double fp64_tolerance[fn_count + 1] = {8.0, 8.0, 5.0, 7.0};
  test_accuracy64<cuda::fp64mp2>(fp64_tolerance);
  test_accuracy64<cuda::fp64mp2_low>(fp64_tolerance);
  test_accuracy64<cuda::fp64mp2_high>(fp64_tolerance);
  test_special_values<cuda::fp64mp2, double>();
  test_special_values<cuda::fp64mp2_low, double>();
  test_special_values<cuda::fp64mp2_high, double>();
  test_atan2_special_values<cuda::fp64mp2, double>();
  test_atan2_special_values<cuda::fp64mp2_low, double>();
  test_atan2_special_values<cuda::fp64mp2_high, double>();

  return 0;
}
