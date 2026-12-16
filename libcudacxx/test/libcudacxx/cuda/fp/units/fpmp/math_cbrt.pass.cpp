// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// UNSUPPORTED: enable-tile
// UNSUPPORTED: force-tile
// error: device math intrinsics are unsupported in tile code

//===----------------------------------------------------------------------===//
//
//  Unit test: fp32mp2 cbrt and rcbrt across the argument reduction: every
//  residue of the exponent modulo 3, both signs, the ends of the normal range
//  and subnormal high limbs. The host and the device seed the Halley step
//  differently (a refined polynomial and the SFU lg2/ex2 pair); either way each
//  result must lie within 16u^2 (u = 2^-24) of an MPFR reference, held as a
//  double pair. A subnormal high limb is scaled on its bits, so these cases
//  hold under --use_fast_math too.
//
//  fp64mp2 cbrt and rcbrt, at every accuracy level: the same reduction, each
//  result within 2u^2 (u = 2^-53) of a reference of three doubles; the largest
//  error measured is 1.8u^2, the same on the host and the device. Also checked:
//  the cube root of a cube is exact, its cube a single double or a pair, the
//  reciprocal cube root of a power of 8 is exact, and the C99 Annex F special
//  values.
//
//===----------------------------------------------------------------------===//

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>

#include "test_macros.h"

struct cbrt_case
{
  float x_hi;
  float x_lo;
  double cbrt_hi;
  double cbrt_lo;
  double rcbrt_hi;
  double rcbrt_lo;
};

// Relative error of r in units of u^2 = 2^-48. r.hi() - ref_hi is exact, as the two are
// within a factor of 2, so the measurement itself errs by about 2^-53 of the reference.
TEST_HOST_DEVICE_FUNC double rel_err_u2(cuda::fp32mp2 r, double ref_hi, double ref_lo)
{
  double d = ((static_cast<double>(r.hi()) - ref_hi) + static_cast<double>(r.lo())) - ref_lo;
  return cuda::std::fabs(d) / cuda::std::fabs(ref_hi) * 0x1p48;
}

TEST_HOST_DEVICE_FUNC void test_cbrt()
{
  // MPFR 4.2.2, 256-bit precision: x, cbrt(x) and 1 / cbrt(x).
  cbrt_case cases[] = {
    {0x1.3c1ebap-2f,
     -0x1.9199f8p-28f,
     0x1.5a0915d3844ep-1,
     -0x1.992c0d90b6c97p-56,
     0x1.7ac82e5df444p+0,
     -0x1.4d37bc18c89d6p-54},
    {-0x1.533ep-1f,
     0x1.cf1818p-26f,
     -0x1.be5ba12e46e15p-1,
     0x1.7f4b40a6dec05p-56,
     -0x1.25a5d2c0b26e1p+0,
     0x1.750451cf1de44p-56},
    {0x1.eefa3p+0f,
     0x1.63d5cp-26f,
     0x1.3eecc51be0c31p+0,
     0x1.b3459fafc69cep-54,
     0x1.9afb150224aa3p-1,
     0x1.f788f8957a15dp-55},
    {-0x1.9a9892p+1f,
     0x0p+0f,
     -0x1.798ce3759c11dp+0,
     0x1.ea848fb21c871p-56,
     -0x1.5b2a0f4dfbddap-1,
     0x1.979ed69f05accp-55},
    {0x1.c8e28ap+2f,
     -0x1.a7eee8p-23f,
     0x1.eced34dbbb50ep+0,
     -0x1.d92e7caa94ed6p-54,
     0x1.09e7dd5e09eabp-1,
     -0x1.50a6ad53b1a05p-55},
    {-0x1.ee73b2p+3f,
     0x1.7f4008p-22f,
     -0x1.3ecfdf9582da1p+1,
     0x1.c49f8f651ca61p-53,
     -0x1.9b205529c07a4p-2,
     0x1.270a26a8409c6p-58},
    {0x1.73107p+127f,
     0x1.e587a8p+102f,
     0x1.6d05c478885a9p+42,
     0x1.a142fc2a438d1p-13,
     0x1.671446dad8861p-43,
     0x1.e88c76fdb9f84p-97},
    {-0x1.e637bap+126f,
     0x0p+0f,
     -0x1.3d08471f2f756p+42,
     0x1.4dbd62b1e6c65p-14,
     -0x1.9d6f25afc0f88p-43,
     0x1.62df59ca05923p-99},
    {0x1.eeca0cp-126f,
     0x0p+0f,
     0x1.3ee26dd2be81cp-42,
     -0x1.956e9e749aaf3p-96,
     0x1.9b0868d9bfe0ep+41,
     0x1.e7c6e99048aa9p-14},
    {-0x1.927f24p-125f,
     0x0p+0f,
     -0x1.770d25146e965p-42,
     -0x1.1f941548cbbdbp-96,
     -0x1.5d7a3c316ap+41,
     -0x1.31398dd733737p-13},
    // subnormal arguments
    {0x1.499c8p-128f,
     0x0p+0f,
     0x1.5ee3c6d24e20cp-43,
     0x1.c940875e1050bp-100,
     0x1.758ab5513e206p+42,
     0x1.ef50f0371dfbcp-13},
    {-0x1.f56348p-128f,
     0x0p+0f,
     -0x1.938c23475d4bp-43,
     0x1.77e05f390229dp-97,
     -0x1.44ccac5870666p+42,
     0x1.4c1b7e64450ap-18},
    {0x1.103268p-37f,
     -0x1.482748p-63f,
     0x1.9ec535360affdp-13,
     0x1.59da9799791dp-68,
     0x1.3c02d2549f04ep+12,
     -0x1.ae55088286c4fp-42},
    {-0x1.2f6132p+33f,
     -0x1.5dfcb8p+8f,
     -0x1.0ee87f5815155p+11,
     -0x1.16f4a227d58f2p-43,
     -0x1.e3d30d551796p-12,
     -0x1.0722142cdf829p-70},
    {0x1.a05954p+0f,
     -0x1.660e04p-25f,
     0x1.2d0e122ac5dcp+0,
     0x1.0c9837b436326p-54,
     0x1.b3602a6482568p-1,
     -0x1.f967f5d73719ep-55},
    {-0x1.acd664p+0f,
     0x0p+0f,
     -0x1.300912e03fc09p+0,
     -0x1.249c544d55f6cp-57,
     -0x1.af1b8dadd8ce7p-1,
     0x1.2e4c170e686ecp-55},
  };
  for (cbrt_case c : cases)
  {
    cuda::fp32mp2 x(c.x_hi, c.x_lo);
    assert(rel_err_u2(cuda::cbrt(x), c.cbrt_hi, c.cbrt_lo) <= 16.0);
    assert(rel_err_u2(cuda::rcbrt(x), c.rcbrt_hi, c.rcbrt_lo) <= 16.0);
  }
}

struct cbrt_case_fp64
{
  double x_hi;
  double x_lo;
  double cbrt_hi;
  double cbrt_lo;
  double cbrt_lo2;
  double rcbrt_hi;
  double rcbrt_lo;
  double rcbrt_lo2;
};

// Relative error of r in units of u^2 = 2^-106, against a reference of three doubles.
template <class T>
TEST_HOST_DEVICE_FUNC double rel_err_u2(T r, double ref_hi, double ref_lo, double ref_lo2)
{
  const double d = (((r.hi() - ref_hi) + r.lo()) - ref_lo) - ref_lo2;
  return cuda::std::fabs(d) / cuda::std::fabs(ref_hi) * 0x1p106;
}

template <class T>
TEST_HOST_DEVICE_FUNC void test_cbrt_fp64()
{
  // mpmath, 600-bit precision: x, cbrt(x) and 1 / cbrt(x). The first rows cover the residues of
  // the exponent modulo 3 with both signs, the ends of the normal range and subnormal high
  // limbs; the rest are the worst arguments of the accuracy sweeps.
  cbrt_case_fp64 cases[] = {
    {0x1.a05954c3e1f27p+0,
     -0x1.660e04a8b3c1dp-54,
     0x1.2d0e128522f88p+0,
     0x1.66a854edfce4dp-56,
     -0x1.6121d53160199p-110,
     0x1.b36029e1d4013p-1,
     -0x1.9989e6dfa7d97p-55,
     0x1.fa2f120087b52p-110},
    {-0x1.acd664p+0,
     0x0p+0,
     -0x1.300912e03fc09p+0,
     -0x1.249c544d55f6cp-57,
     -0x1.6083cd2c8932ap-113,
     -0x1.af1b8dadd8ce7p-1,
     0x1.2e4c170e686ecp-55,
     0x1.91fbbc3d9e0e8p-113},
    {0x1.3c0ca428c59fbp-1,
     0x1.1bp-56,
     0x1.b3f1e64ad416ap-1,
     0x1.c3ea58c5ef92bp-57,
     0x1.d7139122a5c3ap-111,
     0x1.2ca96e113abf9p+0,
     0x1.35fd5d12ad05fp-58,
     -0x1.e467b74e0e6ccp-112},
    {-0x1.9e3779b97f4a8p-2,
     -0x1.fp-57,
     -0x1.7aa828d1dbcep-1,
     -0x1.4c907e1bce6ffp-59,
     0x1.407ed2eb426b9p-113,
     -0x1.5a2659271b041p+0,
     -0x1.2ebecad07c106p-54,
     0x1.bfde2381bb315p-108},
    {0x1.6a09e667f3bcdp-3,
     0x1.21165f626cdd5p-57,
     0x1.1f59ac3c7d6cp-1,
     0x1.d676c3af1910dp-59,
     -0x1.7d5f25987501fp-113,
     0x1.c823e074ec129p+0,
     -0x1.a1b507fc59765p-58,
     -0x1.f2981d92ef883p-112},
    {0x1.c5bf891b4ef6bp+1,
     -0x1.4p-53,
     0x1.8656b4ebab6bcp+0,
     -0x1.6268683a14393p-57,
     -0x1.619b09b86c11ap-111,
     0x1.4fca59bd57c2p-1,
     -0x1.55bd02bed567ep-55,
     -0x1.e978b5e26a7a7p-110},
    {-0x1.243f6a8885a31p+2,
     0x1.1a62633145c07p-52,
     -0x1.a8b6e4ef8fc3ap+0,
     -0x1.d52a47250bf53p-56,
     0x1.d11da0251ebc4p-110,
     -0x1.349cb0acb54b7p-1,
     -0x1.a97394c2b1113p-55,
     -0x1.63e1e5e0c698ep-110},
    {0x1.5bf0a8b145769p+3,
     0x1.4d57ee2b1013ap-51,
     0x1.1b921de874d05p+1,
     -0x1.bb2e6e6d5d9ecp-55,
     0x1.0906d3691652dp-109,
     0x1.ce383f4016125p-2,
     -0x1.072e3c5664301p-58,
     -0x1.5cf88be78db8ap-114},
    {0x1.fffffffffffffp+1023,
     0x1.fp+969,
     0x1.428a2f98d728bp+341,
     -0x1.cca0135d890cep+286,
     -0x1.987ac4c53490bp+232,
     0x1.965fea53d6e3dp-342,
     -0x1.698da10c81124p-396,
     -0x1.e54c06b6e1882p-454},
    {-0x1.23456789abcdep+1022,
     0x1.8p+967,
     -0x1.a83da5d2353dbp+340,
     0x1.ce843a2aca9a2p+285,
     -0x1.0543e75d55a7dp+231,
     -0x1.34f4e3f0653b1p-341,
     -0x1.e2d87957a58bap-400,
     -0x1.932bfad2fbep-454},
    {0x1.9p+1021,
     0x0p+0,
     0x1.764636974629cp+340,
     0x1.14cbbee869cdap+284,
     0x1.f55e50f2888f6p+230,
     0x1.5e33fca656a43p-341,
     -0x1.4d096d4214924p-398,
     -0x1.796fee9428c09p-453},
    {0x1p-1022,
     0x0p+0,
     0x1.428a2f98d728bp-341,
     -0x1.ddc22548ea41ep-397,
     0x1.43430a23c40a4p-451,
     0x1.965fea53d6e3dp+340,
     -0x1.f53e999952f09p+286,
     0x1.37bc6601d8856p+230},
    {-0x1.8p-1021,
     0x0.0000000000001p-1022,
     -0x1.d12ed0af1a27fp-341,
     0x1.fea91b591bd3dp-396,
     -0x1.6db34645d3eb1p-451,
     -0x1.19c3b38e975a8p+340,
     -0x1.12f2dbe1bc4c5p+283,
     -0x1.b393025f1f5bcp+227},
    {0x1.921fb54442d18p-970,
     0x0.469898cc51702p-1022,
     0x1.d8639fdcb60eap-324,
     0x1.395f4a6294c72p-379,
     0x1.0f1dc46442deap-433,
     0x1.1577557832337p+323,
     -0x1.ed57fb44c731ep+269,
     -0x1.d528129b98143p+213},
    {0x0.0000000000001p-1022, 0x0p+0, 0x1p-358, 0x0p+0, 0x0p+0, 0x1p+358, 0x0p+0, 0x0p+0},
    {-0x0.fffffffffffffp-1022,
     0x0p+0,
     -0x1.428a2f98d728ap-341,
     -0x1.da81e1e1fbe3fp-395,
     0x1.455699879b435p-450,
     -0x1.965fea53d6e3dp+340,
     -0x1.44b4f6b3b1f9fp+283,
     0x1.4c08e66454ff3p+229},
    {0x0.0123456789abcp-1022,
     0x0p+0,
     0x1.a83da5d23536fp-344,
     0x1.543d8ccc63fd1p-400,
     0x1.c938ba5f0f64ap-454,
     0x1.34f4e3f0653ffp+343,
     0x1.c431b87994c4ap+289,
     0x1.4aaed3bdddc8dp+235},
    {-0x0.0000000000123p-1022,
     0x0p+0,
     -0x1.a81bf0e9dc1d8p-356,
     -0x1.2dab725eed4b7p-410,
     0x1.9da5b70aa337fp-465,
     -0x1.350d71f529dd8p+355,
     0x1.eff883c18081fp+300,
     -0x1.5a21a512f9449p+242},
    {0x1.103268a7d1c3ep-37,
     -0x1.482748p-92,
     0x1.9ec535b4f3fa8p-13,
     0x1.f8670679ea6cp-68,
     0x1.99fb70d794c77p-127,
     0x1.3c02d1f3eddcbp+12,
     0x1.d04036b571546p-43,
     0x1.a79326d0aff67p-98},
    {-0x1.2f6132c5a17e9p+333,
     -0x1.5dfcb8p+279,
     -0x1.0ee87f5ed20ap+111,
     -0x1.aec286168aaa3p+54,
     0x1.0969a05cdf956p+0,
     -0x1.e3d30d490eed5p-112,
     -0x1.8ef67066c79f5p-166,
     0x1.96d6bc1f09aa2p-220},
    {0x1.07c4a6f93ce54p+0,
     -0x1.f2cb799ce2e29p-54,
     0x1.02904a38d92d6p+0,
     -0x1.7cf299bf77a7cp-54,
     -0x1.da96dab535102p-108,
     0x1.faec6f2a39e4ep-1,
     0x1.d72af24d10b3dp-55,
     0x1.4cbf2b9c6708p-110},
    {0x1.0419a0f8ed495p+996,
     -0x1.8d67066e628d9p+942,
     0x1.015c065b4a692p+332,
     -0x1.93a4dcb22cec9p+278,
     -0x1.dac1fdc14475fp+224,
     0x1.fd4ba08c5d829p-333,
     0x1.6fa18f54e55e6p-388,
     0x1.9be1f5dc47b3ep-443},
    {0x1.000360763baacp+33,
     0x1.dfb0f7a79e461p-21,
     0x1.0001202624e2ap+11,
     -0x1.4cb82b6da0cc5p-43,
     0x1.e9f36481329b3p-97,
     0x1.fffdbfb63ee3ap-12,
     0x1.a0d27b1a6a38ap-68,
     -0x1.5d605c23a1c52p-125},
    {0x1.0135b48504f9ep-966,
     0x1.3786c0da43ebbp-1020,
     0x1.006712a6c19a8p-322,
     -0x1.4964e3f3ca6a5p-376,
     -0x1.d2a3ecca888e4p-430,
     0x1.ff322d9126429p+321,
     -0x1.b8fa2a17cb82bp+266,
     0x1.31a86b27d27e1p+212},
    {0x0.8b4ea6f05e60ap-1022,
     0x0p+0,
     0x1.0753942618849p-341,
     -0x1.4393a41bb3fb6p-395,
     -0x1.e1e6b5da64711p-456,
     0x1.f1c135d4f3d15p+340,
     -0x1.acb48b2a5c791p+285,
     0x1.049547e678f69p+228},
    {0x1.090dc798e80c3p+1023,
     -0x1.e389e9d8ad64dp+969,
     0x1.02fba8fbbd498p+341,
     -0x1.85e27bca865ap+287,
     -0x1.cd214e3b37201p+233,
     0x1.fa1a459f91bfp-342,
     -0x1.cbdd14a5112fcp-396,
     -0x1.e216a9a3451b4p-451},
    {0x1.dc6443cc46323p-1,
     -0x1.607af24281416p-55,
     0x1.f3d820020f804p-1,
     0x1.4f60e2347c993p-55,
     0x1.695eb51672312p-109,
     0x1.0639c6c78a3dap+0,
     -0x1.0bc9e41bb4f7dp-54,
     0x1.92ad1711a5cbep-108},
    {0x1.e12a4ce5d9e92p+995,
     0x1.42846170a2468p+941,
     0x1.f5821aa005513p+331,
     0x1.3e7eb5ca7af76p+277,
     0x1.f370aaeaa86c5p+217,
     0x1.055b0b078de7cp-332,
     0x1.b3494a7260d9fp-386,
     -0x1.b8c34092e9706p-440},
    {0x1.6be7520719917p+32,
     -0x1.9442f353af123p-22,
     0x1.c8ec09990f8edp+10,
     -0x1.3f02b8bc175b1p-44,
     -0x1.f8638ae793867p-99,
     0x1.1edbcb93b3065p-11,
     -0x1.02e1f2eecb1b9p-65,
     0x1.706f53b6d188ap-119},
    {0x1.cc115e9739fe8p-967,
     0x1.cb3390f1b32fep-1021,
     0x1.ee1190e9cbf0fp-323,
     0x1.9aa7ba50f1fbbp-377,
     0x1.a62d95786ce33p-431,
     0x1.094a8499e8b18p+322,
     -0x1.0d83275d27bafp+268,
     -0x1.eaf21a94d0621p+214},
    {0x0.6cdd8ad8c8f74p-1022,
     0x0p+0,
     0x1.e519370f0751dp-342,
     0x1.49064385e9e7p-397,
     0x1.2bb557cda461ap-451,
     0x1.0e3259305b052p+341,
     0x1.b2a4a4e2b750dp+287,
     0x1.6c4a2789b74a3p+232},
    {0x1.729d9a48b52a5p+1022,
     0x1.be06c3d57eca6p+968,
     0x1.cbb6d390e103ap+340,
     0x1.b389e2dc33539p+285,
     0x1.8ff5eceb2a318p+231,
     0x1.1d1dc58d7929dp-341,
     -0x1.f595e532e0c36p-395,
     0x1.3d568b45f58ep-449},
    // A low limb of half an ulp of the high limb: rcbrt errs by 1.68u^2 and 1.82u^2.
    {-0x1.5ac1bdb15e5aap-1021,
     -0x0.0000000000001p-1022,
     -0x1.c1a1329c1ff71p-341,
     -0x1.0a91e6d3ae8b4p-395,
     -0x1.a7b15e29a0298p-449,
     -0x1.2382d14d8fcecp+340,
     -0x1.e64eafeae9e1cp+286,
     -0x1.686c2cac48dabp+230},
    {0x1.f3c30d3e45788p+1022,
     -0x1p+969,
     0x1.fbe34044289e5p+340,
     -0x1.24edebc6050aap+285,
     0x1.52d648591aef3p+230,
     0x1.0212a2ef6a12dp-341,
     0x1.c28e277160c47p-395,
     0x1.5c589ad8fca28p-450},
  };
  for (cbrt_case_fp64 c : cases)
  {
    T x(c.x_hi, c.x_lo);
    assert(rel_err_u2(cuda::cbrt(x), c.cbrt_hi, c.cbrt_lo, c.cbrt_lo2) <= 2.0);
    assert(rel_err_u2(cuda::rcbrt(x), c.rcbrt_hi, c.rcbrt_lo, c.rcbrt_lo2) <= 2.0);
  }
}

// The cube root of m^3 2^(3k) is the pair (m 2^k, 0), and the reciprocal cube root of 2^(3k) is (2^-k, 0).
template <class T>
TEST_HOST_DEVICE_FUNC void test_exact_fp64()
{
  const double roots[] = {1.0, 3.0, 5.0, 7.0, 10.0, 1000.0, 99999.0, 0x1.ffffp+16, 0x1.2345p-300, 0x1.8p+330, 0x1p-357};
  for (double m : roots)
  {
    const double cube = (m * m) * m; // exact: m has at most 17 significant bits
    const T pos       = cuda::cbrt(T(cube));
    const T neg       = cuda::cbrt(T(-cube));
    assert(pos.hi() == m && pos.lo() == 0.0);
    assert(neg.hi() == -m && neg.lo() == 0.0);
  }
  // Roots of 19 to 35 bits, whose cubes need both limbs: {m 2^k, (m^3 2^(3k))_hi, (m^3 2^(3k))_lo}.
  const double pair_cubes[][3] = {
    {0x1.00004p+18, 0x1.0000c0003p+54, 0x1p+0}, // 2^18 + 1
    {0x1.696969694p+34, 0x1.682944ba0ee71p+103, -0x1.61afa5f5aed18p+49}, // 0x5a5a5a5a5
    {0x1.ffffffffcp+124, 0x1.ffffffff4p+374, 0x1.7ffffffffp+306}, // (2^35 - 1) 2^90
    {0x1.d6f3454p-304, 0x1.8e75e169218bp-910, 0x1.20e4cb4p-964}, // 123456789 2^-330
    {0x1.00000004p+330, 0x1.0000000cp+990, 0x1.80000002p+931}, // (2^30 + 1) 2^300
    {0x1.00000004p-321, 0x1.0000000cp-963, 0x1.80000002p-1022}, // (2^30 + 1) 2^-351
  };
  for (const auto& c : pair_cubes)
  {
    const T pos = cuda::cbrt(T(c[1], c[2]));
    const T neg = cuda::cbrt(T(-c[1], -c[2]));
    assert(pos.hi() == c[0] && pos.lo() == 0.0);
    assert(neg.hi() == -c[0] && neg.lo() == 0.0);
  }
  const double powers[] = {0x1p+3, 0x1p-3, 0x1p+1020, 0x1p-1020, 0x1p-1074};
  const double recips[] = {0x1p-1, 0x1p+1, 0x1p-340, 0x1p+340, 0x1p+358};
  for (int i = 0; i < 5; ++i)
  {
    const T pos = cuda::rcbrt(T(powers[i]));
    const T neg = cuda::rcbrt(T(-powers[i]));
    assert(pos.hi() == recips[i] && pos.lo() == 0.0);
    assert(neg.hi() == -recips[i] && neg.lo() == 0.0);
  }
}

template <class T>
TEST_HOST_DEVICE_FUNC void test_special_values_fp64()
{
  const double inf = cuda::std::numeric_limits<double>::infinity();
  const double nan = cuda::std::numeric_limits<double>::quiet_NaN();

  // cbrt(+-0) = +-0, cbrt(+-inf) = +-inf, cbrt(NaN) = NaN
  T r = cuda::cbrt(T(0.0));
  assert(r.hi() == 0.0 && !cuda::std::signbit(r.hi()) && r.lo() == 0.0);
  r = cuda::cbrt(T(-0.0));
  assert(r.hi() == 0.0 && cuda::std::signbit(r.hi()) && r.lo() == 0.0);
  r = cuda::cbrt(T(inf));
  assert(r.hi() == inf && r.lo() == 0.0);
  r = cuda::cbrt(T(-inf));
  assert(r.hi() == -inf && r.lo() == 0.0);
  r = cuda::cbrt(T(nan));
  assert(cuda::std::isnan(r.hi()));

  // rcbrt(+-0) = +-inf, rcbrt(+-inf) = +-0, rcbrt(NaN) = NaN
  r = cuda::rcbrt(T(0.0));
  assert(r.hi() == inf && r.lo() == 0.0);
  r = cuda::rcbrt(T(-0.0));
  assert(r.hi() == -inf && r.lo() == 0.0);
  r = cuda::rcbrt(T(inf));
  assert(r.hi() == 0.0 && !cuda::std::signbit(r.hi()) && r.lo() == 0.0);
  r = cuda::rcbrt(T(-inf));
  assert(r.hi() == 0.0 && cuda::std::signbit(r.hi()) && r.lo() == 0.0);
  r = cuda::rcbrt(T(nan));
  assert(cuda::std::isnan(r.hi()));

  // A pair that cuda::isnan calls NaN gives NaN: a NaN low limb, under a zero or an infinite
  // high limb, and two infinities of opposite sign, which a low-accuracy operation can leave.
  const T nan_pairs[] = {T(0.0, nan), T(inf, nan), T(-inf, nan), T(inf, -inf), T(-inf, inf)};
  for (const T& x : nan_pairs)
  {
    assert(cuda::std::isnan(cuda::cbrt(x).hi()));
    assert(cuda::std::isnan(cuda::rcbrt(x).hi()));
  }
}

int main(int, char**)
{
  test_cbrt();
  test_cbrt_fp64<cuda::fp64mp2>();
  test_cbrt_fp64<cuda::fp64mp2_low>();
  test_cbrt_fp64<cuda::fp64mp2_high>();
  test_exact_fp64<cuda::fp64mp2>();
  test_special_values_fp64<cuda::fp64mp2>();
  test_special_values_fp64<cuda::fp64mp2_low>();
  test_special_values_fp64<cuda::fp64mp2_high>();
  return 0;
}
