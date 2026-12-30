// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// UNSUPPORTED: nvrtc
// note: the host half of this test resets and reads the device record through the CUDA
// runtime API, which is not available in NVRTC's device-only translation unit
// UNSUPPORTED: enable-tile
// error: the instrumentation updates its counters with atomics, which are unsupported in
// tile code

//===----------------------------------------------------------------------===//
//
//  Unit test: statistics-collecting fpmp2 wrapper (fpmp2_stat).
//
//  The wrapper must observe arithmetic without changing it, so the test computes
//  everything twice - once on fp32mp2 and once on fp32mp2_stat - and requires the
//  two to agree bit for bit: operators, compound assignments, increments, mixed
//  scalar and mixed wrapped-type forms, the untraced helpers (sqrt, rsqrt, fma,
//  mad, renormalize) and the math wrappers. It also covers the layout promise
//  (same size, alignment and trivial copyability as the wrapped type) and the
//  conversion surface.
//
//  Under CUDA a second part checks the record itself: that a reset arms the range
//  sentinels and zeroes the counters, and that a kernel with a known operation mix
//  produces exactly the expected counts. The parity part runs on the host and, under
//  CUDA, on the device.
//
//===----------------------------------------------------------------------===//

// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_ENABLE_FPTOOL
// note: fptool is opt-in, because its types carry mutable state at namespace scope;
// see <cuda/__fp/fptool_common.h>

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/fptool>
#include <cuda/launch>
#include <cuda/memory_resource>
#include <cuda/std/cassert>
#include <cuda/std/cstring>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <nv/target>

#include <cmath>

#include "test_macros.h"

using base_t     = cuda::fp32mp2;
using stat_t     = cuda::fp32mp2_stat;
using base_low_t = cuda::fp32mp2_low;
using stat_low_t = cuda::fp32mp2_stat_low;

// The drop-in promise in memory.
static_assert(sizeof(stat_t) == sizeof(base_t));
static_assert(alignof(stat_t) == alignof(base_t));
static_assert(cuda::std::is_trivially_copyable_v<stat_t>);
static_assert(sizeof(cuda::fp64mp2_stat) == sizeof(cuda::fp64mp2));
static_assert(cuda::std::is_trivially_copyable_v<cuda::fp64mp2_stat>);

// The wrapper reports the same characteristics as the wrapped type.
static_assert(cuda::std::numeric_limits<stat_t>::digits == cuda::std::numeric_limits<base_t>::digits);
static_assert(cuda::std::numeric_limits<stat_t>::is_specialized);

// The compound forms accept exactly the scalars the wrapped type accepts.
template <class T, class S, class = void>
struct can_mul_assign : cuda::std::false_type
{};
template <class T, class S>
struct can_mul_assign<T, S, cuda::std::void_t<decltype(cuda::std::declval<T&>() *= cuda::std::declval<S>())>>
    : cuda::std::true_type
{};
static_assert(can_mul_assign<stat_t, float>::value && can_mul_assign<base_t, float>::value);
static_assert(can_mul_assign<stat_t, int>::value == can_mul_assign<base_t, int>::value);
static_assert(can_mul_assign<stat_t, double>::value == can_mul_assign<base_t, double>::value);

// A pair of limbs, compared bitwise so that a sign of zero or a NaN payload cannot hide
// a difference.
struct pair_t
{
  float hi;
  float lo;
};

TEST_HOST_DEVICE_FUNC bool same(const pair_t& lhs, const pair_t& rhs)
{
  return cuda::std::memcmp(&lhs, &rhs, sizeof(pair_t)) == 0;
}

template <class _Tp>
TEST_HOST_DEVICE_FUNC pair_t limbs(const _Tp& value)
{
  return pair_t{value.hi(), value.lo()};
}

// Every operation below is computed on both types and the two results compared, so the
// harness needs no expected values: the wrapped type is the reference.
//
// The operands are read through a volatile, so that both sides are computed when the test
// runs. nvcc does not always fold the round-to-nearest intrinsics on constants to the bits
// the device computes (a tie can go to the other neighbor), and it can fold an expression on
// one type while leaving the same expression on the other type to the device.
TEST_HOST_DEVICE_FUNC void test_parity()
{
  volatile float va = 1.123456789f;
  volatile float vb = 2.987654321f;
  volatile float vc = 0.577215664f;
  const float fa    = va;
  const float fb    = vb;
  const float fc    = vc;

  const base_t ba(fa), bb(fb), bc(fc);
  const stat_t sa(fa), sb(fb), sc(fc);

  assert(same(limbs(ba + bb), limbs(sa + sb)));
  assert(same(limbs(ba - bb), limbs(sa - sb)));
  assert(same(limbs(ba * bb), limbs(sa * sb)));
  assert(same(limbs(ba / bb), limbs(sa / sb)));
  assert(same(limbs(-ba), limbs(-sa)));
  assert(same(limbs(renormalize(ba)), limbs(renormalize(sa))));

  { // compound assignment chain
    base_t b = ba;
    stat_t s = sa;
    b += bb;
    s += sb;
    b -= bc;
    s -= sc;
    b *= bb;
    s *= sb;
    b /= bc;
    s /= sc;
    b += fc;
    s += fc;
    b -= fc;
    s -= fc;
    b *= fc;
    s *= fc;
    b /= fb;
    s /= fb;
    assert(same(limbs(b), limbs(s)));
  }

  { // a scalar that one limb cannot hold is converted to the pair, not narrowed to a limb
    const int wide = 16777217; // 2^24 + 1
    base_t b       = ba;
    stat_t s       = sa;
    b += wide;
    s += wide;
    assert(same(limbs(b), limbs(s)));
    b *= wide;
    s *= wide;
    assert(same(limbs(b), limbs(s)));
    b /= wide;
    s /= wide;
    assert(same(limbs(b), limbs(s)));
    b -= wide;
    s -= wide;
    assert(same(limbs(b), limbs(s)));
    assert(same(limbs(ba * wide), limbs(sa * wide)));
    assert(same(limbs(wide - ba), limbs(wide - sa)));
  }

  { // increment and decrement, prefix and postfix
    base_t b = ba;
    stat_t s = sa;
    ++b;
    ++s;
    --b;
    --s;
    b++;
    s++;
    b--;
    s--;
    assert(same(limbs(b), limbs(s)));
  }

  // mixed with a built-in scalar, both operand orders
  assert(same(limbs(fc * ba), limbs(fc * sa)));
  assert(same(limbs(ba * fc), limbs(sa * fc)));
  assert(same(limbs(ba + 2), limbs(sa + 2)));
  assert(same(limbs(3 - ba), limbs(3 - sa)));
  assert(same(limbs(ba / 2.0f), limbs(sa / 2.0f)));

  // mixed with the wrapped type, both operand orders: these must stay instrumented and
  // must not be ambiguous
  assert(same(limbs(ba + bb), limbs(sa + bb)));
  assert(same(limbs(ba + bb), limbs(ba + sb)));
  assert(same(limbs(ba - bb), limbs(sa - bb)));
  assert(same(limbs(ba * bb), limbs(ba * sb)));
  assert(same(limbs(ba / bb), limbs(sa / bb)));
  static_assert(cuda::std::is_same_v<decltype(sa + bb), stat_t>);
  static_assert(cuda::std::is_same_v<decltype(ba + sb), stat_t>);

  // untraced arithmetic helpers
  assert(same(limbs(sqrt(bb)), limbs(sqrt(sb))));
  assert(same(limbs(rsqrt(bb)), limbs(rsqrt(sb))));
  assert(same(limbs(fma(ba, bb, bc)), limbs(fma(sa, sb, sc))));
  assert(same(limbs(mad(ba, bb, bc)), limbs(mad(sa, sb, sc))));
  assert(same(limbs(fma(ba, bb, base_t(2.0f))), limbs(fma(sa, sb, 2.0f))));

  // math wrappers against the same functions on the wrapped type
  assert(same(limbs(exp(bc)), limbs(exp(sc))));
  assert(same(limbs(log(bb)), limbs(log(sb))));
  assert(same(limbs(pow(bb, bc)), limbs(pow(sb, sc))));
  assert(same(limbs(hypot(ba, bb)), limbs(hypot(sa, sb))));
  assert(same(limbs(fabs(-ba)), limbs(fabs(-sa))));
  assert(same(limbs(fmax(ba, bb)), limbs(fmax(sa, sb))));
  assert(same(limbs(ldexp(ba, 3)), limbs(ldexp(sa, 3))));
  assert(same(limbs(norm3d(ba, bb, bc)), limbs(norm3d(sa, sb, sc))));
  assert(ilogb(bb) == ilogb(sb));
  assert(lround(bb) == lround(sb));

  // the standard spellings must reach the emulated implementation, not narrow to double
  assert(same(limbs(cuda::std::exp(bc)), limbs(cuda::std::exp(sc))));
  assert(same(limbs(cuda::std::hypot(ba, bb)), limbs(cuda::std::hypot(sa, sb))));

  { // out-pointer functions
    base_t bs, bcos;
    stat_t ss, scos;
    sincos(bc, &bs, &bcos);
    sincos(sc, &ss, &scos);
    assert(same(limbs(bs), limbs(ss)));
    assert(same(limbs(bcos), limbs(scos)));

    base_t bi;
    stat_t si;
    const base_t bf = modf(bb, &bi);
    const stat_t sf = modf(sb, &si);
    assert(same(limbs(bi), limbs(si)));
    assert(same(limbs(bf), limbs(sf)));

    int bq = 0, sq = 0;
    assert(same(limbs(remquo(bb, bc, &bq)), limbs(remquo(sb, sc, &sq))));
    assert(bq == sq);
  }

  // comparisons, against the wrapper, the wrapped type and a scalar
  assert(sa == sa);
  assert(sa != sb);
  assert(sa < sb);
  assert(!(sa > sb));
  assert(sa <= sb);
  assert(sb >= sa);
  assert(sa == ba);
  assert(ba == sa);
  assert(sa < bb);
  assert(bb > sa);
  assert(sa != 0.0f);
  assert(0.0f < sa);

  // classification
  assert(fpmp_isfinite(sa) == fpmp_isfinite(ba));
  assert(fpmp_isnan(sa) == fpmp_isnan(ba));
  assert(isfinite(sa) != 0);
  assert(isnan(sa) == 0);

  // conversions: to and from the wrapped type, to built-in types, and across accuracy
  const base_t to_base   = sa; // implicit
  const stat_t from_base = ba; // implicit
  assert(same(limbs(to_base), limbs(sa)));
  assert(same(limbs(from_base), limbs(ba)));
  assert(static_cast<double>(sa) == static_cast<double>(ba));
  assert(static_cast<float>(sa) == static_cast<float>(ba));
  assert(static_cast<int>(sb) == static_cast<int>(bb));

  const base_low_t base_low       = static_cast<base_low_t>(ba);
  const stat_low_t stat_low       = static_cast<stat_low_t>(sa);
  const stat_low_t stat_from_base = static_cast<stat_low_t>(ba);
  assert(same(limbs(base_low), limbs(stat_low)));
  assert(same(limbs(base_low), limbs(stat_from_base)));

  { // volatile storage round-trip, the pattern used for shared-memory scalars
    volatile stat_t vs = sa;
    const stat_t loaded(vs);
    assert(same(limbs(sa), limbs(loaded)));
    assert(vs.hi() == sa.hi() && vs.lo() == sa.lo());
    vs = sb;
    const stat_t reloaded(vs);
    assert(same(limbs(sb), limbs(reloaded)));
  }

  { // trivially copyable in practice: a byte copy carries the value
    stat_t dst(0.0f);
    cuda::std::memcpy(&dst, &sa, sizeof(stat_t));
    assert(same(limbs(dst), limbs(sa)));
  }

  { // the double-double instantiation, so both limb types are exercised
    using dbase_t      = cuda::fp64mp2;
    using dstat_t      = cuda::fp64mp2_stat;
    volatile double vd = 1.25;
    const double d     = vd;
    const dbase_t db(d);
    const dstat_t ds(d);
    const dbase_t br = (db + db) * db / db - db;
    const dstat_t sr = (ds + ds) * ds / ds - ds;
    assert(br.hi() == sr.hi() && br.lo() == sr.lo());
    // sqrt is native to fpmp for both limb types; the transcendentals of a double-double
    // fall back to binary128 on the host, which would pull libquadmath into this test.
    assert(sqrt(db).hi() == sqrt(ds).hi());
    assert(fabs(-db).hi() == fabs(-ds).hi());
  }
}

#if _CCCL_CUDA_COMPILATION()

__global__ void parity_kernel()
{
  test_parity();
}

// A kernel by one thread with a hand-counted operation mix.
constexpr unsigned long long int expected_add = 3ull;
constexpr unsigned long long int expected_sub = 3ull;
constexpr unsigned long long int expected_mul = 4ull;
constexpr unsigned long long int expected_div = 3ull;
constexpr unsigned long long int expected_ops = expected_add + expected_sub + expected_mul + expected_div;

__global__ void counting_kernel(float* sink)
{
  stat_t a(1.5f), b(0.25f);

  stat_t s = a + b; // add
  s        = s - b; // sub
  s        = s * b; // mul
  s        = s / b; // div
  s += a; // add
  s -= b; // sub
  s *= a; // mul
  s /= a; // div
  ++s; // add
  --s; // sub
  s *= 2; // mul, a scalar one limb cannot hold, converted to the pair
  s /= 2.0f; // div, a single-limb scalar
  s = s * 0.5f; // mul, a single-limb scalar in a binary operator

  *sink = static_cast<float>(s);
}

// The exact operands of the counting kernel produce a zero lo limb, so a gap is only
// sampled where the arithmetic actually needed the second limb: the range stays empty
// otherwise, which is the sentinel pair rather than an ordered range.
void check_slot_sampled(const cuda::fpmp2_stat_value& slot)
{
  assert(slot.min_exp <= slot.max_exp);
  assert(slot.min_hi_lo_gap <= slot.max_hi_lo_gap
         || (slot.min_hi_lo_gap == cuda::std::numeric_limits<int>::max()
             && slot.max_hi_lo_gap == cuda::std::numeric_limits<int>::min()));
  // The operands are small exact values, so nothing degenerate should appear.
  assert(slot.nan_count == 0ull);
  assert(slot.inf_count == 0ull);
  assert(slot.infnan_count == 0ull);
  assert(slot.zero_count == 0ull);
  assert(slot.denorm_count == 0ull);
  // def accuracy renormalizes, so no pair may have overlapping limbs, let alone inverted ones.
  assert(slot.overlap_count == 0ull);
  assert(slot.invert_count == 0ull);
}

// Atomic accumulation must reach the same total as the wrapped type, return the old
// value the same way, and be counted. One thread per lane adds its own value.
constexpr int atomic_threads = 32;

__global__ void atomic_kernel(base_t* base_total, stat_t* stat_total, float* base_olds, float* stat_olds)
{
  const int lane      = static_cast<int>(threadIdx.x);
  const float summand = 1.0f + static_cast<float>(lane) / 3.0f;

  base_olds[lane] = atomicAdd(base_total, base_t(summand)).hi();
  stat_olds[lane] = atomicAdd(stat_total, stat_t(summand)).hi();
}

// An inexact quotient needs both limbs, so its summary must carry a gap sample. In a
// normalized double-float |lo| <= ulp(hi)/2, so the reported gap - the exponent difference
// with the mantissa width taken out - must be at least zero.
__global__ void gap_kernel(float* sink)
{
  const stat_t third = stat_t(1.0f) / stat_t(3.0f);
  *sink              = third.lo();
}

// Subnormals must be recognized and must not distort the exponent or gap measurements,
// which is why a subnormal limb is measured by its leading bit rather than by its encoded
// exponent field. The product underflows into the subnormal range; the quotient keeps a
// normal hi whose tail cannot stay normal, since a normalized lo sits `digits` binades
// lower. Both are one operation each.
__global__ void denorm_kernel(float* sink)
{
  const stat_t product = stat_t(1e-30f) * stat_t(1e-12f); // about 1e-42, subnormal
  const stat_t tail    = stat_t(1e-35f) / stat_t(3.0f); // hi about 3.3e-36, lo subnormal
  *sink                = product.hi() + tail.lo();
}

// Overlapping limbs, which only the low accuracy level produces: it skips renormalization,
// so a chain of additions leaves pairs whose lo limb reaches up into hi's range. The gap
// range alone would say only how bad the worst pair was, which is why a count goes with it.
__global__ void overlap_kernel(float* sink)
{
  stat_low_t s = stat_low_t(1.0f);
  for (int i = 0; i < 8; ++i)
  {
    s = s + stat_low_t(1.0f / 3.0f);
  }
  *sink = s.hi();
}

// A pair whose hi cancels to exactly zero while lo survives, so the pair is not zero and its
// magnitude is lo's. Reachable through the two-limb constructor at any accuracy level, and
// through arithmetic at the low one. Only five leading bits are lost here, far short of the
// digits / 2 threshold, so measuring such a pair by its hi limb - whose exponent field is
// pinned for a zero - would both misplace the exponent and invent a deep cancellation.
__global__ void zero_hi_kernel(float* sink)
{
  const stat_low_t a = stat_low_t(1.0f, ldexpf(1.0f, -5));
  const stat_low_t b = stat_low_t(1.0f, 0.0f);
  const stat_low_t r = a - b;
  *sink              = r.hi() + r.lo();
}

// Inverted limbs, the worst shape a pair can take: the tail outweighs the head, so reading the
// value through hi answers with the wrong magnitude and the wrong sign. Both limbs are non-zero
// here, unlike in zero_hi_kernel, so the pair is also an overlap and must be counted as both.
// The subtrahend is ordinary, which keeps the count attributable to one operand slot.
__global__ void invert_kernel(float* sink)
{
  const stat_low_t a = stat_low_t(ldexpf(-1.0f, -20), 1.0f);
  const stat_low_t b = stat_low_t(1.0f, 0.0f);
  const stat_low_t r = a - b;
  *sink              = r.hi() + r.lo();
}

// One operation of each classified kind, plus the cases that must not be classified. The
// operand magnitudes are chosen so that float limbs reach the ends of their range.
__global__ void event_kernel(float* sink)
{
  float acc = 0.0f;

  // full cancellation: equal and opposite, so the difference is an exact zero
  acc += (stat_t(1.375f) + stat_t(-1.375f)).hi();
  acc += (stat_t(1.375f) - stat_t(1.375f)).hi();

  // Exactly half of the 48 significand bits cancel, which must not count.
  acc += (stat_t(1.0f) - stat_t(0.99999994f)).hi();

  // Partial cancellation: 25 of 48 significand bits go, and the result is not zero.
  acc += (stat_t(1.0f) - stat_t(1.0f, -0x1p-25f)).hi();

  // a routine 1-bit drop, which must not count as cancellation
  acc += (stat_t(1.0f) - stat_t(0.6f)).hi();
  // nor must an addition that keeps its magnitude
  acc += (stat_t(1.0f) + stat_t(1.0f)).hi();

  // complete underflow: too small for even a subnormal
  acc += (stat_t(1e-30f) * stat_t(1e-30f)).hi();
  acc += (stat_t(1e-30f) / stat_t(1e30f)).hi();

  // overflow, which an fpmp2 pair reports as a NaN rather than an infinity
  acc += static_cast<float>(fpmp_isnan(stat_t(1e30f) * stat_t(1e30f)));
  acc += static_cast<float>(fpmp_isnan(stat_t(3e38f) + stat_t(3e38f)));

  // division by zero is non-finite too, but one operand is zero, so it is not an overflow
  acc += static_cast<float>(fpmp_isfinite(stat_t(1.0f) / stat_t(0.0f)));
  // and a zero operand passing through is not an underflow
  acc += (stat_t(0.0f) * stat_t(3.0f)).hi();

  *sink = acc;
}

// Every kernel here records into per-device state rather than fanning out over data, so a
// single thread is all any of them needs.
inline constexpr auto one_thread = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<1>());

void test_event_counters(cuda::stream_ref stream)
{
  auto sink = cuda::make_device_buffer<float>(stream, cuda::device_ref{0}, 1, cuda::no_init);
  cuda::fpmp2_stat_reset_device_data(stream);

  cuda::launch(stream, one_thread, event_kernel, sink.data());

  // The read waits on the stream, so the kernel above is done and counted.
  const cuda::fpmp2_stat_data d = cuda::fpmp2_stat_read_device_data(stream);

  assert(d.full_cancel_count == 2ull);
  assert(d.partial_cancel_count == 1ull);
  assert(d.underflow_count == 2ull);
  assert(d.overflow_count == 2ull);

  // The classified operations are a subset of the counted ones.
  assert(d.full_cancel_count + d.partial_cancel_count + d.underflow_count + d.overflow_count < d.ops_count);
}

void test_device_record(cuda::stream_ref stream)
{
  const int sentinel_max = cuda::std::numeric_limits<int>::max();
  const int sentinel_min = cuda::std::numeric_limits<int>::min();

  // The parity kernel runs first and also counts, so the record is reset afterwards.
  cuda::launch(stream, one_thread, parity_kernel);
  stream.sync();

  auto sink = cuda::make_device_buffer<float>(stream, cuda::device_ref{0}, 1, cuda::no_init);

  cuda::fpmp2_stat_reset_device_data(stream);

  const cuda::fpmp2_stat_data after_reset = cuda::fpmp2_stat_read_device_data(stream);

  assert(after_reset.ops_count == 0ull);
  assert(after_reset.add_count == 0ull);
  assert(after_reset.sub_count == 0ull);
  assert(after_reset.mul_count == 0ull);
  assert(after_reset.div_count == 0ull);
  assert(after_reset.full_cancel_count == 0ull);
  assert(after_reset.partial_cancel_count == 0ull);
  assert(after_reset.underflow_count == 0ull);
  assert(after_reset.overflow_count == 0ull);
  assert(after_reset.result.overlap_count == 0ull);
  // Armed ranges: empty, so the first sample replaces both ends.
  assert(after_reset.result.min_exp == sentinel_max);
  assert(after_reset.result.max_exp == sentinel_min);
  assert(after_reset.result.min_hi_lo_gap == sentinel_max);
  assert(after_reset.result.max_hi_lo_gap == sentinel_min);

  cuda::launch(stream, one_thread, counting_kernel, sink.data());

  const cuda::fpmp2_stat_data after_run = cuda::fpmp2_stat_read_device_data(stream);

  assert(after_run.add_count == expected_add);
  assert(after_run.sub_count == expected_sub);
  assert(after_run.mul_count == expected_mul);
  assert(after_run.div_count == expected_div);
  assert(after_run.ops_count == expected_ops);
  assert(after_run.ops_count == after_run.add_count + after_run.sub_count + after_run.mul_count + after_run.div_count);
  // Ordinary arithmetic on small exact values is none of the classified events.
  assert(after_run.full_cancel_count == 0ull);
  assert(after_run.partial_cancel_count == 0ull);
  assert(after_run.underflow_count == 0ull);
  assert(after_run.overflow_count == 0ull);

  check_slot_sampled(after_run.arg[0]);
  check_slot_sampled(after_run.arg[1]);
  check_slot_sampled(after_run.result);

  // arg[2] is reserved for a future ternary operation and must stay untouched.
  assert(after_run.arg[2].min_exp == sentinel_max);
  assert(after_run.arg[2].max_exp == sentinel_min);

  // A second reset clears what the run recorded.
  cuda::fpmp2_stat_reset_device_data(stream);
  const cuda::fpmp2_stat_data after_second_reset = cuda::fpmp2_stat_read_device_data(stream);
  assert(after_second_reset.ops_count == 0ull);

  // An inexact result must be summarized with a gap that reflects a normalized pair.
  cuda::launch(stream, one_thread, gap_kernel, sink.data());

  const cuda::fpmp2_stat_data after_gap = cuda::fpmp2_stat_read_device_data(stream);

  assert(after_gap.div_count == 1ull);
  assert(after_gap.result.min_hi_lo_gap <= after_gap.result.max_hi_lo_gap);
  // The gap is measured against a tightly normalized pair, so def accuracy - which
  // renormalizes - must never report an overlap.
  assert(after_gap.result.min_hi_lo_gap >= 0);
  assert(after_gap.result.overlap_count == 0ull);
  // The operands 1 and 3 are exact, so their own lo limbs are zero.
  assert(after_gap.arg[0].zero_lo_count == 1ull);
  assert(after_gap.arg[1].zero_lo_count == 1ull);
  assert(after_gap.result.zero_lo_count == 0ull);
  // Nothing here comes near the bottom of the exponent range.
  assert(after_gap.result.denorm_count == 0ull);

  // Fast math flushes the subnormal results.
  if (!TEST_HAS_CUDA_FAST_MATH)
  { // subnormals: recognized, and measured by their leading bit
    cuda::fpmp2_stat_reset_device_data(stream);
    cuda::launch(stream, one_thread, denorm_kernel, sink.data());

    const cuda::fpmp2_stat_data after_denorm = cuda::fpmp2_stat_read_device_data(stream);

    // The two results are subnormal; all four operands are ordinary values.
    assert(after_denorm.result.denorm_count == 2ull);
    assert(after_denorm.arg[0].denorm_count == 0ull);
    assert(after_denorm.arg[1].denorm_count == 0ull);
    // Underflow must reach the subnormal range rather than flush to zero.
    assert(after_denorm.result.zero_count == 0ull);
    // A subnormal lo would fake an overlap if it were measured by its encoded exponent
    // field, which is pinned at the format minimum: the quotient is normalized, so the gap
    // must come out non-negative all the same.
    assert(after_denorm.result.min_hi_lo_gap >= 0);
    assert(after_denorm.result.overlap_count == 0ull);
    // Subnormal exponents lie below the smallest normal one, which the pinned field could
    // never report.
    assert(after_denorm.result.min_exp < cuda::std::numeric_limits<float>::min_exponent - 1);
  }

  { // low accuracy: overlap must be both bounded and counted
    cuda::fpmp2_stat_reset_device_data(stream);
    cuda::launch(stream, one_thread, overlap_kernel, sink.data());

    const cuda::fpmp2_stat_data after_overlap = cuda::fpmp2_stat_read_device_data(stream);

    assert(after_overlap.add_count == 8ull);
    assert(after_overlap.result.min_hi_lo_gap < 0);
    // The point of the counter: without it a negative minimum could stand for a single value.
    assert(after_overlap.result.overlap_count > 0ull);
    assert(after_overlap.result.overlap_count <= after_overlap.ops_count);
  }

  { // a pair led by lo, its hi being zero: measured by lo, and not a deep cancellation
    cuda::fpmp2_stat_reset_device_data(stream);
    cuda::launch(stream, one_thread, zero_hi_kernel, sink.data());

    const cuda::fpmp2_stat_data after_zero_hi = cuda::fpmp2_stat_read_device_data(stream);

    assert(after_zero_hi.sub_count == 1ull);
    // The pair is 2^-5 with nothing in hi, so both ends of the range must report that and
    // not the pinned exponent field of the zero limb.
    assert(after_zero_hi.result.min_exp == -5);
    assert(after_zero_hi.result.max_exp == -5);
    assert(after_zero_hi.result.zero_count == 0ull);
    // Five bits short of the operands against a threshold of digits / 2.
    assert(after_zero_hi.partial_cancel_count == 0ull);
    assert(after_zero_hi.full_cancel_count == 0ull);
    // No gap to report with one limb zero, so the range stays armed and empty.
    assert(after_zero_hi.result.overlap_count == 0ull);
    assert(after_zero_hi.result.min_hi_lo_gap > after_zero_hi.result.max_hi_lo_gap);
    // The one counter that does name this shape: lo outweighs a hi of zero.
    assert(after_zero_hi.result.invert_count == 1ull);
  }

  { // inverted limbs: counted as both an inversion and an overlap
    cuda::fpmp2_stat_reset_device_data(stream);
    cuda::launch(stream, one_thread, invert_kernel, sink.data());

    const cuda::fpmp2_stat_data after_invert = cuda::fpmp2_stat_read_device_data(stream);

    assert(after_invert.sub_count == 1ull);
    // The first operand is the inverted one, hi = -2^-20 against lo = 1.
    assert(after_invert.arg[0].invert_count == 1ull);
    // Inverting puts lo at or above hi, which is a gap of at most -digits, so an inverted
    // pair is always an overlap too.
    assert(after_invert.arg[0].overlap_count == 1ull);
    assert(after_invert.arg[0].min_hi_lo_gap <= -cuda::std::numeric_limits<float>::digits);
    // The ordinary subtrahend must not be counted, and the pair is measured by lo.
    assert(after_invert.arg[1].invert_count == 0ull);
    assert(after_invert.arg[0].max_exp == 0);
  }

  { // atomics: same total as the wrapped type, and counted
    // Unified memory, so the totals are seeded and checked on the host without a copy. The
    // legacy resource is the one spelling that works on every supported toolkit.
    cuda::mr::synchronous_resource_adapter<cuda::mr::legacy_managed_memory_resource> managed{
      cuda::mr::legacy_managed_memory_resource{}};

    auto base_total    = cuda::make_buffer<base_t>(stream, managed, 1, cuda::no_init);
    auto stat_total    = cuda::make_buffer<stat_t>(stream, managed, 1, cuda::no_init);
    auto base_olds     = cuda::make_buffer<float>(stream, managed, atomic_threads, cuda::no_init);
    auto stat_olds     = cuda::make_buffer<float>(stream, managed, atomic_threads, cuda::no_init);
    *base_total.data() = base_t(0.0f);
    *stat_total.data() = stat_t(0.0f);

    cuda::fpmp2_stat_reset_device_data(stream);
    cuda::launch(
      stream,
      cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<atomic_threads>()),
      atomic_kernel,
      base_total.data(),
      stat_total.data(),
      base_olds.data(),
      stat_olds.data());
    // The managed totals are read here on the host, so the kernel has to be waited for
    // before the record is, rather than through it.
    stream.sync();

    assert(base_total.data()->hi() == stat_total.data()->hi());
    assert(base_total.data()->lo() == stat_total.data()->lo());

    const cuda::fpmp2_stat_data after_atomics = cuda::fpmp2_stat_read_device_data(stream);
    assert(after_atomics.add_count == static_cast<unsigned long long int>(atomic_threads));
    assert(after_atomics.ops_count == static_cast<unsigned long long int>(atomic_threads));
  }
}

#endif // _CCCL_CUDA_COMPILATION()

int main(int, char**)
{
  test_parity();
#if _CCCL_CUDA_COMPILATION()
  // force_include.h makes this main __host__ __device__ and runs it twice: on the host,
  // then inside a kernel. Only the host run can launch kernels and reach the host API that
  // resets and reads the record, so NV_IS_HOST selects the driver of the test, not the code
  // under test -- the instrumented arithmetic itself runs on the GPU.
  //
  // The record is per-device state that the reset and the read place through a stream, so
  // the test owns one and launches everything on it.
  //
  // The kernels write to a device buffer from the default device memory pool, which requires
  // stream-ordered memory pools. Those are not supported on all devices, so the record is not
  // checked without them.
  NV_IF_TARGET(NV_IS_HOST, (if (cuda::device_attributes::memory_pools_supported(cuda::device_ref{0})) {
                 const cuda::stream stream{cuda::device_ref{0}};
                 test_device_record(stream);
                 test_event_counters(stream);
               }))
#endif // _CCCL_CUDA_COMPILATION()
  return 0;
}
