//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef SUPPORT_FPMP_SAMPLING_H
#define SUPPORT_FPMP_SAMPLING_H

// The accuracy sweep of the fpmp math functions, shared by the accuracy sweep tests
// (test/libcudacxx/cuda/fp/units/fpmp/accuracy_sweep_<family>.pass.cpp) and the fpmp
// benchmarks (libcudacxx/benchmarks/bench/fp/fpmp), on top of the catalogue in ops.h:
//
//   - the type and level tags of a cell (fp32mp2 / fp64mp2 x low / mid / high) and pair_t,
//   - the generator of random normalized pairs (a float pair's head and tail span at most
//     53 bits, a double pair's at most 111, so the pair is exactly a double or a binary128
//     and the reference sees the same argument; a double pair measured against double is its
//     head alone, for the same reason), and a census of the signs it draws,
//   - the reference type of a cell, ref_t<Op, T>: double for a float pair, 2^-5 finer than
//     its u^2; for a double pair binary128 where the sweep has it (FPMP_SWEEP_FP128_REFERENCE,
//     the functions of ref_math.h) and the library computes the function in extended
//     precision (fp64mp2_extended in ops.h), 2^-7 finer than its u^2; double otherwise, which
//     sees the gross errors of a double pair and nothing finer, and is the right yardstick for
//     an fp64mp2 function the library computes in double at the rounded argument,
//   - eval / eval_ref, which apply an operation to a pair or to the reference type,
//   - sweep<Op, T>(): 2^FPMP_SWEEP_LOG2_SAMPLES random pairs per cell on the GPU, the maximum
//     relative error against the reference, the number of invalid results (not finite where
//     the reference is, or not zero where the reference is zero) and the arguments of the
//     worst sample, head and tail,
//   - the verdict helpers: the error in units of the pair's u^2 (2^-48 for a float pair,
//     2^-106 for a double pair) and the gross-error thresholds of the cccl-fpdev ts/fpmp
//     suite (PASS / WARN / FAIL).
//
// The sweep is deterministic: sample i always draws the same pairs, on any GPU. Only the
// reference may differ by an ulp between CUDA versions and architectures, a few hundredths
// of a u^2.
//
// Knobs (compile-time, override with -D):
//   FPMP_SWEEP_LOG2_SAMPLES        samples per cell (default 20; at least 8). Fewer samples
//                                  are a prefix of the full sweep, so a maximum over 2^18
//                                  samples never exceeds the one over 2^20.
//   FPMP_SWEEP_FP128_REFERENCE     1: measure the double pairs against binary128, 0: against
//                                  double. Default 1 where the device runs binary128, which is
//                                  the library's own _CCCL_FPMP_FP128_DEVICE_OPS: every targeted
//                                  architecture is compute capability 10.0 or later (CUDA 13 has
//                                  __float128 and the __nv_fp128_* math functions there), or
//                                  -D_CCCL_FPMP_FP128_DEVICE_OPS=1 says so for a toolchain that
//                                  provides binary128 earlier; and where the host compiler has
//                                  a spelling of the type that CUDA's header accepts, which
//                                  Clang and GCC before 13.1 do not on aarch64 (see
//                                  ref_math.h). Else 0.
//   FPMP_SWEEP_LOG2_SAMPLES_FP128  samples per double-pair cell with that reference (default
//                                  16, never more than FPMP_SWEEP_LOG2_SAMPLES): binary128 is
//                                  emulated, and erfc costs thousands of its divisions.
//
// The host side uses the CUDA runtime API only (no Thrust): the libcu++ tests do not link
// Thrust. Kernels are launched from the host, so a test including this header is
// `UNSUPPORTED: nvrtc`.

#include <cuda/fpmp>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#include <cstdio>

#include "ops.h"
#include "ref_math.h"

#ifndef FPMP_SWEEP_LOG2_SAMPLES
#  define FPMP_SWEEP_LOG2_SAMPLES 20
#endif
#ifndef FPMP_SWEEP_LOG2_SAMPLES_FP128
#  define FPMP_SWEEP_LOG2_SAMPLES_FP128 16
#endif

namespace fpmp_test
{
using cuda::std::size_t;
using cuda::std::uint32_t;
using cuda::std::uint64_t;

// GCC before 11 reports "'visibility' attribute ignored" for a template kernel and for the host
// stubs nvcc generates for it, which the tests' -Werror turns into an error (the lit config
// silences it for nvcc 12.0 only, and no other libcu++ test has a kernel with the attribute)
#if _CCCL_COMPILER(GCC, <, 11)
#  define FPMP_SWEEP_KERNEL __global__
#else
#  define FPMP_SWEEP_KERNEL _CCCL_KERNEL_ATTRIBUTES
#endif

// a sweep is 2^8 to 2^30 samples: blocks of 256 threads, and a sample index that fits an int
inline constexpr int sweep_log2_samples_min = 8;
inline constexpr int sweep_log2_samples_max = 30;

inline constexpr int sweep_log2_samples = FPMP_SWEEP_LOG2_SAMPLES;
static_assert(sweep_log2_samples >= sweep_log2_samples_min, "the sweep runs blocks of 256 threads");
static_assert(sweep_log2_samples <= sweep_log2_samples_max, "the sample index of the sweep is an int");

// whether the device runs binary128 (the library's own switch); the sweep's reference is
// binary128 only where the host compiler can also spell the type, see ref_math.h
inline constexpr bool fp128_device = _CCCL_FPMP_FP128_DEVICE_OPS == 1;

#if FPMP_SWEEP_FP128_REFERENCE
inline constexpr bool fp128_reference = true;
inline constexpr int sweep_log2_samples_fp128 =
  FPMP_SWEEP_LOG2_SAMPLES_FP128 < FPMP_SWEEP_LOG2_SAMPLES ? FPMP_SWEEP_LOG2_SAMPLES_FP128 : FPMP_SWEEP_LOG2_SAMPLES;
static_assert(sweep_log2_samples_fp128 >= sweep_log2_samples_min, "the sweep runs blocks of 256 threads");
#else
inline constexpr bool fp128_reference         = false;
inline constexpr int sweep_log2_samples_fp128 = sweep_log2_samples; // the double pairs take the full sweep
#endif

// ---- the cell: limb type and accuracy level ----------------------------------------------
struct type_fp32mp2
{
  using limb                        = float;
  static constexpr const char* name = "fp32mp2";
};
struct type_fp64mp2
{
  using limb                        = double;
  static constexpr const char* name = "fp64mp2";
};

struct acc_low
{
  static constexpr cuda::fpmp2_accuracy value = cuda::fpmp2_accuracy::low;
  static constexpr const char* name           = "low";
};
struct acc_mid
{
  static constexpr cuda::fpmp2_accuracy value = cuda::fpmp2_accuracy::mid;
  static constexpr const char* name           = "mid";
};
struct acc_high
{
  static constexpr cuda::fpmp2_accuracy value = cuda::fpmp2_accuracy::high;
  static constexpr const char* name           = "high";
};

template <class Type, class Acc>
using pair_t = cuda::fpmp2<typename Type::limb, Acc::value>;

using fp_types = type_list<type_fp32mp2, type_fp64mp2>;
using fp_accs  = type_list<acc_low, acc_mid, acc_high>;

// ---- limb helpers -------------------------------------------------------------------------
// the benchmark's chain also runs on the reference scalar (double), which is its own limb
template <class T>
inline constexpr bool is_pair = !cuda::std::is_floating_point_v<T>;

template <class T>
struct limb_of
{
  using type _CCCL_NODEBUG = cuda::std::remove_cvref_t<decltype(cuda::std::declval<T>().hi())>;
};
template <>
struct limb_of<float>
{
  using type _CCCL_NODEBUG = float;
};
template <>
struct limb_of<double>
{
  using type _CCCL_NODEBUG = double;
};
template <class T>
using limb_t = typename limb_of<T>::type;

template <class T>
inline constexpr bool has_float_limbs = cuda::std::is_same_v<limb_t<T>, float>;

// ---- the reference of a cell --------------------------------------------------------------
// ref_t<Op, T>: double for a float pair; binary128 for a double pair where the sweep has it
// (FPMP_SWEEP_FP128_REFERENCE, on by default where the device runs binary128 and the host
// compiler can spell it) and the library computes the operation in extended precision
// (fp64mp2_extended<Op>); double otherwise. An fp64mp2 function the library computes in
// double, at the pair rounded to a double, is checked against the double library at that same
// argument: against binary128 its error near a zero of the function would be the argument's
// rounding, unbounded and not the function's. For the same reason a double pair measured
// against double is sampled as its head alone (random_argument below). A cell's error in u^2
// means something (u2_meaningful) when its reference resolves its u^2: always for a float
// pair, for a double pair against binary128. The binary128 cells sample less.
#if FPMP_SWEEP_FP128_REFERENCE
template <class Op, class T>
using ref_t = cuda::std::conditional_t<has_float_limbs<T> || !fp64mp2_extended<Op>, double, ref::quad>;
#else
template <class Op, class T>
using ref_t = double;
#endif
template <class Op, class T>
inline constexpr bool reference_binary128 = !cuda::std::is_same_v<ref_t<Op, T>, double>;
template <class Op, class T>
inline constexpr bool u2_meaningful = has_float_limbs<T> || reference_binary128<Op, T>;
template <class Op, class T>
inline constexpr int sweep_log2_samples_of = reference_binary128<Op, T> ? sweep_log2_samples_fp128 : sweep_log2_samples;

// an fp64mp2 cell on the library's binary128 path is gated softly: its baseline is emulated
// binary128 (half a u^2), which a dedicated pair kernel that replaces the path is faster than
// and not meant to reach; a cell that got worse than that baseline is reported, not failed,
// until the function moves into the pair list of ops.h and gets a baseline of its own. Its
// floor until then is the WARN level of accuracy_warn_rel below: the tests fail it there.
template <class Op, class T>
inline constexpr bool soft_gate = !has_float_limbs<T> && fp64mp2_path_of<Op> == fp64mp2_path::binary128;

// the implementation the cell measures, for the tables and the test output
template <class Op, class T>
[[nodiscard]] _CCCL_HOST_API constexpr const char* path_name_of()
{
  return path_name<Op, has_float_limbs<T>>();
}

// u^2 of a pair, its own half-ulp squared: 2^-48 for a float pair (the unit of the fpmp
// error-bounds page), 2^-106 for a double pair
template <class T>
inline constexpr double u2_unit = has_float_limbs<T> ? 0x1p-48 : 0x1p-106;

// ---- the gross-error thresholds of the cccl-fpdev ts/fpmp suite --------------------------
// On the maximum relative error: above `warn` the pair lost a noticeable part of its extended
// precision, above `fail` all of it. The suite's fp64mp2 WARN level, 1e-28, needs the
// binary128 reference: against a double, whose own error is about 1e-16, every cell would be
// a WARN, so fp64mp2 then has no WARN level and PASSes or FAILs.
template <class Op, class T>
inline constexpr double accuracy_fail_rel = has_float_limbs<T> ? 1e-7 : 1e-15;
template <class Op, class T>
inline constexpr double accuracy_warn_rel =
  has_float_limbs<T> ? 1e-13 : (reference_binary128<Op, T> ? 1e-28 : accuracy_fail_rel<Op, T>);

// the pair as the value it stands for, on the reference type: exact for a float pair as a
// double and for a double pair as a binary128; the head of a double pair as a double
template <class R, class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE R wide(const T& x)
{
  return static_cast<R>(x.hi()) + static_cast<R>(x.lo());
}

// ---- random normalized pairs -------------------------------------------------------------
// 32 random bits: a step of a linear congruential generator, with its state mixed on the way
// out (the lowbias32 finalizer). The raw state is not random bit by bit: its lowest bit simply
// alternates, so that two operands whose signs came from it always had opposite signs and the
// tail of a signed double pair always opposed its head, and bit k repeats every 2^(k + 1)
// samples.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE uint32_t rnd32(uint32_t& s)
{
  s          = (s * 1664525u) + 1013904223u;
  uint32_t x = s;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}
// the generator state of sample i: the whole sweep follows from the index
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE uint32_t sample_seed(int i)
{
  return 12345u + (7919u * static_cast<uint32_t>(i));
}
// a float with its exponent in [emin, emax] and a random mantissa; the sign from a bit
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE float rnd_float(uint32_t& s, int emin, int emax, bool with_sign)
{
  const uint32_t r    = rnd32(s);
  const int e         = emin + static_cast<int>((r >> 23) % static_cast<uint32_t>(emax - emin + 1));
  const uint32_t sign = with_sign ? (r & 0x80000000u) : 0u;
  return cuda::std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | (r & 0x7FFFFFu));
}
// a random tail of a float pair: 25 to 29 binades under the head, random sign and mantissa;
// zero when it would be subnormal. Head and tail then span at most 53 bits, so that the pair
// is exactly a double and the reference sees the same argument: one more binade would make
// the reference round the argument, which near a zero of sin or a pole of erfinv shows up as
// a huge relative error that is the reference's, not the function's.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE float rnd_tail(uint32_t& s, int e_head, int below)
{
  const uint32_t r = rnd32(s);
  const int e      = e_head - below - static_cast<int>(r % 5u);
  if (e + 127 < 1 || e + 127 > 254)
  {
    return 0.0f;
  }
  return cuda::std::bit_cast<float>(
    (r & 0x80000000u) | (static_cast<uint32_t>(e + 127) << 23) | ((r >> 3) & 0x7FFFFFu));
}
// a random tail of a double pair: 54 to 58 binades under the head, a random sign and 52
// random mantissa bits (a tail with fewer bits would make the pair sums exact and read as a
// perfect add). Head and tail then span at most 111 bits, so that the pair is exactly a
// binary128, as above.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE double rnd_tail_double(uint32_t& s, int e_head, int below)
{
  const uint32_t r0 = rnd32(s);
  const uint32_t r1 = rnd32(s);
  const int e       = e_head - below - static_cast<int>(r0 % 5u);
  if (e + 1023 < 1 || e + 1023 > 2046)
  {
    return 0.0;
  }
  const uint64_t mantissa = (static_cast<uint64_t>(r0 >> 3) << 23) | static_cast<uint64_t>(r1 >> 9); // 29 + 23 bits
  return cuda::std::bit_cast<double>(
    (static_cast<uint64_t>(r1 & 1u) << 63) | (static_cast<uint64_t>(e + 1023) << 52) | mantissa);
}
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE double rnd_value(uint32_t& s, const input_range& r)
{
  const double u = static_cast<double>(rnd32(s) >> 8) * 0x1p-24; // 24 random bits in [0, 1)
  // the linear case as the fused multiply-add nvcc contracts it into by default, written out so
  // that a build without contraction (-fmad=false) draws the same samples
  double v = r.log_scale ? r.lo * exp2(u * log2(r.hi / r.lo)) : ::fma(u, r.hi - r.lo, r.lo);
  if (r.with_sign && (rnd32(s) & 1u))
  {
    v = -v;
  }
  return v;
}
template <class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T random_pair(uint32_t& s, const input_range& r)
{
  using L        = limb_t<T>;
  const double v = rnd_value(s, r);
  if constexpr (cuda::std::is_same_v<L, float>)
  {
    const float hi = static_cast<float>(v);
    const int e    = static_cast<int>((cuda::std::bit_cast<uint32_t>(hi) >> 23) & 0xFFu) - 127;
    return T(hi, rnd_tail(s, e, 25));
  }
  else
  {
    // fill the mantissa bits a float cannot give with more random bits
    const uint64_t extra = static_cast<uint64_t>(rnd32(s)) & ((uint64_t{1} << 29) - 1);
    const double hi      = cuda::std::bit_cast<double>(cuda::std::bit_cast<uint64_t>(v) | extra);
    const int e          = static_cast<int>((cuda::std::bit_cast<uint64_t>(hi) >> 52) & 0x7FFu) - 1023;
    return T(hi, rnd_tail_double(s, e, 54));
  }
}

// The argument of a cell. A double pair measured against double is its head alone, exactly a
// double: the reference then sees the same argument, as it does for a float pair and for a
// double pair against binary128. With a tail the reference would round the argument, and a
// pair algorithm that uses the tail would differ from it by the function's condition number
// times 2^-53: 4e-15 for exp at 64, 1e-7 for sin and cos next to a zero at 1e4, an error that
// is the reference's. The generator draws the tail all the same, so that the heads are the
// ones of the binary128 sweep.
template <class Op, class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T random_argument(uint32_t& s, const input_range& r)
{
  const T x = random_pair<T>(s, r);
  if constexpr (has_float_limbs<T> || reference_binary128<Op, T>)
  {
    return x;
  }
  else
  {
    return T(x.hi(), 0.0);
  }
}

// ---- the operation, by arity ---------------------------------------------------------------
// the reference expression of the catalogue on the reference type R
template <class Op, class R>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE R eval_ref(R a, R b, R c)
{
  if constexpr (Op::arity == 1)
  {
    return Op::reference(a);
  }
  else if constexpr (Op::arity == 2)
  {
    return Op::reference(a, b);
  }
  else
  {
    return Op::reference(a, b, c);
  }
}
// on a pair the pair expression, on the reference scalar the reference expression
template <class Op, class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T eval(const T& a, const T& b, const T& c)
{
  if constexpr (!is_pair<T>)
  {
    return eval_ref<Op, T>(a, b, c);
  }
  else if constexpr (Op::arity == 1)
  {
    return Op::apply(a);
  }
  else if constexpr (Op::arity == 2)
  {
    return Op::apply(a, b);
  }
  else
  {
    return Op::apply(a, b, c);
  }
}

// ---- the sweep -----------------------------------------------------------------------------
// the record of one sample, see sweep_result::worst
template <class T, class R>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
record_sample(double* worst, const T& a, const T& b, const T& c, const R& result, const R& reference)
{
  // the limbs widen to double without a cast: one would be double to double for a double pair
  worst[0] = a.hi();
  worst[1] = b.hi();
  worst[2] = c.hi();
  worst[3] = static_cast<double>(result);
  worst[4] = static_cast<double>(reference);
  worst[5] = a.lo();
  worst[6] = b.lo();
  worst[7] = c.lo();
}

// acc[0]: the maximum relative error against the reference, as the bits of a non-negative
// double (which order like integers, so atomicMax works); acc[1]: the invalid samples, which
// have no relative error to take and are wrong as they stand: a result that is not finite
// where the reference is, or not zero where the reference is zero (a floor(0.3) that returns
// 1); acc[2]: the claim of the second pass. That pass, with `worst` set, records the arguments
// of one sample: an invalid one if the first pass counted any, else one that reached the
// maximum. The first thread to claim the record writes it, so that it is one sample even when
// several qualify.
template <class Op, class T>
FPMP_SWEEP_KERNEL void sweep_kernel(unsigned long long* acc, int n, double* worst)
{
  using R     = ref_t<Op, T>;
  const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (i >= n)
  {
    return;
  }
  uint32_t s        = sample_seed(i);
  const T a         = random_argument<Op, T>(s, Op::in0());
  const T b         = random_argument<Op, T>(s, Op::in1());
  const T c         = random_argument<Op, T>(s, Op::in2());
  const T r         = eval<Op, T>(a, b, c);
  const R reference = eval_ref<Op, R>(wide<R>(a), wide<R>(b), wide<R>(c));
  const R result    = wide<R>(r);
  if (!ref::is_finite(reference))
  {
    return;
  }
  if (!ref::is_finite(result) || (reference == 0 && result != 0))
  {
    if (worst == nullptr)
    {
      atomicAdd(acc + 1, 1ull);
    }
    else if (atomicCAS(acc + 2, 0ull, 1ull) == 0ull)
    {
      record_sample(worst, a, b, c, result, reference);
    }
    return;
  }
  if (reference == 0)
  {
    return; // zero for zero: correct, and no relative error to take
  }
  const R rel_wide = ref::fabs(result - reference) / ref::fabs(reference);
  const double rel = static_cast<double>(rel_wide);
  if (worst == nullptr)
  {
    atomicMax(acc, static_cast<unsigned long long>(__double_as_longlong(rel)));
  }
  // the second pass writes neither acc[0] nor acc[1], so both are final here
  else if (acc[1] == 0 && static_cast<unsigned long long>(__double_as_longlong(rel)) == acc[0]
           && atomicCAS(acc + 2, 0ull, 1ull) == 0ull)
  {
    record_sample(worst, a, b, c, result, reference);
  }
}

struct sweep_result
{
  double rel = 0.0; // the maximum relative error
  // results that are not finite where the reference is, or not zero where the reference is zero
  unsigned long long invalid = 0;
  // a worst sample, an invalid one if there is any: the heads of a, b and c, the result and
  // the reference as doubles, then the tails of a, b and c. Head and tail are the argument
  // exactly; one double is not, for a double pair.
  double worst[8]   = {};
  cudaError_t error = cudaSuccess; // the first CUDA error, if any
};

namespace detail
{
// records the first error; true while everything went well
[[nodiscard]] _CCCL_HOST_API inline bool cuda_ok(cudaError_t e, sweep_result& r)
{
  if (e != cudaSuccess && r.error == cudaSuccess)
  {
    r.error = e;
  }
  return e == cudaSuccess;
}
} // namespace detail

// the sweep of one cell on the current device: 2^log2_samples random pairs
template <class Op, class T>
[[nodiscard]] _CCCL_HOST_API sweep_result sweep(int log2_samples = sweep_log2_samples_of<Op, T>)
{
  sweep_result r;
  if (log2_samples < sweep_log2_samples_min || log2_samples > sweep_log2_samples_max)
  {
    r.error = cudaErrorInvalidValue;
    return r;
  }
  const int n               = 1 << log2_samples;
  unsigned long long acc[3] = {};
  unsigned long long* d_acc = nullptr;
  double* d_worst           = nullptr;
  if (detail::cuda_ok(cudaMalloc(&d_acc, sizeof(acc)), r) && detail::cuda_ok(cudaMalloc(&d_worst, sizeof(r.worst)), r)
      && detail::cuda_ok(cudaMemset(d_acc, 0, sizeof(acc)), r)
      && detail::cuda_ok(cudaMemset(d_worst, 0, sizeof(r.worst)), r))
  {
    sweep_kernel<Op, T><<<n / 256, 256>>>(d_acc, n, nullptr);
    if (detail::cuda_ok(cudaGetLastError(), r))
    {
      sweep_kernel<Op, T><<<n / 256, 256>>>(d_acc, n, d_worst);
    }
    if (detail::cuda_ok(cudaGetLastError(), r) && detail::cuda_ok(cudaDeviceSynchronize(), r)
        && detail::cuda_ok(cudaMemcpy(acc, d_acc, sizeof(acc), cudaMemcpyDeviceToHost), r)
        && detail::cuda_ok(cudaMemcpy(r.worst, d_worst, sizeof(r.worst), cudaMemcpyDeviceToHost), r))
    {
      r.rel     = cuda::std::bit_cast<double>(static_cast<long long>(acc[0]));
      r.invalid = acc[1];
    }
  }
  static_cast<void>(cudaFree(d_acc));
  static_cast<void>(cudaFree(d_worst));
  return r;
}

// The arguments of the worst sample as text, ';'-separated, in C99 hexadecimal format. A float
// pair is the one double it is exactly; a double pair is head and tail, `0x1.8p+0+0x1p-60`,
// which no double holds together, so that the sample can be evaluated again.
template <class Op, class T>
_CCCL_HOST_API void format_worst_args(const sweep_result& r, char* buf, cuda::std::size_t size)
{
  if (size == 0)
  {
    return;
  }
  buf[0]               = '\0';
  cuda::std::size_t at = 0;
  for (int k = 0; k < Op::arity && at + 1 < size; ++k)
  {
    const char* sep = k == 0 ? "" : "; ";
    int written     = 0;
    if constexpr (has_float_limbs<T>)
    {
      written = std::snprintf(buf + at, size - at, "%s%a", sep, r.worst[k] + r.worst[5 + k]);
    }
    else
    {
      written = std::snprintf(buf + at, size - at, "%s%a%+a", sep, r.worst[k], r.worst[5 + k]);
    }
    if (written < 0)
    {
      return;
    }
    at += static_cast<cuda::std::size_t>(written);
  }
}

// ---- a census of the generator ----------------------------------------------------------------
// The signs it draws for two operands of a signed range: counts[0..3] by the signs of the two
// heads, counts[4..7] by the signs of head and tail of the first operand. Every combination has
// to come up about as often as the others; a generator that takes signs from correlated bits
// leaves some of them out, and with them a quadrant of atan2 or the pairs whose tail has the
// sign of the head.
template <class T>
FPMP_SWEEP_KERNEL void sign_census_kernel(unsigned long long* counts, int n)
{
  const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  if (i >= n)
  {
    return;
  }
  uint32_t s              = sample_seed(i);
  const input_range range = logr(1e-8, 1e8, true);
  const T a               = random_pair<T>(s, range);
  const T b               = random_pair<T>(s, range);
  atomicAdd(counts + (a.hi() < 0 ? 2 : 0) + (b.hi() < 0 ? 1 : 0), 1ull);
  atomicAdd(counts + 4 + (a.hi() < 0 ? 2 : 0) + (a.lo() < 0 ? 1 : 0), 1ull);
}

struct sign_census
{
  cudaError_t error = cudaSuccess; // the first CUDA error, if any: then nothing was counted
  bool balanced     = false; // each of the eight combinations within a tenth of a quarter of the samples
};

// the census of the signs of 2^log2_samples sample pairs on the current device
template <class T>
[[nodiscard]] _CCCL_HOST_API sign_census census_signs(int log2_samples = 16)
{
  sign_census census;
  if (log2_samples < sweep_log2_samples_min || log2_samples > sweep_log2_samples_max)
  {
    census.error = cudaErrorInvalidValue;
    return census;
  }
  const int n                  = 1 << log2_samples;
  unsigned long long counts[8] = {};
  unsigned long long* d_counts = nullptr;
  census.error                 = cudaMalloc(&d_counts, sizeof(counts));
  if (census.error == cudaSuccess)
  {
    census.error = cudaMemset(d_counts, 0, sizeof(counts));
  }
  if (census.error == cudaSuccess)
  {
    sign_census_kernel<T><<<n / 256, 256>>>(d_counts, n);
    census.error = cudaGetLastError();
  }
  if (census.error == cudaSuccess)
  {
    census.error = cudaDeviceSynchronize();
  }
  if (census.error == cudaSuccess)
  {
    census.error = cudaMemcpy(counts, d_counts, sizeof(counts), cudaMemcpyDeviceToHost);
  }
  static_cast<void>(cudaFree(d_counts));
  if (census.error != cudaSuccess)
  {
    return census;
  }
  const double quarter = static_cast<double>(n) / 4;
  census.balanced      = true;
  for (const unsigned long long count : counts)
  {
    const double c  = static_cast<double>(count);
    census.balanced = census.balanced && c > 0.9 * quarter && c < 1.1 * quarter;
  }
  return census;
}

// ---- verdicts -------------------------------------------------------------------------------
// the error in units of the pair's u^2; meaningful where u2_meaningful<Op, T>
template <class T>
[[nodiscard]] _CCCL_HOST_API double to_u2(double rel)
{
  return rel / u2_unit<T>;
}

enum class verdict
{
  pass,
  warn,
  fail
};

// the rough verdict of the ts/fpmp suite: the maximum relative error against the thresholds
// of the cell, and no invalid result (not finite where the reference is, or not zero where the
// reference is zero)
template <class Op, class T>
[[nodiscard]] _CCCL_HOST_API verdict gross_verdict(const sweep_result& r)
{
  if (r.invalid > 0 || r.rel > accuracy_fail_rel<Op, T>)
  {
    return verdict::fail;
  }
  return r.rel > accuracy_warn_rel<Op, T> ? verdict::warn : verdict::pass;
}

[[nodiscard]] _CCCL_HOST_API inline const char* verdict_name(verdict v)
{
  return v == verdict::fail ? "FAIL" : v == verdict::warn ? "WARN" : "PASS";
}
} // namespace fpmp_test

#endif // SUPPORT_FPMP_SAMPLING_H
