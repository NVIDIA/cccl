//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#pragma once

// Shared machinery of the fpmp benchmarks (bench/fp/fpmp/*.cu): one row per
// (Func, Type, Accuracy) in the CSV output, with
//
//   throughput : 2048 x 256 threads, each a chain of 1024 dependent evaluations;
//                reported as evaluations per clock per SM (ev/clk/SM) next to
//                nvbench's elements per second
//   latency    : one thread, a chain of 4096 dependent evaluations; clocks per
//                evaluation (clk/ev)
//   u2, Path, Check, Worst at : the accuracy sweep of libcudacxx/test/support/fpmp/sampling.h,
//                the same random pairs per cell that the accuracy tests
//                (test/libcudacxx/cuda/fp/units/fpmp/accuracy_sweep_*.pass.cpp) gate on;
//                here as a summary, so that a table carries accuracy next to speed
//   Regs       : registers of the chain kernel (cudaFuncGetAttributes)
//
// The functions, their reference expressions, accuracy ranges and performance
// inputs come from the shared catalogue libcudacxx/test/support/fpmp/ops.h; a family
// file only registers its list with FPB_REGISTER.
//
// The SASS instruction count of one evaluation is not a run-time quantity: a
// noinline "bare" function per cell is compiled into the executable, so that
// nvdisasm lists it as a labelled block of its own, and
// libcudacxx/benchmarks/fp/fp_table.py joins the count into the CSV.

#include <thrust/device_vector.h>

#include <cuda/fpmp>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#include <cstdio>
#include <string>

#include "fpmp/sampling.h"
#include "nvbench_helper.cuh"

namespace fpb
{
using cuda::std::size_t;
using cuda::std::uint32_t;
using cuda::std::uint64_t;
using fpmp_test::is_pair;
using fpmp_test::limb_t;
using fpmp_test::pair_t;

// ---- axes --------------------------------------------------------------------------------
// the shared type lists as nvbench type lists
template <class List>
struct as_nvbench;
template <class... Ts>
struct as_nvbench<fpmp_test::type_list<Ts...>>
{
  using type _CCCL_NODEBUG = nvbench::type_list<Ts...>;
};
template <class List>
using as_nvbench_t = typename as_nvbench<List>::type;

using fp_types = as_nvbench_t<fpmp_test::fp_types>;
using fp_accs  = as_nvbench_t<fpmp_test::fp_accs>;

// the reference precision: the scalar a pair type stands in for. The ref_* benchmarks time the
// double expression of the declaration on it, for the gain columns of the table. fp32mp2 is
// compared with double; fp64mp2 waits for a binary128 type on the device.
struct type_fp64
{
  using value = double;
};
template <class Type>
using ref_t     = typename Type::value;
using ref_types = nvbench::type_list<type_fp64>;

// ---- the dependency chain of the timing kernels -------------------------------------------
// Consecutive evaluations are made dependent by folding one bit of each limb of the result
// into every operand, which moves each limb by at most one ulp (the trick of the cccl-fpdev
// suite, applied to all operands rather than the first). Both limbs take part: with the high
// limb alone the low limb's arithmetic of the `low` level, whose high limb does not depend on
// it, is dead code.
template <class T>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void chain_bits(const T& r, T& a)
{
  using L = limb_t<T>;
  using U = cuda::std::conditional_t<sizeof(L) == 4, uint32_t, uint64_t>;
  if constexpr (is_pair<T>)
  {
    const U hi = cuda::std::bit_cast<U>(a.hi()) ^ (cuda::std::bit_cast<U>(r.hi()) & U{1});
    const U lo = cuda::std::bit_cast<U>(a.lo()) ^ (cuda::std::bit_cast<U>(r.lo()) & U{1});
    a          = T(cuda::std::bit_cast<L>(hi), cuda::std::bit_cast<L>(lo));
  }
  else
  {
    a = cuda::std::bit_cast<L>(cuda::std::bit_cast<U>(a) ^ (cuda::std::bit_cast<U>(r) & U{1}));
  }
}

// the second and third operands take the bit in the high limb only: everything that depends on
// them is loop-variant then, at one op instead of two (their low limb does no work on its own
// in these functions, so nothing is left for the compiler to hoist)
template <class T>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void chain_bit_hi(const T& r, T& x)
{
  if constexpr (is_pair<T>)
  {
    using L = limb_t<T>;
    using U = cuda::std::conditional_t<sizeof(L) == 4, uint32_t, uint64_t>;
    x = T(cuda::std::bit_cast<L>(cuda::std::bit_cast<U>(x.hi()) ^ (cuda::std::bit_cast<U>(r.hi()) & U{1})), x.lo());
  }
  else
  {
    chain_bits(r, x);
  }
}

// both limbs of a result folded into one word, for the sink of the chain
template <class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE uint32_t fold_bits(const T& r)
{
  if constexpr (is_pair<T>)
  {
    return cuda::std::bit_cast<uint32_t>(static_cast<float>(r.hi()))
         ^ cuda::std::bit_cast<uint32_t>(static_cast<float>(r.lo()));
  }
  else
  {
    return cuda::std::bit_cast<uint32_t>(static_cast<float>(r));
  }
}

// ---- kernels ---------------------------------------------------------------------------------
// The inputs of the timing chain are the suite's: a = start + tid * stride, b = 1.5 + tid * 7e-4,
// c = 0.5, with the operation's own start and stride where the default would leave its domain.
template <class Op, class T>
_CCCL_KERNEL_ATTRIBUTES void chain_kernel(float start, float stride, int reps, unsigned char* sink, uint32_t never)
{
  using L       = limb_t<T>;
  const int tid = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  T a(static_cast<L>(start + (static_cast<float>(tid) * stride) + 0.0002f));
  T b(static_cast<L>(1.5f + (static_cast<float>(tid) * 0.0007f)));
  T c(static_cast<L>(0.5f));
  T r = a;
#pragma unroll 16
  for (int i = 0; i < reps; ++i)
  {
    r = fpmp_test::eval<Op, T>(a, b, c);
    // every operand the operation reads depends on the result: with a loop-invariant operand
    // the compiler hoists what depends on it alone out of the loop, and a division by an
    // invariant divisor measures as a multiplication by its hoisted reciprocal
    chain_bits(r, a);
    if constexpr (Op::arity >= 2)
    {
      chain_bit_hi(r, b);
    }
    if constexpr (Op::arity >= 3)
    {
      chain_bit_hi(r, c);
    }
  }
  // the sink reads both limbs, or the compiler drops the low-limb chain of the `low` level
  if (never)
  {
    sink[tid] = static_cast<unsigned char>(fold_bits(r));
  }
}

// one evaluation on its own, for the instruction count: _CCCL_NOINLINE keeps it a separate
// labelled block in the SASS, and bare_kernel makes the compiler emit it (it is never launched)
template <class Op, class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_NOINLINE T bare(const T& a, const T& b, const T& c)
{
  return fpmp_test::eval<Op, T>(a, b, c);
}
template <class Op, class T>
_CCCL_KERNEL_ATTRIBUTES void bare_kernel(const T* in, T* out)
{
  out[threadIdx.x] = bare<Op, T>(in[3 * threadIdx.x], in[(3 * threadIdx.x) + 1], in[(3 * threadIdx.x) + 2]);
}

// ---- summaries -----------------------------------------------------------------------------
// add_summary returns a reference into a vector that the next add_summary may reallocate: each
// summary is added and filled in one go, after the measurement
template <class Op, class T>
_CCCL_HOST_API void add_accuracy_summary(nvbench::state& state)
{
  const fpmp_test::sweep_result r = fpmp_test::sweep<Op, T>();
  NVBENCH_CUDA_CALL(static_cast<cudaError_t>(r.error));

  {
    auto& u2 = state.add_summary("fp/accuracy/u2");
    u2.set_string("name", "u2");
    u2.set_string(
      "description",
      "Maximum relative error over 2^" + std::to_string(fpmp_test::sweep_log2_samples_of<Op, T>)
        + " random normalized pairs, in units of the pair's u^2 (2^-48 for fp32mp2, against double; "
          "2^-106 for fp64mp2, against binary128); '-' for fp64mp2 on a device without binary128 "
          "(before compute capability 10.0), where the sweep sees its gross errors only, and for an "
          "fp64mp2 function the library computes in double by design, checked against the double "
          "library instead");
    if constexpr (fpmp_test::u2_meaningful<Op, T>)
    {
      u2.set_float64("value", fpmp_test::to_u2<T>(r.rel));
    }
    else
    {
      u2.set_string("value", "-");
    }
  }
  {
    auto& path = state.add_summary("fp/accuracy/path");
    path.set_string("name", "Path");
    path.set_string(
      "description",
      "The implementation the cell measures: pair (a pair algorithm), binary128 (the library's binary128 "
      "path for fp64mp2 math, where the device has binary128 and the build opts into CUDA's intrinsics) or "
      "double (an fp64mp2 function computed in double at the rounded argument)");
    path.set_string("value", fpmp_test::path_name_of<Op, T>());
  }
  {
    auto& chk = state.add_summary("fp/accuracy/check");
    chk.set_string("name", "Check");
    chk.set_string("description",
                   "PASS, WARN or FAIL: the maximum relative error against the thresholds of the cccl-fpdev ts/fpmp "
                   "suite (fp32mp2: WARN above 1e-13, FAIL above 1e-7; fp64mp2: WARN above 1e-28 with the binary128 "
                   "reference, FAIL above 1e-15), FAIL also when a result is not finite where the reference is");
    chk.set_string("value", fpmp_test::verdict_name(fpmp_test::gross_verdict<Op, T>(r)));
  }
  {
    // the arguments of the worst sample, for a look at where an accuracy change comes from;
    // C99 hexadecimal floats (0x1.8p+1) are exact and read back without rounding
    char buf[160];
    if (Op::arity == 1)
    {
      std::snprintf(buf, sizeof(buf), "%a", r.worst[0]);
    }
    else if (Op::arity == 2)
    {
      std::snprintf(buf, sizeof(buf), "%a; %a", r.worst[0], r.worst[1]);
    }
    else
    {
      std::snprintf(buf, sizeof(buf), "%a; %a; %a", r.worst[0], r.worst[1], r.worst[2]);
    }
    auto& w = state.add_summary("fp/accuracy/worst_args");
    w.set_string("name", "Worst at");
    w.set_string("description",
                 "The arguments (as doubles in C99 hexadecimal format, ';'-separated) of the sample with the "
                 "maximum relative error");
    w.set_string("value", r.rel > 0.0 ? buf : "-");
  }
}

template <class Kernel>
_CCCL_HOST_API void add_regs_summary(nvbench::state& state, Kernel* kernel)
{
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, kernel) == cudaSuccess)
  {
    auto& s = state.add_summary("fp/kernel/regs");
    s.set_string("name", "Regs");
    s.set_string("description", "Registers per thread of the chain kernel");
    s.set_int64("value", attr.numRegs);
  }
}

// evaluations per clock per SM (throughput) or clocks per evaluation (latency), from the mean
// cold GPU time and the SM clock the samples ran at: nvbench's mean of the measured clock when it
// recorded one (the GPU boosts above and throttles below its default clock; a time per default
// clock would be off by that ratio), the device's default clock otherwise
_CCCL_HOST_API inline void add_clock_summary(nvbench::state& state, size_t evals, bool per_sm)
{
  if (state.is_skipped() || !state.get_device().has_value())
  {
    return;
  }
  const auto& dev = *state.get_device();
  double t_gpu    = -1.0;
  double clk      = static_cast<double>(dev.get_sm_default_clock_rate());
  for (const auto& s : state.get_summaries())
  {
    if (s.get_tag() == "nv/cold/time/gpu/mean")
    {
      t_gpu = s.get_float64("value");
    }
    else if (s.get_tag() == "nv/cold/sm_clock_rate/mean" && s.get_float64("value") > 0.0)
    {
      clk = s.get_float64("value");
    }
  }
  if (t_gpu <= 0.0)
  {
    return;
  }
  const double sms = static_cast<double>(dev.get_number_of_sms());
  if (per_sm)
  {
    auto& s = state.add_summary("fp/throughput/ev_per_clk_sm");
    s.set_string("name", "ev/clk/SM");
    s.set_string("description",
                 "Evaluations per SM clock per SM, from the mean GPU time and the measured mean SM clock");
    s.set_float64("value", static_cast<double>(evals) / (t_gpu * clk * sms));
  }
  else
  {
    auto& s = state.add_summary("fp/latency/clk_per_ev");
    s.set_string("name", "clk/ev");
    s.set_string("description",
                 "SM clocks per evaluation of one dependent chain on one thread, at the measured mean SM clock");
    s.set_float64("value", t_gpu * clk / static_cast<double>(evals));
  }
}

// ---- benchmarks -----------------------------------------------------------------------------
// the timing of a type T, a pair or the reference scalar
template <class Op, class T>
_CCCL_HOST_API void time_throughput(nvbench::state& state)
{
  constexpr int blocks  = 2048;
  constexpr int threads = 256;
  constexpr int reps    = 1024;
  const size_t evals    = static_cast<size_t>(blocks) * threads * reps;

  add_regs_summary(state, chain_kernel<Op, T>);
  [[maybe_unused]] auto* const bare_fn = &bare_kernel<Op, T>; // referenced so that it is emitted, never launched

  thrust::device_vector<unsigned char> sink(static_cast<size_t>(blocks) * threads, thrust::no_init);
  unsigned char* d_sink = thrust::raw_pointer_cast(sink.data());

  state.add_element_count(evals, "Evaluations");
  state.exec(nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    chain_kernel<Op, T><<<blocks, threads, 0, launch.get_stream()>>>(Op::perf.start, Op::perf.stride, reps, d_sink, 0u);
  });
  add_clock_summary(state, evals, true);
}

template <class Op, class T>
_CCCL_HOST_API void time_latency(nvbench::state& state)
{
  constexpr int reps = 4096;
  thrust::device_vector<unsigned char> sink(1, thrust::no_init);
  unsigned char* d_sink = thrust::raw_pointer_cast(sink.data());

  state.add_element_count(reps, "Evaluations");
  state.exec(nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    chain_kernel<Op, T><<<1, 1, 0, launch.get_stream()>>>(Op::perf.start, Op::perf.stride, reps, d_sink, 0u);
  });
  add_clock_summary(state, reps, false);
}

template <class Op, class Type, class Acc>
_CCCL_HOST_API void throughput(nvbench::state& state)
{
  using T = pair_t<Type, Acc>;
  add_accuracy_summary<Op, T>(state);
  time_throughput<Op, T>(state);
}

template <class Op, class Type, class Acc>
_CCCL_HOST_API void latency(nvbench::state& state)
{
  time_latency<Op, pair_t<Type, Acc>>(state);
}

// the reference precision has no accuracy to measure: it is the reference
template <class Op, class Type>
_CCCL_HOST_API void ref_throughput(nvbench::state& state)
{
  time_throughput<Op, ref_t<Type>>(state);
}

template <class Op, class Type>
_CCCL_HOST_API void ref_latency(nvbench::state& state)
{
  time_latency<Op, ref_t<Type>>(state);
}
} // namespace fpb

// ---- the names on the axes ------------------------------------------------------------------
NVBENCH_DECLARE_TYPE_STRINGS(fpmp_test::type_fp32mp2, "fp32mp2", "cuda::fp32mp2 (float pair)");
NVBENCH_DECLARE_TYPE_STRINGS(fpmp_test::type_fp64mp2, "fp64mp2", "cuda::fp64mp2 (double pair)");
NVBENCH_DECLARE_TYPE_STRINGS(fpb::type_fp64, "fp64", "double, the reference precision of fp32mp2");
NVBENCH_DECLARE_TYPE_STRINGS(fpmp_test::acc_low, "low", "fpmp2_accuracy::low");
NVBENCH_DECLARE_TYPE_STRINGS(fpmp_test::acc_mid, "mid", "fpmp2_accuracy::mid (default)");
NVBENCH_DECLARE_TYPE_STRINGS(fpmp_test::acc_high, "high", "fpmp2_accuracy::high");

// every operation of the catalogue is an fpmp_test::op<Tag> that carries its name, so one
// partial specialisation names them all
namespace nvbench
{
template <class Tag>
struct type_strings<fpmp_test::op<Tag>>
{
  _CCCL_HOST_API static std::string input_string()
  {
    return fpmp_test::op<Tag>::name;
  }
  _CCCL_HOST_API static std::string description()
  {
    return std::string("cuda::") + fpmp_test::op<Tag>::name;
  }
};
} // namespace nvbench

// the registration macros build identifiers from the function name, so the benchmark
// functions live at global scope under their own names
template <class Op, class Type, class Acc>
_CCCL_HOST_API void fpmp_throughput(nvbench::state& state, nvbench::type_list<Op, Type, Acc>)
{
  fpb::throughput<Op, Type, Acc>(state);
}
template <class Op, class Type, class Acc>
_CCCL_HOST_API void fpmp_latency(nvbench::state& state, nvbench::type_list<Op, Type, Acc>)
{
  fpb::latency<Op, Type, Acc>(state);
}
template <class Op, class Type>
_CCCL_HOST_API void fpmp_ref_throughput(nvbench::state& state, nvbench::type_list<Op, Type>)
{
  fpb::ref_throughput<Op, Type>(state);
}
template <class Op, class Type>
_CCCL_HOST_API void fpmp_ref_latency(nvbench::state& state, nvbench::type_list<Op, Type>)
{
  fpb::ref_latency<Op, Type>(state);
}

// the two benchmarks over the operations OPS (a family list of fpmp/ops.h) and every type and
// level, and the two of the reference precision over the operations alone
#define FPB_REGISTER(OPS)                                                                                      \
  NVBENCH_BENCH_TYPES(fpmp_throughput, NVBENCH_TYPE_AXES(fpb::as_nvbench_t<OPS>, fpb::fp_types, fpb::fp_accs)) \
    .set_name("throughput")                                                                                    \
    .set_type_axes_names({"Func{ct}", "Type{ct}", "Accuracy{ct}"});                                            \
  NVBENCH_BENCH_TYPES(fpmp_latency, NVBENCH_TYPE_AXES(fpb::as_nvbench_t<OPS>, fpb::fp_types, fpb::fp_accs))    \
    .set_name("latency")                                                                                       \
    .set_type_axes_names({"Func{ct}", "Type{ct}", "Accuracy{ct}"});                                            \
  NVBENCH_BENCH_TYPES(fpmp_ref_throughput, NVBENCH_TYPE_AXES(fpb::as_nvbench_t<OPS>, fpb::ref_types))          \
    .set_name("ref_throughput")                                                                                \
    .set_type_axes_names({"Func{ct}", "Type{ct}"});                                                            \
  NVBENCH_BENCH_TYPES(fpmp_ref_latency, NVBENCH_TYPE_AXES(fpb::as_nvbench_t<OPS>, fpb::ref_types))             \
    .set_name("ref_latency")                                                                                   \
    .set_type_axes_names({"Func{ct}", "Type{ct}"})
