# Floating-point component benchmarks

NVBench benchmarks of the `cuda/fp` component. `fpmp/` covers the multi-precision pair types
(`cuda::fp32mp2`, `cuda::fp64mp2`) and their math library; one file per function family, one
executable per file. The functions themselves, their reference expressions, accuracy ranges and
performance inputs live in a catalogue shared with the accuracy tests,
`libcudacxx/test/support/fpmp/ops.h`, next to the accuracy sweep they share,
`libcudacxx/test/support/fpmp/sampling.h`; a family file only registers its list:

| target | functions |
|---|---|
| `libcudacxx.bench.fp.fpmp.arith.base` | add, sub, mul, div, fma, sqrt, rsqrt |
| `libcudacxx.bench.fp.fpmp.explog.base` | exp, exp2, exp10, expm1, log, log2, log10, log1p |
| `libcudacxx.bench.fp.fpmp.pow.base` | pow, cbrt, rcbrt, hypot, rhypot |
| `libcudacxx.bench.fp.fpmp.trig.base` | sin, cos, tan, sinpi, cospi |
| `libcudacxx.bench.fp.fpmp.invtrig.base` | asin, acos, atan, atan2 |
| `libcudacxx.bench.fp.fpmp.hyperbolic.base` | sinh, cosh, tanh, asinh, acosh, atanh |
| `libcudacxx.bench.fp.fpmp.special.base` | erf, erfc, erfcx, erfinv, erfcinv, normcdf, normcdfinv, boys_f0 |
| `libcudacxx.bench.fp.fpmp.rounding.base` | floor, ceil, round, trunc, rint, nearbyint, fmod, remainder |

Every executable holds two benchmarks, `throughput` and `latency`, over the type axes `Func{ct}`,
`Type{ct}` (`fp32mp2`, `fp64mp2`) and `Accuracy{ct}` (`low`, `mid`, `high`; the `{ct}` suffix marks
a compile-time axis for the benchmark tooling, and the joined table drops it), so a row of the CSV
output is one (function, type, level) cell, and two more, `ref_throughput` and `ref_latency`, that
time the reference precision over `Func{ct}` alone:

- **throughput**: 2048 × 256 threads, each a chain of 1024 dependent evaluations. nvbench reports
  the GPU time and elements per second; the summary `ev/clk/SM` is evaluations per SM clock per SM,
  from the mean GPU time and the mean SM clock nvbench measured during the samples (the device's
  default clock when it recorded none). The measured clock matters: an RTX 6000 Ada runs its
  samples anywhere between 2.1 and 2.8 GHz around a 2.5 GHz default, and a time per default clock
  would be off by that ratio.
- **latency**: one thread, a chain of 4096 dependent evaluations; `clk/ev` is SM clocks per
  evaluation, at the same measured clock.
- **ref_throughput, ref_latency**: the same chains on the reference precision, the double
  expression of the declaration on a `double` (Type `fp64`), which is what fp32mp2 stands in for
  on a device whose fp64 rate is low. fp64mp2 has no reference-precision row: binary128 on the
  device is emulated and no yardstick. The table turns them into **Gain tp** (the cell's `ev/clk/SM` over the
  reference's) and **Gain lat** (the reference's `clk/ev` over the cell's): both above 1 when the
  pair is faster than the reference precision.
- **u2**: the maximum relative error over random normalized pairs, in units of the pair's own
  u² (2^-48 for fp32mp2, the unit of the fpmp error-bounds page; 2^-106 for fp64mp2). fp32mp2 is
  measured against the CUDA double library over 2^20 pairs; fp64mp2 against binary128 over 2^16
  pairs (`FPMP_SWEEP_LOG2_SAMPLES_FP128`; binary128 is emulated) where the device has it, which
  CUDA 13 provides on compute capability 10.0 and later: the native `__nv_fp128_*` functions, and
  for the ones CUDA lacks (atan2, cbrt, rsqrt, rhypot, sinpi, cospi, the erf family) compositions
  and series of `libcudacxx/test/support/fpmp/ref_math.h`, validated against mpmath by
  `libcudacxx/benchmarks/fp/fp_ref_check.py`. On an earlier device, and with a host compiler that
  has no binary128 type CUDA's header accepts (Clang, or GCC before 13.1, on aarch64), fp64mp2 is
  measured against double, which sees its gross errors only: the column shows `-` there, and the
  arguments are exact doubles (the pair's head alone), so that the reference gets the argument
  the pair algorithm gets. It also shows `-` for an fp64mp2 function the library computes in
  double by design in the build: its fp64mp2 math without a pair algorithm (pow, the
  hyperbolic functions and their inverses, fmod and remainder; the arithmetic, the square and
  cube roots and their reciprocals, hypot, the exponentials and logarithms, sin, cos, tan, the
  inverse trigonometric functions and the rounding functions have one) goes through double
  unless the device has binary128 and the build opts into CUDA's binary128 intrinsics
  (`-D_CCCL_FPMP_CUDA_FP128_INTRINSICS=1`); sinpi, cospi, erfcx, erfinv, erfcinv, normcdfinv
  and boys_f0 do so on every path, and erf,
  erfc and normcdf until CUDA has binary128 erf. Such a function is checked against the double
  library at the same rounded argument, where a double-level result has no u² worth tracking
  (against binary128 its error near a zero of the function would be the argument's rounding,
  not the function's).
- **Path**: the implementation the cell measures: `pair` (a pair algorithm; every fp32mp2 cell),
  `binary128` (the library's binary128 path for fp64mp2 math, see above) or `double` (an fp64mp2
  function computed in double at the rounded argument). A `binary128` cell is gated softly by the
  tests and the comparison: its error is half a u², emulated binary128 rounded to the pair, which
  a dedicated pair kernel replacing the path is faster than and not meant to reach, so a cell that
  got worse than such a baseline is reported, not failed, until the function joins the pair list
  of `ops.h` and gets a baseline of its own. Its floor in the tests is the `WARN` level of the
  check below.
- **Check**: a rough verdict on that error with the thresholds of the cccl-fpdev ts/fpmp suite:
  `FAIL` above 1e-7 for fp32mp2 (the extended precision is gone) and above 1e-15 for fp64mp2,
  `WARN` above 1e-13 for fp32mp2 and above 1e-28 for fp64mp2 (with the binary128 reference),
  `PASS` otherwise; a result that is not finite where the reference is finite, or not zero where
  the reference is zero, also fails. The check catches a broken function; a regression below
  these levels shows in `u2` between runs.
- **Regs**: registers per thread of the chain kernel.
- **Worst at**: the arguments of the sample that gave the maximum relative error, or of a
  sample with an invalid result (not finite, or not zero for a zero reference) if there is one,
  as C99 hexadecimal floats (`0x1.8p+1`, exact; in the CSV and JSON only), to see where an
  accuracy change comes from. An fp32mp2 argument is the one double it is exactly; an fp64mp2
  argument is head and tail, `0x1.8p+1+0x1p-57`, which no double holds together.

The CUDA double math library is accurate to a few ulps of a double, about a tenth of a float
pair's u²; the binary128 reference is within 1e-33 everywhere, a tenth of a double pair's u²: the
accuracy column is for tracking regressions, not for the last digit of the specification. The
library is measured as the build configures it: its fp64mp2 math functions compute in binary128
where the device has it and the build opts into CUDA's intrinsics, and go through double
elsewhere, where they have no extended precision (which a double reference cannot see either).
A toolchain that provides binary128 on an earlier device measures the binary128 path there with
`fp_bench.py --device-fp128 on` (`-D_CCCL_FPMP_FP128_DEVICE_OPS=1` and the intrinsics opt-in),
which also turns the sweep's binary128 reference on.

## Building and running

The on-demand driver in [`../../fp/`](../../fp/README.md) configures, builds, runs and tabulates
all of this, and compares the run with a baseline or with the same benchmarks built against
another git ref:

```bash
python3 libcudacxx/benchmarks/fp/fp_bench.py --bench fpmp --compare-ref $(git merge-base HEAD upstream/main)
```

By hand:

```bash
cmake --preset libcudacxx-benchmark -B build/libcudacxx-benchmark -DCMAKE_CUDA_ARCHITECTURES=native
ninja -C build/libcudacxx-benchmark libcudacxx.bench.fp.fpmp.arith.base
build/libcudacxx-benchmark/bin/libcudacxx.bench.fp.fpmp.arith.base --csv out/arith.csv --md stdout
```

A family takes 7 to 30 seconds to run with `--min-time 0.1 --max-noise 5 --timeout 10`, the
settings of the driver: the compared value is the mean of at least 10 and usually hundreds of
samples, so 5 % sample noise is well below the 10 % the comparison warns at, and on a GPU whose
clock swings with boost and power capping (the RTX 6000 Ada) a 2 % target almost doubles the run.
Single cells: `-b throughput -a 'Func{ct}=div' -a 'Type{ct}=fp32mp2' -a 'Accuracy{ct}=mid'`.

## The table

The SASS instruction count of one evaluation is not a run-time quantity. Each cell also compiles
a `__noinline__` function with exactly one evaluation, which `nvdisasm` lists as a labelled block
of its own, and `libcudacxx/benchmarks/fp/fp_table.py` counts its instructions from the executable and
joins them to the CSV, merging the throughput and latency rows. The count leaves out the call
bookkeeping, the `RET` and the one `MOV` that completes the return address before it, so that it
is the operation itself. When the executable holds the code of several architectures, the
count is taken from the cubin of the GPU that ran the benchmark (the `sm_version` of the nvbench
JSON), else from the highest one; a standalone compilation of the same function (as the cccl-fpdev suite
does, with `-dc`) carries a `RET` and up to one ABI move of the result instead, and ptxas may pick
a slightly different instruction sequence for the standalone function than inside a kernel.

```bash
for f in arith explog pow trig invtrig hyperbolic special rounding; do
  build/libcudacxx-benchmark/bin/libcudacxx.bench.fp.fpmp.$f.base --csv out/$f.csv --json out/$f.json --quiet
done
python3 libcudacxx/benchmarks/fp/fp_table.py --bin-dir build/libcudacxx-benchmark/bin --csv-dir out --out out/fpmp.csv --md out/fpmp.md
```

giving one row per cell: `Func, Family, Type, Accuracy, u2, Path, Check, ev/clk/SM, Gain tp,
clk/ev, Gain lat, SASS, Regs, Worst at, Device`, plus one row per function for the reference precision
(Type `fp64`, Accuracy `-`, with its own `SASS` and `Regs`). nvbench's own columns (GPU time,
elements per second) stay in the per-family CSVs. The JSON files are what `ci/bench` compares
between two refs.

## In CI

Accuracy and speed are gated and measured in different places:

- **Accuracy** is gated by lit tests in every libcu++ GPU test job: the fpmp unit tests
  (`libcudacxx/test/libcudacxx/cuda/fp/units/fpmp/math_*.pass.cpp`, worst-case arguments, special
  values and exact cases at a few u²) and the accuracy sweep tests
  (`accuracy_sweep_<family>.pass.cpp`), which run the same random pairs per cell as the
  benchmark's `u2` and `Check` columns and fail a cell that got worse than its recorded baseline
  (`accuracy_sweep_baseline.h`, see "The baseline" below) or crossed the gross-error thresholds.
  The fp64mp2 cells are gated against the baseline where the GPU has binary128 (compute
  capability 10.0 and later) and the library computes the function in it (its pair algorithms
  always, its other math with the intrinsics opt-in), and get the gross check only elsewhere: a
  double reference cannot see below 1e-16, and a function that goes through double has nothing
  finer to lose. The benchmark's columns are the same sweep reported next to the timings.
- **SASS diff** (`sass:` entry `libcudacxx-fpmp-benchmarks` of `ci/matrix.yaml`): whenever a PR
  touches libcu++, the `SASS Diff` job builds the family executables at the merge base and at the
  PR on a CPU runner, disassembles them and comments on the PR when the machine code changed.
  Since each cell is a noinline function of its own, the comment names the function, type and
  level whose code changed. No GPU, no timing, never a failure.
- **Throughput and latency** are measured on request: in the PR, add
  `'^libcudacxx\.bench\.fp\.fpmp\.'` under `benchmarks.filters.cpp` in `ci/bench.yaml`, enable a
  GPU, push (with `[bench-only]` in the commit message), read the comparison, and reset the file
  before merging. Locally, `libcudacxx/benchmarks/fp/fp_bench.py --compare-ref $(git merge-base HEAD upstream/main)`
  answers the same question.

## The baseline

`accuracy_sweep_baseline.h` holds the maximum error of every cell on a known state of the
library, in units of the pair's u². The sweep tests fail a cell whose error grew by more than
1.5× and by more than 0.5 u² (the rule of the benchmark comparison); the two margins are macros
(`FPMP_SWEEP_U2_FACTOR`, `FPMP_SWEEP_U2_ABS`), as are the sample counts (`FPMP_SWEEP_LOG2_SAMPLES`,
20, and `FPMP_SWEEP_LOG2_SAMPLES_FP128`, 16, for the double pairs against binary128; fewer samples
are a prefix of the full sweep and cannot read worse than the baseline on their own). The header
is generated, never edited, from a table taken on a GPU with binary128 (compute capability 10.0
and later) with the library's binary128 path opted into (`--device-fp128 on`), so that it has
every fp64mp2 cell too:

```bash
python3 libcudacxx/benchmarks/fp/fp_bench.py --bench fpmp --gpu <uuid> --device-fp128 on   # a table on an idle GPU
python3 libcudacxx/benchmarks/fp/fp_sweep_baseline.py --table build/fp_bench/fpmp/fpmp.csv \
  --source 'CCCL main <sha>, <GPU>, <date>' \
  --out libcudacxx/test/libcudacxx/cuda/fp/units/fpmp/accuracy_sweep_baseline.h
```

A PR that changes a function's accuracy on purpose regenerates it in the same diff, where the
review shows which cells moved and by how much; a cell that got better is reported by the test
as a hint to refresh. The sweep is deterministic, so the table does not depend on the GPU it was
taken on; only the reference may differ by an ulp between CUDA versions and architectures, a
few hundredths of a u², which the absolute margin absorbs.

## Adding a function

Declare it in `libcudacxx/test/support/fpmp/ops.h` with `FPMP_OP1`, `FPMP_OP2` or `FPMP_OP3`: the
pair expression, the reference expression (`ref::name(a)`, a function of `ref_math.h` on the
reference type; add a double and a binary128 overload there if the function is new, and check the
binary128 one with `fp_ref_check.py`), the accuracy input range of each argument
(`fpmp_test::lin(lo, hi)` uniform in value, `fpmp_test::logr(lo, hi[, signed])` uniform in the
exponent) and the performance input (`FPMP_PERF_DEFAULT` is the suite's `1 + tid * 1e-4`; give the
function's own start and stride when that leaves its domain), add it to its family's list
(`ops_<family>`), and regenerate the baseline. The benchmark and the sweep test of the family
pick it up from the list.

Three things the headers get right that are easy to break: the chain
feeds both limbs of the result into the next input and the final sink reads both limbs, or the
compiler deletes the low-limb arithmetic of the `low` level (whose high limb does not depend on
it) and `low` add measures as one FADD; the chain feeds the result into every operand the
function reads, not only the first (into the high limb of the second and third, which is enough
to keep them loop-variant at one op each), or whatever depends on a loop-invariant operand alone
is hoisted out of the loop, and `div` by an invariant divisor measures as a multiplication by its
hoisted reciprocal (the SASS count of the bare function is unaffected, the chain is); and
`nvbench::state::add_summary` returns a reference into a vector, so each summary is filled before
the next one is added.
