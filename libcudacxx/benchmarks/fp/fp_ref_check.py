#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Validate the binary128 reference of the fpmp accuracy sweep against mpmath.

    fp_ref_check.py [--nvcc nvcc] [--out build/fp_ref_check] [--tolerance 1e-31]

Builds fp_ref_check.cu (host code on libquadmath, with nvcc for the CUDA host math library)
which evaluates every reference function of libcudacxx/test/support/fpmp/ref_math.h on a grid
over its accuracy input range, recomputes each point with mpmath at 256 bits and prints, per
function, the largest relative error of the reference and where it occurs. A function whose
error is above --tolerance fails the check.

The error to expect is a few 1e-34 (binary128 rounds at 2^-113 = 9.6e-35), up to a few 1e-33
where the function itself is ill conditioned in its argument (exp(-x^2) of erfc at x = 6,
the far tail of normcdf): there the reference rounds x^2 once, as any binary128 evaluation
does, which is still a hundredth of the double pairs' u^2 = 2^-106 = 1.2e-32.

Needs mpmath (pip install mpmath) and libquadmath (part of GCC on x86_64).
"""

import argparse
import collections
import os
import subprocess
import sys
from fractions import Fraction

try:
    import mpmath as mp
except ImportError:  # pragma: no cover
    sys.exit("[FAIL] fp_ref_check.py needs mpmath: pip install mpmath")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

mp.mp.prec = 256


# ---- the exact functions ---------------------------------------------------------------------
def _round_half_away(x):
    return mp.sign(x) * mp.floor(mp.fabs(x) + mp.mpf("0.5"))


def _trunc(x):
    return mp.sign(x) * mp.floor(mp.fabs(x))


def _frac(x):
    # the arguments are doubles, so the conversion back is exact
    return Fraction(float(x))


def _mpf(f):
    # an exact rational as an mpf (exact at 256 bits for the values here: a double or the
    # remainder of two)
    return mp.mpf(f.numerator) / mp.mpf(f.denominator)


def _rint(x):
    # ties to even, on an exact rational
    return mp.mpf(round(_frac(x)))  # Python rounds half to even


def _fmod(a, b):
    fa, fb = _frac(a), _frac(b)
    q = fa / fb
    n = int(q) if q >= 0 else -int(-q)  # toward zero
    return _mpf(fa - fb * n)


def _remainder(a, b):
    fa, fb = _frac(a), _frac(b)
    n = round(fa / fb)
    return _mpf(fa - fb * n)


def _cbrt(x):
    # the real root (mpmath's cbrt of a negative number is the principal complex one)
    return mp.sign(x) * mp.cbrt(mp.fabs(x))


def _boys_f0(x):
    s = mp.sqrt(x)
    return mp.sqrt(mp.pi) / (2 * s) * mp.erf(s)


EXACT = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "fma": lambda a, b, c: a * b + c,
    "sqrt": mp.sqrt,
    "rsqrt": lambda a: 1 / mp.sqrt(a),
    "exp": mp.exp,
    "exp2": lambda a: mp.power(2, a),
    "exp10": lambda a: mp.power(10, a),
    "expm1": mp.expm1,
    "log": mp.log,
    "log2": lambda a: mp.log(a, 2),
    "log10": mp.log10,
    "log1p": mp.log1p,
    "pow": mp.power,
    "cbrt": _cbrt,
    "rcbrt": lambda a: 1 / _cbrt(a),
    "hypot": mp.hypot,
    "rhypot": lambda a, b: 1 / mp.hypot(a, b),
    "sin": mp.sin,
    "cos": mp.cos,
    "tan": mp.tan,
    "sinpi": mp.sinpi,
    "cospi": mp.cospi,
    "asin": mp.asin,
    "acos": mp.acos,
    "atan": mp.atan,
    "atan2": mp.atan2,
    "sinh": mp.sinh,
    "cosh": mp.cosh,
    "tanh": mp.tanh,
    "asinh": mp.asinh,
    "acosh": mp.acosh,
    "atanh": mp.atanh,
    "erf": mp.erf,
    "erfc": mp.erfc,
    "erfcx": lambda a: mp.exp(a * a) * mp.erfc(a),
    "erfinv": mp.erfinv,
    "erfcinv": lambda a: mp.erfinv(1 - a),
    "normcdf": mp.ncdf,
    "normcdfinv": lambda p: mp.sqrt(2) * mp.erfinv(2 * p - 1),
    "boys_f0": _boys_f0,
    "floor": mp.floor,
    "ceil": mp.ceil,
    "round": _round_half_away,
    "trunc": _trunc,
    "rint": _rint,
    "nearbyint": _rint,
    "fmod": _fmod,
    "remainder": _remainder,
}


def build(nvcc, out):
    os.makedirs(out, exist_ok=True)
    exe = os.path.join(out, "fp_ref_check")
    src = os.path.join(HERE, "fp_ref_check.cu")
    cmd = [
        nvcc,
        "-std=c++17",
        "-arch=sm_75",
        "-O2",
        f"-I{ROOT}/libcudacxx/include",
        f"-I{ROOT}/libcudacxx/test/support",
        "-o",
        exe,
        src,
        "-lquadmath",
    ]
    print("[NVCC]", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit("[FAIL] build")
    return exe


def evaluate(exe):
    """{func: (max relative error, args, reference, exact, points)}"""
    worst = {}
    counts = collections.Counter()
    out = subprocess.run([exe], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        parts = line.split()
        name, nums = parts[0], [float.fromhex(p) for p in parts[1:]]
        args, (hi, mid, lo) = nums[:-3], nums[-3:]
        exact = EXACT[name](*[mp.mpf(a) for a in args])
        ref = mp.mpf(hi) + mp.mpf(mid) + mp.mpf(lo)
        err = abs(ref - exact) / abs(exact) if exact != 0 else abs(ref - exact)
        if not mp.isfinite(err):
            err = (
                mp.inf
            )  # a NaN compares false with everything and would be passed over
        counts[name] += 1
        if name not in worst or err > worst[name][0]:
            worst[name] = (err, args, ref, exact)
    return worst, counts


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--nvcc", default="nvcc")
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "build", "fp_ref_check"),
        help="where the executable goes",
    )
    ap.add_argument(
        "--tolerance",
        type=float,
        default=1e-31,
        help="largest relative error of a reference function (default 1e-31)",
    )
    a = ap.parse_args()
    exe = build(a.nvcc, a.out)
    worst, counts = evaluate(exe)
    ok = True
    print(f"{'func':<11}{'points':>7}  {'max rel err':>12}  at")
    for name in EXACT:
        if name not in worst:
            print(f"{name:<11}{'-':>7}  {'not evaluated':>12}")
            ok = False
            continue
        err, args, ref, exact = worst[name]
        verdict = "PASS" if err <= a.tolerance else "FAIL"
        ok &= verdict == "PASS"
        where = ", ".join(f"{x:.17g}" for x in args)
        print(
            f"{name:<11}{counts[name]:>7}  {mp.nstr(err, 3):>12}  {where}  [{verdict}]"
        )
        if verdict == "FAIL":
            print(f"            reference {mp.nstr(ref, 40)}")
            print(f"            exact     {mp.nstr(exact, 40)}")
    print("[OK]   every reference within tolerance" if ok else "[FAIL] see above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
