#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Join NVBench CSV output of the fpemu benchmarks (libcudacxx/benchmarks/bench/fp/fpemu/*.cu)
into one row per (Func, Type, Accuracy) with SASS instruction counts from bare<Op, T>."""

import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ACC = {"1": "low", "2": "mid", "3": "high"}
BARE_PACKED_RE = re.compile(
    r"op_(\w+)EN4cuda3__\d+5fpemuIdLNS\d+_14fpemu_accuracyE(\d)"
)
BARE_UNPACKED_RE = re.compile(
    r"op_(\w+)EN4cuda3__\d+14fpemu_unpackedIdLNS\d+_14fpemu_accuracyE(\d)"
)
BARE_REF_RE = re.compile(r"op_(\w+)EdE")

COLS = [
    "Func",
    "Family",
    "Type",
    "Accuracy",
    "MaxULP",
    "Bits",
    "Check",
    "ev/clk/SM",
    "Gain tp",
    "clk/ev",
    "Gain lat",
    "SASS",
    "Regs",
    "Worst at",
    "Device",
]
MD_COLS = COLS[:13]
TYPE_ORDER = {"fp64emu": 0, "fp64emu_unpacked": 1, "fp64": 2}
ACC_ORDER = {"low": 0, "mid": 1, "high": 2, "-": 3}


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def run_sm(csv_path):
    try:
        with open(csv_path[:-4] + ".json") as f:
            return int(json.load(f)["devices"][0]["sm_version"])
    except (OSError, KeyError, IndexError, TypeError, ValueError):
        return None


def pick_cubins(names, sm):
    cubins = sorted(n for n in names if n.endswith(".cubin"))
    if sm is not None:
        tag = f"sm_{sm // 10}."
        matched = [n for n in cubins if tag in n]
        if matched:
            return matched
    return cubins


def find_cuda_tool(name):
    found = shutil.which(name)
    if found:
        return found
    for env in ("CUDA_PATH", "CUDA_HOME"):
        root = os.environ.get(env)
        if root:
            cand = os.path.join(root, "bin", name)
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
    nvcc = shutil.which("nvcc")
    if nvcc:
        cand = os.path.join(os.path.dirname(nvcc), name)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    cand = os.path.join("/usr/local/cuda/bin", name)
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    return None


def count_operation(bodies):
    """Count instructions in one evaluation without call bookkeeping (RET and the
    MOV R<k+1>, 0x0 that completes the return address before RET.REL.NODEC R<k>)."""
    rets = [
        m.group(1)
        for b in bodies
        for m in [re.match(r"^RET\.REL\.NODEC R(\d+)", b)]
        if m
    ]
    skip = {f"MOV R{int(r) + 1}, 0x0" for r in rets}
    return sum(
        1 for b in bodies if not re.match(r"^RET\b", b) and b.rstrip(" ;") not in skip
    )


def parse_sass_sections(text):
    counts = {}
    cur = None
    kind = "kernel"
    label = None
    bodies = []

    def finish():
        if cur is not None and bodies:
            counts[cur] = max(counts.get(cur, 0), count_operation(bodies))

    for line in text.splitlines():
        sec = re.match(r"\t\.section\t\.text\.(\S+?),", line)
        if sec:
            finish()
            sym = sec.group(1)
            cur = None
            kind = "kernel"
            label = None
            bodies = []
            if "bare_kernel" in sym:
                m = BARE_PACKED_RE.search(sym)
                if m:
                    cur = (m.group(1), "fp64emu", ACC[m.group(2)])
                else:
                    m = BARE_UNPACKED_RE.search(sym)
                    if m:
                        cur = (m.group(1), "fp64emu_unpacked", ACC[m.group(2)])
                    else:
                        m = BARE_REF_RE.search(sym)
                        if m:
                            cur = (m.group(1), "fp64", "-")
            continue
        if cur is None:
            continue
        lm = re.match(r"^\$\S+\$(\S+):\s*$", line)
        if lm:
            fn = lm.group(1)
            kind = (
                "cuda"
                if fn.startswith("__cuda")
                else ("bare" if "4bareI" in fn else "helper")
            )
            label = fn
            continue
        lm = re.match(r"^(\.L_x_\d+):\s*$", line)
        if lm:
            label = lm.group(1)
            continue
        if re.match(r"^\S+:\s*$", line):
            kind = "kernel"
            continue
        if kind not in ("bare", "helper") or not re.match(
            r"\s+/\*[0-9a-f]{4,}\*/", line
        ):
            continue
        body = line.split("*/", 1)[1].strip()
        if not body or body.startswith((".", "NOP")):
            continue
        bm = re.match(r"^BRA\s+`\((\S+)\)", body)
        if bm and label and bm.group(1) == label:
            continue  # trailing self-loop after the last RET
        bodies.append(body)
    finish()
    return counts


def sass_counts(exe, sm=None):
    counts = {}
    cuobjdump = find_cuda_tool("cuobjdump")
    nvdisasm = find_cuda_tool("nvdisasm")
    if not cuobjdump or not nvdisasm:
        return counts
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(
            [cuobjdump, "--extract-elf", "all", os.path.abspath(exe)],
            check=False,
            cwd=tmp,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            return counts
        for cubin in pick_cubins(os.listdir(tmp), sm):
            p = subprocess.run(
                [nvdisasm, "-c", os.path.join(tmp, cubin)],
                check=False,
                capture_output=True,
                text=True,
            )
            if p.returncode != 0:
                continue
            for k, v in parse_sass_sections(p.stdout).items():
                counts[k] = max(counts.get(k, 0), v)
    return counts


def family_of(exe):
    m = re.search(r"fp\.fpemu\.(\w+)", os.path.basename(exe))
    return m.group(1) if m else os.path.basename(exe)


def merge(exe, csv_path, rows):
    fam = family_of(exe)
    sass = sass_counts(exe, run_sm(csv_path))
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            func = r.get("Func{ct}") or r.get("Func", "")
            typ = r.get("Type{ct}") or r.get("Type", "")
            acc = r.get("Accuracy{ct}") or r.get("Accuracy") or "-"
            if typ == "fp64":
                acc = "-"
            key = (fam, func, typ, acc)
            row = rows.setdefault(
                key,
                {
                    "Func": func,
                    "Family": fam,
                    "Type": typ,
                    "Accuracy": acc,
                    "Device": r.get("Device Name", ""),
                },
            )
            bench = r.get("Benchmark", "")
            if "latency" in bench:
                row["clk/ev"] = r.get("clk/ev", "")
            else:
                row["Regs"] = r.get("Regs", "")
                row["ev/clk/SM"] = r.get("ev/clk/SM", "")
                if r.get("MaxULP", "") != "":
                    row["MaxULP"] = r.get("MaxULP", "")
                if r.get("Bits", "") != "":
                    row["Bits"] = r.get("Bits", "")
                if r.get("Check", "") != "":
                    row["Check"] = r.get("Check", "")
                if r.get("Worst at", "") != "":
                    row["Worst at"] = r.get("Worst at", "")
            s_key = (func, typ, acc)
            if s_key in sass:
                row["SASS"] = sass[s_key]


def add_gains(rows):
    for (fam, func, typ, acc), row in rows.items():
        if typ == "fp64":
            continue
        ref = rows.get((fam, func, "fp64", "-"))
        if not ref:
            continue
        tp, rtp = num(row.get("ev/clk/SM")), num(ref.get("ev/clk/SM"))
        if tp and rtp:
            row["Gain tp"] = tp / rtp
        lat, rlat = num(row.get("clk/ev")), num(ref.get("clk/ev"))
        if lat and rlat:
            row["Gain lat"] = rlat / lat


def fmt(k, v):
    if v is None or v == "":
        return "-"
    x = num(v)
    if x is None:
        return str(v)
    if k in ("MaxULP", "Bits", "SASS", "Regs"):
        return f"{round(x)}"
    if k in ("Gain tp", "Gain lat"):
        return f"{x:.3g}"
    if k in ("ev/clk/SM", "clk/ev"):
        return f"{x:.4g}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", action="append", default=[])
    ap.add_argument("--csv", action="append", default=[])
    ap.add_argument("--bin-dir")
    ap.add_argument("--csv-dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md")
    a = ap.parse_args()

    pairs = list(zip(a.exe, a.csv))
    if a.bin_dir and a.csv_dir:
        for exe in sorted(
            glob.glob(os.path.join(a.bin_dir, "libcudacxx.bench.fp.fpemu.*.base"))
        ):
            c = os.path.join(a.csv_dir, family_of(exe) + ".csv")
            if os.path.exists(c):
                pairs.append((exe, c))
    if not pairs:
        sys.exit("fpemu_table.py: no (exe, csv) pairs found")

    rows = {}
    for exe, c in pairs:
        merge(exe, c, rows)
    add_gains(rows)

    table = sorted(
        rows.values(),
        key=lambda r: (
            r["Family"],
            r["Func"],
            TYPE_ORDER.get(r["Type"], 9),
            ACC_ORDER.get(r["Accuracy"], 9),
        ),
    )

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in table:
            w.writerow({c: fmt(c, r.get(c, "")) for c in COLS})

    if a.md:
        with open(a.md, "w") as f:
            f.write("| " + " | ".join(MD_COLS) + " |\n|" + "---|" * len(MD_COLS) + "\n")
            for r in table:
                f.write(
                    "| " + " | ".join(fmt(c, r.get(c, "")) for c in MD_COLS) + " |\n"
                )


if __name__ == "__main__":
    main()
