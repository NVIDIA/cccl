#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Compare a run of the CCCL fpemu benchmarks (fpemu.csv) against a baseline table."""

import argparse
import csv
import datetime
import os
import re
import sys

DETAIL_COLS = [
    "Family",
    "Func",
    "Type",
    "Accuracy",
    "MaxULP base",
    "MaxULP",
    "Bits base",
    "Bits",
    "Check",
    "ev/clk/SM base",
    "ev/clk/SM",
    "tp %",
    "clk/ev base",
    "clk/ev",
    "lat %",
    "SASS base",
    "SASS",
    "Regs base",
    "Regs",
    "Verdict",
]
MD_COLS = [
    "Family",
    "Func",
    "Type",
    "Accuracy",
    "MaxULP",
    "Bits",
    "Check",
    "ev/clk/SM",
    "clk/ev",
    "SASS",
    "Regs",
    "Verdict",
]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pct(b, n):
    if b is None or n is None or b == 0:
        return ""
    return f"{(n - b) / b * 100:+.1f}%"


def load(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[(r["Family"], r["Func"], r["Type"], r["Accuracy"])] = r
    return out


def device_slug(rows):
    names = {r.get("Device", "") for r in rows.values()} - {""}
    if len(names) != 1:
        sys.exit(f"[FAIL] the results carry {len(names)} device names: {sorted(names)}")
    return re.sub(r"[^A-Za-z0-9]+", "_", names.pop()).strip("_")


def md_cell(row, col):
    b, n = row.get(col + " base", ""), row.get(col, "")
    change = row.get({"ev/clk/SM": "tp %", "clk/ev": "lat %"}.get(col, ""), "")
    if change:
        return f"{b} -> {n} ({change})" if b else n
    return f"{b} -> {n}" if b and b != n else n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--baseline-dir")
    ap.add_argument("--store", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--out-csv")
    ap.add_argument("--out-md")
    ap.add_argument("--perf-fail", type=float, default=0.25)
    ap.add_argument("--perf-warn", type=float, default=0.10)
    ap.add_argument("--acc-factor", type=float, default=1.5)
    ap.add_argument("--acc-abs", type=float, default=0.0)
    ap.add_argument("--regs", type=int, default=8)
    a = ap.parse_args()

    res = load(a.results)
    if not res:
        sys.exit(f"[FAIL] no rows in {a.results}")
    if a.store and not a.baseline_dir:
        sys.exit("[FAIL] --store requires --baseline-dir")

    if a.baseline_dir:
        base_path = os.path.join(a.baseline_dir, device_slug(res) + ".csv")
    elif a.baseline:
        base_path = a.baseline
    else:
        base_path = None

    if a.store:
        os.makedirs(a.baseline_dir, exist_ok=True)
        with open(a.results) as src:
            data = src.read()
        with open(base_path, "w") as dst:
            dst.write(data)
        with open(base_path[:-4] + ".meta", "w") as m:
            m.write(
                f"date: {datetime.datetime.now():%Y-%m-%d %H:%M}\nhost: {os.uname().nodename}\ncells: {len(res)}\n"
            )
            if a.note:
                m.write(f"note: {a.note}\n")
        print(f"[OK]   baseline stored: {base_path} ({len(res)} cells)")
        return 0

    rows = []
    fails = warns = notes = 0
    base = {}
    missing_baseline = None
    if base_path:
        if os.path.exists(base_path):
            base = load(base_path)
            meta = base_path[:-4] + ".meta"
            if os.path.exists(meta):
                with open(meta) as m:
                    print(
                        "baseline: "
                        + "; ".join(line.strip() for line in m if line.strip())
                    )
        else:
            missing_baseline = base_path
            warns += 1
            print(
                f"[WARN] no baseline at {base_path}: only the accuracy check applies "
                f"(store one with --store once the numbers are the ones to keep)"
            )

    for key, n in sorted(res.items()):
        b = base.get(key, {})
        cell_fails = []
        cell_warns = []
        cell_notes = []

        if key[2] != "fp64":
            chk = n.get("Check", "")
            if chk == "FAIL":
                cell_fails.append(f"Check=FAIL (MaxULP={n.get('MaxULP')})")
            elif chk == "WARN":
                cell_warns.append(f"Check=WARN (MaxULP={n.get('MaxULP')})")

            bu, nu = num(b.get("MaxULP")), num(n.get("MaxULP"))
            if bu is not None and nu is not None:
                if nu > bu * a.acc_factor and nu - bu > a.acc_abs:
                    cell_fails.append(f"MaxULP {bu:.0f} -> {nu:.0f}")
                elif bu > nu * a.acc_factor and bu - nu > a.acc_abs:
                    cell_notes.append(f"MaxULP {bu:.0f} -> {nu:.0f} (better)")

            bb, nb = num(b.get("Bits")), num(n.get("Bits"))
            if bb is not None and nb is not None:
                if nb < bb:
                    cell_fails.append(f"Bits {bb:.0f} -> {nb:.0f}")
                elif nb > bb:
                    cell_notes.append(f"Bits {bb:.0f} -> {nb:.0f} (better)")

            btp, ntp = num(b.get("ev/clk/SM")), num(n.get("ev/clk/SM"))
            if btp and ntp:
                ratio = (ntp - btp) / btp
                if ratio < -a.perf_fail:
                    cell_fails.append(f"tp {ratio * 100:+.1f}%")
                elif ratio < -a.perf_warn:
                    cell_warns.append(f"tp {ratio * 100:+.1f}%")
                elif ratio > a.perf_warn:
                    cell_notes.append(f"tp {ratio * 100:+.1f}%")

            bl, nl = num(b.get("clk/ev")), num(n.get("clk/ev"))
            if bl and nl:
                ratio = (nl - bl) / bl
                if ratio > a.perf_fail:
                    cell_fails.append(f"lat {ratio * 100:+.1f}%")
                elif ratio > a.perf_warn:
                    cell_warns.append(f"lat {ratio * 100:+.1f}%")
                elif ratio < -a.perf_warn:
                    cell_notes.append(f"lat {ratio * 100:+.1f}%")

            bs, ns = num(b.get("SASS")), num(n.get("SASS"))
            if bs is not None and ns is not None and bs != ns:
                cell_warns.append(f"SASS {bs:.0f} -> {ns:.0f} (the code changed)")

            br, nr = num(b.get("Regs")), num(n.get("Regs"))
            if br is not None and nr is not None and nr - br > a.regs:
                cell_warns.append(f"Regs {int(br)}->{int(nr)}")

            verdict = (
                "FAIL"
                if cell_fails
                else "WARN"
                if cell_warns
                else "NOTE"
                if cell_notes
                else "OK"
            )
            if cell_fails:
                fails += 1
                print(f"[FAIL] {' '.join(key)}: {', '.join(cell_fails)}")
            elif cell_warns:
                warns += 1
                print(f"[WARN] {' '.join(key)}: {', '.join(cell_warns)}")
            elif cell_notes:
                notes += 1
                print(f"[NOTE] {' '.join(key)}: {', '.join(cell_notes)}")
        else:
            verdict = "ref"

        rows.append(
            {
                "Family": key[0],
                "Func": key[1],
                "Type": key[2],
                "Accuracy": key[3],
                "MaxULP base": b.get("MaxULP", ""),
                "MaxULP": n.get("MaxULP", ""),
                "Bits base": b.get("Bits", ""),
                "Bits": n.get("Bits", ""),
                "Check": n.get("Check", ""),
                "ev/clk/SM base": b.get("ev/clk/SM", ""),
                "ev/clk/SM": n.get("ev/clk/SM", ""),
                "tp %": pct(num(b.get("ev/clk/SM")), num(n.get("ev/clk/SM"))),
                "clk/ev base": b.get("clk/ev", ""),
                "clk/ev": n.get("clk/ev", ""),
                "lat %": pct(num(b.get("clk/ev")), num(n.get("clk/ev"))),
                "SASS base": b.get("SASS", ""),
                "SASS": n.get("SASS", ""),
                "Regs base": b.get("Regs", ""),
                "Regs": n.get("Regs", ""),
                "Verdict": verdict,
            }
        )

    if a.out_csv:
        with open(a.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=DETAIL_COLS)
            w.writeheader()
            w.writerows(rows)
    if a.out_md:
        with open(a.out_md, "w") as f:
            f.write("| " + " | ".join(MD_COLS) + " |\n|" + "---|" * len(MD_COLS) + "\n")
            f.writelines(
                "| " + " | ".join(md_cell(r, c) for c in MD_COLS) + " |\n" for r in rows
            )

    level = "FAIL" if fails else "WARN" if warns else "OK"
    if missing_baseline:
        what = f"no baseline at {missing_baseline}, {len(rows)} cells (Check only)"
    elif base_path:
        what = f"{len(rows)} cells against {os.path.basename(base_path)}"
    else:
        what = f"{len(rows)} cells"
    print(f"[{level}] compare: {what} ({fails} fail, {warns} warn, {notes} note)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
