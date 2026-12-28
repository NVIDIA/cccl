# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Regression tests for fpemu_compare.py and fpemu_table.py."""

import csv
import stat
import sys

import fpemu_compare
import fpemu_table
import pytest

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


def write_table(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({**{c: "" for c in COLS}, **r})


def row(func, typ="fp64emu", acc="high", **kw):
    base = {
        "Func": func,
        "Family": "arith",
        "Type": typ,
        "Accuracy": acc,
        "MaxULP": "0",
        "Bits": "53",
        "Check": "PASS",
        "ev/clk/SM": "1.0",
        "clk/ev": "10.0",
        "SASS": "100",
        "Regs": "40",
        "Device": "NVIDIA RTX 5090",
    }
    base.update({k: str(v) for k, v in kw.items()})
    return base


def run_compare(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["fpemu_compare.py", *args])
    code = fpemu_compare.main()
    return code, capsys.readouterr().out


def test_store_and_compare_baseline_dir(tmp_path, monkeypatch, capsys):
    base_csv = tmp_path / "run1.csv"
    write_table(base_csv, [row("div"), row("div", "fp64", "-", Check="-")])
    bl_dir = tmp_path / "baselines"

    code, out = run_compare(
        monkeypatch,
        capsys,
        "--results",
        str(base_csv),
        "--baseline-dir",
        str(bl_dir),
        "--store",
        "--note",
        "main abc",
    )
    assert code == 0 and "baseline stored" in out
    stored = bl_dir / "NVIDIA_RTX_5090.csv"
    assert stored.exists()
    assert len(fpemu_compare.load(str(stored))) == 2
    assert "note: main abc" in (bl_dir / "NVIDIA_RTX_5090.meta").read_text()

    # Storing a baseline from its own path must not truncate the file.
    code, out = run_compare(
        monkeypatch,
        capsys,
        "--results",
        str(stored),
        "--baseline-dir",
        str(bl_dir),
        "--store",
    )
    assert code == 0
    assert len(fpemu_compare.load(str(stored))) == 2

    # Comparing identical run against --baseline-dir passes cleanly.
    code, out = run_compare(
        monkeypatch,
        capsys,
        "--results",
        str(base_csv),
        "--baseline-dir",
        str(bl_dir),
    )
    assert code == 0
    assert (
        out.strip()
        .splitlines()[-1]
        .startswith("[OK] compare: 2 cells against NVIDIA_RTX_5090.csv")
    )


def test_missing_baseline_warns_and_preserves_check_fail(tmp_path, monkeypatch, capsys):
    res_ok = tmp_path / "ok.csv"
    write_table(res_ok, [row("div")])
    missing = tmp_path / "missing.csv"

    code, out = run_compare(
        monkeypatch, capsys, "--results", str(res_ok), "--baseline", str(missing)
    )
    assert code == 0
    lines = out.strip().splitlines()
    assert any(f"[WARN] no baseline at {missing}" in line for line in lines)
    assert lines[-1].startswith(f"[WARN] compare: no baseline at {missing}")

    # Missing baseline still returns exit code 1 when Check=FAIL.
    res_bad = tmp_path / "bad.csv"
    write_table(res_bad, [row("div", Check="FAIL", MaxULP="5")])
    code, out = run_compare(
        monkeypatch, capsys, "--results", str(res_bad), "--baseline", str(missing)
    )
    assert code == 1
    assert out.strip().splitlines()[-1].startswith("[FAIL] compare:")

    # Without --baseline or --baseline-dir, accuracy-only mode reports OK.
    code, out = run_compare(monkeypatch, capsys, "--results", str(res_ok))
    assert code == 0
    assert out.strip().splitlines()[-1].startswith("[OK] compare: 1 cells")


def test_latency_regression_affects_verdict(tmp_path, monkeypatch, capsys):
    base = tmp_path / "base.csv"
    slower = tmp_path / "slower.csv"
    warn_slower = tmp_path / "warn_slower.csv"
    write_table(base, [row("div", **{"clk/ev": "10.0"})])
    write_table(slower, [row("div", **{"clk/ev": "20.0"})])
    write_table(warn_slower, [row("div", **{"clk/ev": "11.5"})])

    code, out = run_compare(
        monkeypatch, capsys, "--results", str(slower), "--baseline", str(base)
    )
    assert code == 1
    assert "lat +100.0%" in out
    assert out.strip().splitlines()[-1].startswith("[FAIL] compare:")

    code, out = run_compare(
        monkeypatch, capsys, "--results", str(warn_slower), "--baseline", str(base)
    )
    assert code == 0
    assert "lat +15.0%" in out
    assert out.strip().splitlines()[-1].startswith("[WARN] compare:")


def test_store_requires_baseline_dir(tmp_path, monkeypatch, capsys):
    res = tmp_path / "res.csv"
    write_table(res, [row("div")])
    with pytest.raises(SystemExit):
        run_compare(
            monkeypatch,
            capsys,
            "--results",
            str(res),
            "--baseline",
            str(res),
            "--store",
        )


def test_find_cuda_tool_falls_back_to_cuda_path(tmp_path, monkeypatch):
    bindir = tmp_path / "cuda" / "bin"
    bindir.mkdir(parents=True)
    tool = bindir / "cuobjdump"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)

    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "cuda"))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    assert fpemu_table.find_cuda_tool("cuobjdump") == str(tool)
