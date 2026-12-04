# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Unit tests of fp_sweep_baseline.py: the cells it picks from a table and the header it writes.

pytest -q libcudacxx/benchmarks/fp/tests
"""

import csv
import sys

import fp_sweep_baseline

COLS = ["Func", "Family", "Type", "Accuracy", "u2", "Check"]


def row(func, family, typ, acc, u2):
    return {
        "Func": func,
        "Family": family,
        "Type": typ,
        "Accuracy": acc,
        "u2": u2,
        "Check": "PASS",
    }


def test_entries_take_u2_of_every_pair_cell_that_has_one():
    rows = [
        row("sin", "trig", "fp64mp2", "mid", "0.9"),
        row("sin", "trig", "fp32mp2", "high", "1.2"),
        row("add", "arith", "fp32mp2", "low", "2.446"),
        row("add", "arith", "fp64mp2", "low", "-"),  # measured against double: no entry
        row("add", "arith", "fp64", "-", "-"),  # a reference row: skipped
    ]
    assert fp_sweep_baseline.entries(rows) == [
        ("arith", "add", "fp32mp2", "low", 2.446),
        ("trig", "sin", "fp32mp2", "high", 1.2),
        ("trig", "sin", "fp64mp2", "mid", 0.9),
    ]


def test_render_and_main(tmp_path, monkeypatch, capsys):
    table = tmp_path / "fpmp.csv"
    with open(table, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerow(row("add", "arith", "fp32mp2", "mid", "2.446"))
        w.writerow(row("add", "arith", "fp64mp2", "mid", "0.5"))
    out = tmp_path / "baseline.h"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fp_sweep_baseline.py",
            "--table",
            str(table),
            "--out",
            str(out),
            "--source",
            "main abc, GPU",
            "--log2-samples-fp128",
            "15",
        ],
    )
    assert fp_sweep_baseline.main() == 0
    text = out.read_text()
    assert "baseline_log2_samples       = 20" in text
    assert "baseline_log2_samples_fp128 = 15" in text
    assert 'baseline_source = "main abc, GPU"' in text
    assert '{"add", "fp32mp2", "mid", 2.446},' in text
    assert '{"add", "fp64mp2", "mid", 0.5},' in text
    assert text.count("  // arith\n") == 1
    assert text.rstrip().endswith("#endif // TEST_FPMP_ACCURACY_SWEEP_BASELINE_H")
    assert "}};" not in text and "};\n} // namespace fpmp_sweep" in text
    # a long source string is laid out as clang-format would wrap it
    assert fp_sweep_baseline.source_line("x" * 100).startswith(
        "inline constexpr const char* baseline_source =\n  "
    )
    assert (
        fp_sweep_baseline.source_line("short")
        == 'inline constexpr const char* baseline_source = "short";'
    )
    assert "2 cells (fp32mp2, fp64mp2)" in capsys.readouterr().out
