# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The C++ example programs that the Tile documentation includes or links."""

from __future__ import annotations

from ...support import example_output


def example_programs(repo):
    """Complete C++ programs that the documentation includes or links.

    Each one checks its own results and prints a line that starts with PASS.
    """

    examples = repo / "tile/cpp/examples"
    return sorted(examples.glob("*.cu")) + sorted(examples.glob("*/*.cu"))


def example_cases(repo):
    """One case for each program: its name, its source and its last line."""

    programs = example_programs(repo)
    stems = {program.stem for program in programs}
    assert stems == example_output.CPP.keys(), (
        "tile/cpp/examples and example_output.CPP differ: "
        f"{sorted(stems ^ example_output.CPP.keys())}"
    )
    return [
        {
            "name": f"{program.stem}_example",
            "source": program.read_text(encoding="utf-8"),
            "prints": example_output.CPP[program.stem],
        }
        for program in programs
    ]


def verify(case, stdout):
    """The program's last line is the one recorded for it."""

    printed = stdout.splitlines()
    if not printed or printed[-1] != case["prints"]:
        raise AssertionError(
            f"{case['name']} printed {printed[-1:]}, not {case['prints']!r}"
        )
