# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run every example program as a reader would and check what it prints."""

from __future__ import annotations

import runpy

import pytest

from ...backends.tile_python.support.e2e import (
    configure_e2e_environment,
    import_e2e_modules,
)
from ...support.paths import PACKAGE_ROOT

pytestmark = [
    pytest.mark.backend_tile_python,
    pytest.mark.runtime,
    pytest.mark.gpu,
]

EXAMPLES = sorted(
    path
    for path in (PACKAGE_ROOT / "examples").glob("*.py")
    if path.name != "__init__.py"
)

# The last line each program prints, after it has checked its own results.
# The documentation quotes these lines.
PRINTED = {
    "block_scan": "[[0, 0, 1, 3], [0, 256, 513, 771]]",
    "mma_topk": "Checked 8 scores and column indices for each of 16 rows.",
    "scan": "[0, 0, 1, 3, 6, 10]",
}


def test_every_example_has_an_expected_line():
    assert {path.stem for path in EXAMPLES} == PRINTED.keys()


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda path: path.stem)
def test_cuda_coop_tile_documented_example(example, monkeypatch, capsys):
    configure_e2e_environment(monkeypatch)
    import_e2e_modules()
    runpy.run_path(str(example), run_name="__main__")
    printed = capsys.readouterr().out.splitlines()
    assert printed and printed[-1] == PRINTED[example.stem]
