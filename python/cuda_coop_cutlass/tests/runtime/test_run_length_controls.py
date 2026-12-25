# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check decoding traps, scratch limits, wrapper inlining, and scratch races.

Trap cases run in separate processes because a device trap leaves the CUDA
context unusable. Successful host checks precede final-code inspection.
Compute-sanitizer coverage is opt-in and limited to two reuse profiles.
"""

import os
import re
import subprocess
import sys

import pytest
from cuda.pathfinder import find_nvidia_binary_utility
from cutlass.base_dsl.common import DSLRuntimeError
from cutlass.base_dsl.compiler import DumpDir, KeepCUBIN

import cuda.coop.cutlass as cutlass_coop
from tests.runtime.test_run_length import _run
from tests.support.paths import TESTS_ROOT

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@pytest.mark.parametrize(
    "arguments",
    (
        "invalid='negative', length_dtype=np.int64",
        "invalid='negative-after-zero', length_dtype=np.int32",
        "invalid='overflow'",
        "invalid='sparse-overflow'",
        "invalid='wide-overflow'",
        "offset=-1, control_type=cutlass.Int64",
        "bulk=True, offset=-1, control_type=cutlass.Int64",
        "bulk=True, offset=(1 << 64) - 1",
        "bulk=True, capacity=32",
    ),
)
def test_invalid_runtime_controls_trap(arguments):
    """Reject invalid lengths, offsets, and capacity in child processes.

    Cases include negative lengths, including after leading zero lengths, and
    sums above the Uint32 total limit. Window and destination offsets must
    not be negative. Bulk decoding also rejects offsets beyond the destination
    and destinations too small for the stream. A nonzero exit must include a
    CUDA trap or launch error. No check reads the destination after failure.
    """

    script = (
        "import sys, types\n"
        f"sys.path[:] = {sys.path!r}\n"
        "tests = types.ModuleType('tests')\n"
        f"tests.__path__ = {[str(TESTS_ROOT)]!r}\n"
        "sys.modules['tests'] = tests\n"
        "import cuda.coop.cutlass as cutlass_coop\n"
        f"assert cutlass_coop.__file__ == {cutlass_coop.__file__!r}\n"
        "import cutlass, numpy as np\n"
        "from tests.runtime.test_run_length import _run\n"
        f"_run({arguments})\n"
        "raise AssertionError('invalid RLD call did not trap')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode != 0, output
    assert any(
        error in output
        for error in (
            "ILLEGAL_INSTRUCTION",
            "LAUNCH_FAILED",
            "illegal instruction",
            "launch failed",
            "CUDA Driver call failed: 715",
            "CUDA Driver call failed: 719",
        )
    ), output


def test_undersized_storage():
    with pytest.raises((ValueError, DSLRuntimeError), match="capacity"):
        _run(sharing="shared", storage_bytes=1)


@pytest.mark.parametrize("bulk", (False, True))
@pytest.mark.parametrize("zero_pattern", ("tail", "interior"))
def test_final_cubin(tmp_path, bulk, zero_pattern):
    """Check that each generated window or bulk wrapper is fully inlined.

    After successful execution, the retained SASS must contain no generated
    Run Length Decode wrapper symbol or generic LD/ST. Compiler shuffle
    helpers and calls within the kernel control flow may remain.
    """

    tool = find_nvidia_binary_utility("cuobjdump")
    if tool is None:
        pytest.skip("cuobjdump is required for final linked code inspection")
    _run(
        bulk=bulk,
        zero_pattern=zero_pattern,
        compile_options=(KeepCUBIN(True), DumpDir(str(tmp_path))),
    )
    cubins = list(tmp_path.rglob("*.cubin"))
    assert cubins
    for cubin in cubins:
        sass = subprocess.check_output(
            [tool, "--dump-sass", str(cubin)], text=True
        )
        assert "cuda_coop_cutlass_run_length_" not in sass
        assert re.search(r"\b(?:LD|ST)(?:\.[A-Z0-9_]+)*\b", sass) is None


def test_scratch_reuse_racecheck():
    """Run two scratch-reuse profiles under opt-in race detection.

    Shared window storage uses automatic barriers. Exclusive bulk storage uses
    manual barriers. Each profile repeats three times in a child process, and
    the sanitizer must report zero hazards as well as a successful exit.
    """

    if os.environ.get("CUDA_COOP_CUTLASS_RUN_RACECHECK") != "1":
        pytest.skip(
            "set CUDA_COOP_CUTLASS_RUN_RACECHECK=1 to run compute-sanitizer"
        )
    tool = find_nvidia_binary_utility("compute-sanitizer")
    if tool is None:
        pytest.skip("compute-sanitizer is required")
    script = (
        "import sys, types\n"
        f"sys.path[:] = {sys.path!r}\n"
        "tests = types.ModuleType('tests')\n"
        f"tests.__path__ = {[str(TESTS_ROOT)]!r}\n"
        "sys.modules['tests'] = tests\n"
        "import cuda.coop.cutlass as cutlass_coop\n"
        f"assert cutlass_coop.__file__ == {cutlass_coop.__file__!r}\n"
        "from tests.runtime.test_run_length import _run\n"
        "_run(bulk=False, repeats=3, sharing='shared')\n"
        "_run(bulk=True, repeats=3, sharing='exclusive', auto_sync=False)\n"
    )
    completed = subprocess.run(
        [
            tool,
            "--tool",
            "racecheck",
            "--error-exitcode",
            "86",
            sys.executable,
            "-I",
            "-B",
            "-c",
            script,
        ],
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "RACECHECK SUMMARY: 0 hazards" in completed.stdout + completed.stderr
