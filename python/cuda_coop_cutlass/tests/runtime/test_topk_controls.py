# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check TopK scratch lifetime, count traps, and compiler recovery.

The shared runtime harness checks numerical selection and pair identity.
These cases vary scratch policy, isolate traps in child processes, and
inspect linked code after successful execution. A mixed-operation loop
also checks that one allocation can serve four provider call sites.
"""

import re
import subprocess
import sys
from dataclasses import replace

import cutlass
import numpy as np
import pytest
from cuda.pathfinder import find_nvidia_binary_utility
from cutlass import cute
from cutlass.base_dsl.common import DSLRuntimeError, get_current_env_manager
from cutlass.base_dsl.compiler import DumpDir, KeepCUBIN

import cuda.coop.cutlass as coop
from cuda.coop.cutlass._compiler import _bundle, _cache
from tests.runtime.test_topk import _run
from tests.runtime_support import device_array
from tests.support.paths import TESTS_ROOT

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@pytest.mark.parametrize("sharing", ("shared", "exclusive"))
@pytest.mark.parametrize("auto_sync", (False, True))
def test_scratch_reuse(sharing, auto_sync):
    """Reuse scratch for chained selections across three runtime iterations.

    Shared and exclusive policies must support repeated call sites. With
    automatic synchronization disabled, the harness inserts explicit barriers
    between operations and before the next iteration.
    """

    _run(
        reuse=True,
        valid_items=91,
        sharing=sharing,
        auto_sync=auto_sync,
        alignment=128,
        chain=True,
    )


@pytest.mark.parametrize("sharing", ("shared", "exclusive"))
def test_alignment_minimum(sharing):
    """Treat requested alignment as a minimum for the native scratch layout.

    A large capacity isolates alignment from size. Repeated selection must
    succeed even when the descriptor requests only one-byte alignment.
    """

    _run(reuse=True, sharing=sharing, capacity=16384, alignment=1)


@pytest.mark.parametrize("k,count", ((0, 128), (17, 0), (0, 0)))
def test_empty_selection_reuse(k, count):
    """Reuse scratch when k or the valid input count makes the result empty.

    The harness observes no result items in these cases. Its input checks and
    repeated calls still exercise preservation and scratch lifetime.
    """

    _run(reuse=True, sharing="shared", k=k, valid_items=count)


def test_undersized_storage():
    with pytest.raises((ValueError, DSLRuntimeError), match="capacity"):
        _run(sharing="shared", capacity=1)


@pytest.mark.parametrize("name", ("k", "valid_items"))
@pytest.mark.parametrize("value", (-1, 129, 1 << 32))
def test_invalid_runtime_counts_trap(name, value):
    """Run each invalid-count case in a child process.

    A device trap leaves the process's CUDA context unusable. Both counts
    arrive as Int64. The value 2**32 would narrow to zero, a valid count, if
    converted to int before validation. Each child must fail with a CUDA trap
    or launch error, so an unrelated Python error cannot pass.
    """

    args = {"k": 17, "valid_items": 91}
    args[name] = value
    script = (
        "import sys, types\n"
        f"sys.path[:] = {sys.path!r}\n"
        "tests = types.ModuleType('tests')\n"
        f"tests.__path__ = {[str(TESTS_ROOT)]!r}\n"
        "sys.modules['tests'] = tests\n"
        "import cuda.coop.cutlass as coop\n"
        f"assert coop.__file__ == {coop.__file__!r}\n"
        "from tests.runtime.test_topk import _run\n"
        f"_run(k={args['k']}, valid_items={args['valid_items']})\n"
        "raise AssertionError('invalid count did not trap')\n"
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


@pytest.mark.parametrize("sharing", ("shared", "exclusive"))
@pytest.mark.parametrize("auto_sync", (False, True))
def test_ordered_scratch_reuse(sharing, auto_sync):
    """Reuse caller scratch across sorted lowest-index selection calls."""

    _run(
        reuse=True,
        valid_items=91,
        sharing=sharing,
        auto_sync=auto_sync,
        alignment=128,
        sorted_flag=True,
        tie_break="lowest_index",
    )


@pytest.mark.parametrize(
    "pairs,mode,sorted_flag,tie_break",
    (
        (False, "min", False, "any"),
        (False, "max", False, "any"),
        (True, "min", False, "any"),
        (True, "max", False, "any"),
        (False, "min", True, "any"),
        (True, "max", True, "any"),
        (True, "min", False, "lowest_index"),
        (True, "max", True, "lowest_index"),
    ),
)
def test_final_cubin(tmp_path, pairs, mode, sorted_flag, tie_break):
    """Check wrapper inlining after selection passes its host checks.

    Retained SASS must contain no TopK wrapper symbol or generic LD/ST. Calls
    within the kernel control flow may remain. These checks make no claim
    about resource use or barrier counts.
    """

    tool = find_nvidia_binary_utility("cuobjdump")
    if tool is None:
        pytest.skip("cuobjdump is required for final linked code inspection")
    _run(
        pairs=pairs,
        mode=mode,
        valid_items=91,
        sorted_flag=sorted_flag,
        tie_break=tie_break,
        compile_options=(KeepCUBIN(True), DumpDir(str(tmp_path))),
    )
    cubins = list(tmp_path.rglob("*.cubin"))
    assert cubins
    for cubin in cubins:
        sass = subprocess.check_output(
            [tool, "--dump-sass", str(cubin)], text=True
        )
        assert "cuda_coop_cutlass_topk_" not in sass
        assert re.search(r"\b(?:LD|ST)(?:\.[A-Z0-9_]+)*\b", sass) is None


@pytest.mark.parametrize("failure", ("compile", "link"))
def test_provider_failure_retry(monkeypatch, tmp_path, failure):
    """Check that compile or link failure leaves no active compiler context.

    One injection fails provider compilation directly. The other compiles real
    provider code, then substitutes malformed LTO IR to force a link failure.
    The CuTe environment manager must be cleared. A later unpatched
    invocation must pass all host checks.
    """

    original = _bundle.compile_bundle_source_with_layouts
    malformed = tmp_path / "malformed-topk.ltoir"
    malformed.write_bytes(b"not NVIDIA LTO IR\n")
    attempted = []

    def fail(*args, **kwargs):
        attempted.append(True)
        if failure == "compile":
            raise RuntimeError("injected TopK provider compilation failure")
        compiled = original(*args, **kwargs)
        _cache.add_managed_bundle_path(str(malformed))
        return replace(compiled, path=str(malformed))

    with monkeypatch.context() as patch:
        patch.setattr(_bundle, "compile_bundle_source_with_layouts", fail)
        with pytest.raises(Exception) as caught:
            _run(valid_items=91)
    assert attempted
    message = str(caught.value).lower()
    assert any(
        token in message
        for token in ("compile", "compilation", "link", "lto", "nvvm")
    ), message
    assert get_current_env_manager() is None
    _run(valid_items=91)


def test_load_topk_sort_store_loop():
    """Share one scratch allocation across four operations and runtime tiles.

    TopK produces an unordered prefix. MergeSort receives only that prefix and
    an out-of-bounds sentinel; Store writes only the selected items. The host
    checks the smallest keys in order and untouched output tails in each tile.
    """

    threads, items_per_thread, tiles, selected = 32, 2, 4, 11
    tile = threads * items_per_thread

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        output: cute.Pointer,
        repeats: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        scratch = coop.TempStorage(alignment=128, auto_sync=True)
        group = coop.this_block()
        for index in range(repeats):
            data = coop.load(
                group,
                source,
                items_per_thread=items_per_thread,
                offset=index * tile,
                algorithm="transpose",
                temp_storage=scratch,
            )
            chosen = coop.topk_min_keys(
                group, data, k=selected, temp_storage=scratch
            )
            ordered = coop.merge_sort_keys(
                group,
                chosen,
                valid_items=selected,
                oob_default=(1 << 31) - 1,
                temp_storage=scratch,
            )
            coop.store(
                group,
                output,
                ordered,
                offset=index * tile,
                valid_items=selected,
                algorithm="transpose",
                temp_storage=scratch,
            )

    @cute.jit
    def launch(
        source: cute.Pointer,
        output: cute.Pointer,
        repeats: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, output, repeats, items_per_thread).launch(
            grid=1, block=threads
        )

    source = np.random.default_rng(24).integers(
        -101, 102, size=tile * tiles, dtype=np.int32
    )
    observed = np.full_like(source, -999)
    with device_array(source) as src, device_array(observed) as out:
        compiled = cute.compile(
            launch, src, out, cutlass.Int32(tiles), items_per_thread
        )
        compiled(src, out, cutlass.Int32(tiles))
    for start in range(0, tile * tiles, tile):
        np.testing.assert_array_equal(
            observed[start : start + selected],
            np.sort(source[start : start + tile])[:selected],
        )
        np.testing.assert_array_equal(
            observed[start + selected : start + tile], -999
        )
