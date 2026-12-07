# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check source-built benchmark families through their actual launch path.

Three blocks expose accidentally shared tile origins. Poisoned direct and
16-node graph outputs must match independent NumPy references; the runner
also checks output tails and unchanged inputs. No timing is performed.
"""

import importlib
import shutil
from types import SimpleNamespace

import cutlass
import numpy as np
import pytest
from cutlass import cute

from cuda.bindings import driver
from tests.runtime_support import cutlass_dtype, device_array
from tests.support.paths import PACKAGE_ROOT, REPO_ROOT

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]

_OPERATIONS = (
    "load",
    "store",
    "sum",
    "exclusive_sum",
    "reduce_batched",
    "exchange",
    "shuffle",
    "merge_sort_pairs",
    "histogram",
    "topk_max_pairs",
    "radix_sort_pairs",
    "radix_rank_keys",
    "adjacent_difference",
    "discontinuity",
    "run_length_decode",
    "run_length_decode_into",
)


@pytest.fixture(autouse=True)
def source_benchmark_headers(monkeypatch):
    """Match the native baseline's checkout headers in installed-wheel CI."""
    monkeypatch.setenv("CUDA_COOP_CUTLASS_CCCL_ROOT", str(REPO_ROOT))


@pytest.mark.parametrize("provider", ("cub", "cutlass"))
@pytest.mark.parametrize("operation", _OPERATIONS)
def test_source_benchmark_family(monkeypatch, tmp_path, provider, operation):
    pytest.importorskip("cuda.core", reason="benchmark launch dependency")
    if provider == "cub" and shutil.which("nvcc") is None:
        pytest.skip("the native benchmark baseline requires nvcc")
    monkeypatch.syspath_prepend(str(PACKAGE_ROOT / "benchmarks"))
    cases = importlib.import_module("_cases")
    runner = importlib.import_module("run")
    case = next(
        case for case in cases.all_cases() if case.operation == operation
    )
    cutlass.cuda.initialize_cuda_context()
    stream = runner.checked(driver.cuStreamCreate(1))
    state = SimpleNamespace(
        get_int64=lambda axis: {"Blocks": 3, "Launches": 16}[axis],
        get_device=lambda: int(runner.checked(driver.cuCtxGetDevice())),
        get_stream=lambda: SimpleNamespace(addressof=lambda: int(stream)),
        add_element_count=lambda *args: None,
        add_summary=lambda *args: None,
    )
    args = SimpleNamespace(
        provider=provider,
        timing="cold",
        validate_only=True,
        export_inputs=False,
    )
    try:
        result = runner.run_case(state, case, args, tmp_path)
    finally:
        runner.checked(driver.cuStreamDestroy(stream))
    assert result["correct"]
    assert result["kernel"]["grid"] == [3, 1, 1]
    assert result["kernel"]["block"] == [case.threads, 1, 1]


def test_case_inputs_distinguish_tiles(monkeypatch):
    """Inputs must expose kernels that read or write the wrong tile or bin."""
    monkeypatch.syspath_prepend(str(PACKAGE_ROOT / "benchmarks"))
    cases = importlib.import_module("_cases")
    blocks = 3
    for case in cases.all_cases():
        inputs, expected = cases.make_arrays(case, blocks)
        per_block = expected["output"].reshape(blocks, -1)
        assert not np.array_equal(per_block[0], per_block[1]), case.name
        assert not np.array_equal(per_block[1], per_block[2]), case.name
        if (
            case.operation == "discontinuity"
            and case.options["mode"] == "heads_and_tails"
        ):
            aux_blocks = expected["output_aux"].reshape(blocks, -1)
            assert not np.array_equal(aux_blocks[0], aux_blocks[1]), case.name
        if case.operation == "histogram":
            counts = per_block[:, : case.options["bins"]]
            assert len(np.unique(counts[0])) > 1, case.name
            for shift in range(1, case.options["bins"]):
                assert not np.array_equal(
                    np.roll(counts[0], shift), counts[0]
                ), case.name
        elif case.operation.startswith("merge_sort"):
            groups = inputs["input"].reshape(blocks * case.groups_per_block, -1)
            for group in groups:
                assert len(np.unique(group)) == group.size, case.name
            assert len(np.unique(groups)) == groups.size, case.name


def test_run_case_rejects_unaddressable_grids(monkeypatch, tmp_path):
    """Both providers index with 32-bit integers; reject larger grids."""
    monkeypatch.syspath_prepend(str(PACKAGE_ROOT / "benchmarks"))
    cases = importlib.import_module("_cases")
    runner = importlib.import_module("run")
    case = max(cases.all_cases(), key=lambda case: case.threads * case.items)
    blocks = 2**20
    assert blocks * case.threads * case.items > 2**31 - 1
    state = SimpleNamespace(
        get_int64=lambda axis: {"Blocks": blocks, "Launches": 1}[axis]
    )
    with pytest.raises(ValueError, match="exceed 2\\^31 - 1 elements"):
        runner.run_case(state, case, SimpleNamespace(), tmp_path)

    rld_case = cases.BenchmarkCase(
        "block128_run_length_decode_into_int32_i16",
        "run_length_decode_into",
        items=16,
    )
    rld_blocks = 2**19
    assert rld_blocks * rld_case.threads * rld_case.items <= 2**31 - 1
    assert 2 * rld_blocks * rld_case.threads * rld_case.items > 2**31 - 1
    rld_state = SimpleNamespace(
        get_int64=lambda axis: {"Blocks": rld_blocks, "Launches": 1}[axis]
    )
    with pytest.raises(ValueError, match="exceed 2\\^31 - 1 elements"):
        runner.run_case(rld_state, rld_case, SimpleNamespace(), tmp_path)


def test_runner_cli_and_header_root_resolution(monkeypatch, tmp_path):
    """Forward NVBench's --list flag and honor CUDA_COOP_CUTLASS_CCCL_ROOT."""
    monkeypatch.syspath_prepend(str(PACKAGE_ROOT / "benchmarks"))
    runner = importlib.import_module("run")
    kernels = importlib.import_module("_kernels")

    parser = runner._build_parser()
    args, nvbench_args = parser.parse_known_args(["--list"])
    assert not args.list_cases
    assert nvbench_args == ["--list"]
    args, nvbench_args = parser.parse_known_args(["--list-cases"])
    assert args.list_cases
    assert nvbench_args == []

    override = tmp_path / "custom-cccl"
    monkeypatch.setenv("CUDA_COOP_CUTLASS_CCCL_ROOT", str(override))
    assert kernels._resolve_cccl_root() == override


@pytest.mark.parametrize("raise_failure", (True, False))
def test_release_all_attempts_every_release(monkeypatch, raise_failure):
    """A failed release must not skip the others or mask the first error."""
    monkeypatch.syspath_prepend(str(PACKAGE_ROOT / "benchmarks"))
    runner = importlib.import_module("run")
    calls = []

    def release(name, error=None):
        def run():
            calls.append(name)
            if error is not None:
                raise error

        return run

    first = RuntimeError("first release failure")
    releases = [
        release("graph", first),
        release("kernel", RuntimeError("second release failure")),
        release("memory"),
    ]
    if raise_failure:
        with pytest.raises(RuntimeError) as raised:
            runner._release_all(releases, raise_failure=True)
        assert raised.value is first
    else:
        runner._release_all(releases, raise_failure=False)
    assert calls == ["graph", "kernel", "memory"]


def test_capture_failure_recovers_stream(monkeypatch, tmp_path):
    """A failed callback must not leave later cases trapped in capture mode."""
    pytest.importorskip("cuda.core", reason="benchmark launch dependency")
    monkeypatch.syspath_prepend(str(PACKAGE_ROOT / "benchmarks"))
    kernels = importlib.import_module("_kernels")
    runner = importlib.import_module("run")
    cases = importlib.import_module("_cases")
    case = next(case for case in cases.all_cases() if case.operation == "sum")
    cutlass.cuda.initialize_cuda_context()
    stream = runner.checked(driver.cuStreamCreate(1))

    def fail():
        raise RuntimeError("deliberate capture callback failure")

    state = SimpleNamespace(
        get_int64=lambda axis: {"Blocks": 3, "Launches": 16}[axis],
        get_device=lambda: int(runner.checked(driver.cuCtxGetDevice())),
        get_stream=lambda: SimpleNamespace(addressof=lambda: int(stream)),
        add_element_count=lambda *args: None,
        add_summary=lambda *args: None,
    )
    args = SimpleNamespace(
        provider="cutlass",
        timing="cold",
        validate_only=True,
        export_inputs=False,
    )
    try:
        with pytest.raises(RuntimeError, match="deliberate capture"):
            kernels.capture(stream, fail)
        status = runner.checked(driver.cuStreamIsCapturing(stream))
        assert (
            status == driver.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
        )
        result = runner.run_case(state, case, args, tmp_path)
        assert result["correct"]
    finally:
        runner.checked(driver.cuStreamDestroy(stream))


@pytest.mark.parametrize("route", ("0", "1"))
def test_compiler_route_parameter_binding(tmp_path, route):
    """Both compiler routes must preserve results after exporting a cubin.

    A fresh interpreter is necessary because CuTe caches compiler environment
    options. The extension route can remove the unused auxiliary input.
    """
    import json
    import os
    import subprocess
    import sys

    pytest.importorskip("cuda.bench", reason="benchmark runner dependency")
    artifacts = tmp_path / "artifacts"
    environment = dict(os.environ, CUTE_DSL_USE_EXTENSION_COMPILER=route)
    environment["PYTHONPATH"] = (
        str(PACKAGE_ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    )
    command = [
        sys.executable,
        str(PACKAGE_ROOT / "benchmarks" / "run.py"),
        "-d",
        "0",
        "--provider",
        "cutlass",
        "--case",
        "block128_load_int32_i4_direct",
        "--blocks",
        "3",
        "--launches",
        "1",
        "16",
        "--validate-only",
        "--artifacts",
        str(artifacts),
    ]
    completed = subprocess.run(
        command, env=environment, capture_output=True, text=True, timeout=120
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    receipt = json.loads((artifacts / "qualification.json").read_text())
    assert receipt["errors"] == []
    assert len(receipt["results"]) == 2
    for result in receipt["results"]:
        assert result["correct"] and result["source_launch_checked"]
        metadata = result["kernel"]
        assert metadata["compiler_route"] == (
            "extension" if route == "1" else "legacy"
        )
        assert metadata["abi"] == [
            parameter["binding"] for parameter in metadata["parameter_layout"]
        ]
        assert metadata["parameter_layout_source"] == "captured driver launch"


@pytest.mark.parametrize(
    "dtype", (np.int8, np.int16, np.int32, np.int64, np.float32, np.float64)
)
def test_per_thread_seed(monkeypatch, dtype):
    """Mirror seeds must differ within a warp, as CUB's seeds do.

    Uniform seeds let the compiler fold warp shuffles. Floating-point seeds
    must have both signs and magnitudes in [0.5, 2.0), so sums stay finite.
    """
    monkeypatch.syspath_prepend(str(PACKAGE_ROOT / "benchmarks"))
    device_side = importlib.import_module("_device_side")
    with pytest.raises(TypeError, match="Unsupported device-side seed type"):
        device_side.generate_per_thread_data(cutlass.Float16)
    value_type = cutlass_dtype(dtype)
    threads = 256

    @cute.kernel
    def kernel(output: cute.Pointer):
        tensor = cute.make_tensor(output, cute.make_layout(threads))
        tensor[cute.arch.thread_idx()[0]] = (
            device_side.generate_per_thread_data(value_type)
        )

    @cute.jit
    def launch(output: cute.Pointer):
        kernel(output).launch(grid=(1, 1, 1), block=(threads, 1, 1))

    values = np.zeros(threads, dtype)
    with device_array(values) as output:
        launch(output)
    for warp in values.reshape(-1, 32):
        assert len(np.unique(warp)) > 1
    if values.dtype.kind == "f":
        assert np.all((np.abs(values) >= 0.5) & (np.abs(values) < 2.0))
        assert (values < 0).any() and (values > 0).any()


@pytest.mark.parametrize(
    ("script", "entry", "strings", "ints"),
    [
        ("warp_reduce_sum.py", "bench_warp_reduce_sum", {"T{ct}": "I32"}, {}),
        ("warp_reduce_min.py", "bench_warp_reduce_min", {"T{ct}": "F32"}, {}),
        (
            "block_reduce_sum.py",
            "bench_block_reduce_sum",
            {
                "T{ct}": "I32",
                "Algorithm{ct}": "BLOCK_REDUCE_RAKING",
                "Mode": "throughput",
            },
            {"BlockSize": 128},
        ),
    ],
)
def test_device_side_reduce_mirrors(monkeypatch, script, entry, strings, ints):
    """Compile, occupancy-size, and launch each standalone CUB reduce mirror."""
    import runpy

    monkeypatch.syspath_prepend(str(PACKAGE_ROOT / "benchmarks"))
    runner = importlib.import_module("run")
    module = runpy.run_path(
        str(PACKAGE_ROOT / "benchmarks" / "reduce" / script)
    )
    cutlass.cuda.initialize_cuda_context()
    device = runner.checked(driver.cuCtxGetDevice())
    stream = runner.checked(driver.cuStreamCreate(1))
    launched = 0

    def exec_once(launcher_fn, *, batched=False):
        nonlocal launched
        assert not batched
        launcher_fn(None)
        runner.checked(driver.cuStreamSynchronize(stream))
        launched += 1

    state = SimpleNamespace(
        get_string=strings.__getitem__,
        get_int64=ints.__getitem__,
        get_device=lambda: int(device),
        get_stream=lambda: SimpleNamespace(addressof=lambda: int(stream)),
        skip=lambda reason: pytest.fail(f"Unexpected mirror skip: {reason}"),
        exec=exec_once,
    )
    try:
        module[entry](state)
    finally:
        runner.checked(driver.cuStreamDestroy(stream))
    assert launched == 1


@pytest.mark.parametrize(
    ("flags", "expected_code", "expected_output"),
    [
        (["--axis", "T{ct}=F32"], 1, "Benchmark states failed:"),
        (["--axis", "T{ct}=I8"], 0, "intentional skip"),
        (["--list"], 0, "T{ct}"),
    ],
)
def test_mirror_exit_status(flags, expected_code, expected_output):
    """Check the mirror's exit status with NVBench, before any kernel launch."""
    import subprocess
    import sys

    pytest.importorskip("cuda.bench", reason="benchmark runner dependency")
    probe = """
import runpy
import _device_side

def callback(state, *args, **kwargs):
    if state.get_string("T{ct}") == "I8":
        state.skip("intentional skip")
        return
    raise RuntimeError("deliberate callback failure")

_device_side.run_device_side_benchmark = callback
runpy.run_path("reduce/warp_reduce_sum.py", run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, "-d", "0", *flags],
        cwd=PACKAGE_ROOT / "benchmarks",
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = result.stdout + result.stderr
    assert result.returncode == expected_code, output
    assert expected_output in output
