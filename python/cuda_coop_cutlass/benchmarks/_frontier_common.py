# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Shared helpers for standalone and application-proxy NVBench benchmarks."""

import argparse
import ctypes
import os
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from cuda.bindings import driver


def checked(result):
    """Unwrap a CUDA Driver API tuple and raise on non-zero status."""
    if int(result[0]):
        raise RuntimeError(f"CUDA Driver call failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


def extract_option(argv, flag, choices, default):
    """Parse one benchmark-specific CLI flag and preserve NVBench arguments."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(flag, choices=choices, default=default)
    parsed, remaining = parser.parse_known_args(argv[1:])
    attr = flag.lstrip("-").replace("-", "_")
    return getattr(parsed, attr), [argv[0], *remaining]


def alloc_device_array(stack: ExitStack, host_array: np.ndarray, guard=256):
    """Allocate device memory seeded from ``host_array`` and free on exit."""
    ptr = checked(driver.cuMemAlloc(host_array.nbytes + guard))
    stack.callback(lambda p=ptr: checked(driver.cuMemFree(p)))
    checked(driver.cuMemcpyHtoD(ptr, host_array.ctypes.data, host_array.nbytes))
    return ptr


def copy_device_array(ptr, template: np.ndarray) -> np.ndarray:
    """Copy device memory into a fresh NumPy array matching ``template``."""
    out = np.empty_like(template)
    checked(driver.cuMemcpyDtoH(out.ctypes.data, ptr, out.nbytes))
    return out


def capture_graph(stack: ExitStack, stream, launch_fn, launches: int):
    """Capture ``launches`` back-to-back invocations into a CUDA graph."""
    checked(
        driver.cuStreamBeginCapture(
            stream,
            driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
    )
    try:
        for _ in range(launches):
            launch_fn()
    except BaseException:
        ended = driver.cuStreamEndCapture(stream)
        if int(ended[0]) == 0 and int(ended[1]) != 0:
            checked(driver.cuGraphDestroy(ended[1]))
        raise
    graph = checked(driver.cuStreamEndCapture(stream))
    stack.callback(lambda g=graph: checked(driver.cuGraphDestroy(g)))
    graph_exec = checked(driver.cuGraphInstantiate(graph, 0))
    stack.callback(lambda ge=graph_exec: checked(driver.cuGraphExecDestroy(ge)))
    return graph_exec


def device_compute_capability(device_id: int) -> tuple[int, int]:
    """Return ``(major, minor)`` compute capability for ``device_id``."""
    attr = driver.CUdevice_attribute
    major = int(
        checked(
            driver.cuDeviceGetAttribute(
                attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_id
            )
        )
    )
    minor = int(
        checked(
            driver.cuDeviceGetAttribute(
                attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_id
            )
        )
    )
    return major, minor


def cccl_include_flags() -> list[str]:
    """Locate CCCL C++ headers matching the active checkout or wheel."""
    env_root = os.environ.get("CUDA_COOP_CCCL_ROOT")
    candidates = []
    if env_root:
        candidates.append(Path(env_root))
    package_dir = Path(__file__).resolve().parents[1]
    candidates.append(package_dir / "_cccl")
    candidates.append(package_dir.parents[1])
    for root in candidates:
        cub_dir = root / "cub"
        libcudacxx_dir = root / "libcudacxx" / "include"
        thrust_dir = root / "thrust"
        if (cub_dir / "cub").is_dir() and libcudacxx_dir.is_dir():
            return [
                f"-I{cub_dir}",
                f"-I{thrust_dir}",
                f"-I{libcudacxx_dir}",
            ]
    raise RuntimeError("Could not locate CCCL C++ headers for native baseline")


def compile_cpp_cubin(
    source: str, cc_major: int, cc_minor: int, workdir: Path
) -> Path:
    """Compile a CUDA C++ string to a cubin using checkout CCCL headers."""
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc = (
        str(Path(cuda_home) / "bin" / "nvcc")
        if cuda_home and (Path(cuda_home) / "bin" / "nvcc").exists()
        else shutil.which("nvcc")
    )
    if not nvcc:
        raise RuntimeError("nvcc is required for --impl/--provider cub")

    cu_path = workdir / "native_kernel.cu"
    cubin_path = workdir / "native_kernel.cubin"
    cu_path.write_text(source, encoding="utf-8")
    includes = cccl_include_flags()
    arch_candidates = [f"sm_{cc_major}{cc_minor}"]
    if (cc_major, cc_minor) in {(10, 0), (10, 3), (12, 0), (12, 1)}:
        arch_candidates.insert(0, f"sm_{cc_major}{cc_minor}a")

    last_err = ""
    for arch in arch_candidates:
        cmd = [
            nvcc,
            "-O3",
            "-std=c++17",
            f"-arch={arch}",
            "--cubin",
            *includes,
            str(cu_path),
            "-o",
            str(cubin_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return cubin_path
        last_err = proc.stderr
    raise RuntimeError(f"nvcc compilation failed:\n{last_err}")


def make_cubin_launcher(
    stack: ExitStack,
    cubin_path: Path,
    func_name: str,
    grid: int,
    block: int,
    stream,
    pointer_args: list[int],
):
    """Load ``func_name`` from ``cubin_path`` and bind pointer arguments."""
    module = checked(driver.cuModuleLoad(str(cubin_path).encode("utf-8")))
    stack.callback(lambda m=module: checked(driver.cuModuleUnload(m)))
    func = checked(
        driver.cuModuleGetFunction(module, func_name.encode("utf-8"))
    )
    c_vals = [ctypes.c_uint64(int(p)) for p in pointer_args]
    c_ptrs = (ctypes.c_void_p * len(c_vals))(
        *(ctypes.addressof(val) for val in c_vals)
    )
    params_addr = int(ctypes.addressof(c_ptrs))

    def launch(_keep=(c_vals, c_ptrs)):
        checked(
            driver.cuLaunchKernel(
                func, grid, 1, 1, block, 1, 1, 0, stream, params_addr, 0
            )
        )

    return launch


def make_topk_scores(
    tiles: int,
    tile_items: int,
    valid_items: int,
    k: int,
    distribution: str,
    seed: int = 123,
) -> np.ndarray:
    """Generate deterministic FP32 score tiles across benchmark distributions.

    Invalid tail slots ``[valid_items, tile_items)`` hold ``+FLT_MAX`` so a
    kernel that ignores ``valid_items`` fails oracle verification immediately.
    """
    rng = np.random.default_rng(seed)
    fmax = np.finfo(np.float32).max
    out = np.full((tiles, tile_items), fmax, dtype=np.float32)

    if distribution == "normal":
        out[:, :valid_items] = rng.standard_normal(
            (tiles, valid_items), dtype=np.float32
        )
        return out

    if distribution == "tied_7":
        levels = rng.integers(-3, 4, size=(tiles, valid_items))
        out[:, :valid_items] = levels.astype(np.float32)
        return out

    ranks = np.arange(valid_items, dtype=np.uint32)
    winners_bits = np.uint32(0x3F800000) + ranks
    base = winners_bits.view(np.float32).copy()
    cutoff = max(valid_items - k, 0)
    if distribution == "sign_separated":
        base[:cutoff] = -base[:cutoff]
    elif distribution == "common_prefix":
        pass
    elif distribution == "positive_separated":
        losers_bits = np.uint32(0x3D000000) + ranks[:cutoff]
        base[:cutoff] = losers_bits.view(np.float32)
    else:
        raise ValueError(f"Unsupported distribution: {distribution!r}")

    for tile in range(tiles):
        perm = rng.permutation(valid_items)
        out[tile, :valid_items] = base[perm]
    return out


def verify_topk_pairs(
    inputs: np.ndarray,
    got_scores: np.ndarray,
    got_indices: np.ndarray,
    valid_items: int,
    k: int,
) -> None:
    """Verify unsorted Top-K ``(scores, indices)`` against a host oracle."""
    tiles = inputs.shape[0]
    assert got_scores.shape == (tiles, k)
    assert got_indices.shape == (tiles, k)

    if np.any(got_indices < 0) or np.any(got_indices >= valid_items):
        raise AssertionError("Selected Top-K index out of [0, valid_items)")

    sorted_idx = np.sort(got_indices, axis=1)
    if k > 1 and np.any(sorted_idx[:, 1:] == sorted_idx[:, :-1]):
        raise AssertionError("Duplicate index selected within a Top-K tile")

    gathered = np.take_along_axis(inputs[:, :valid_items], got_indices, axis=1)
    np.testing.assert_array_equal(
        got_scores.view(np.uint32),
        gathered.view(np.uint32),
        err_msg="Selected score bits do not match input[index]",
    )

    expected_sorted = np.sort(inputs[:, :valid_items], axis=1)[:, -k:]
    observed_sorted = np.sort(got_scores, axis=1)
    np.testing.assert_array_equal(
        observed_sorted,
        expected_sorted,
        err_msg="Selected Top-K score multiset does not match reference",
    )
