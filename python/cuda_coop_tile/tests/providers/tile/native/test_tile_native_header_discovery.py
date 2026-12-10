# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from .harness import NATIVE_ROOT, _sdk_include
from .test_implementation_runtime import _toolkit_nvrtc


def test_installed_provider_owns_headers_below_unrelated_checkout(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("header discovery regression requires a C++ compiler")
    nvrtc_include, nvrtc_library = _toolkit_nvrtc()
    unrelated = tmp_path / "unrelated-checkout"
    prefix = unrelated / "installed"
    bundle = prefix / "include/cccl"
    for relative in (
        "cub/version.cuh",
        "cuda/__cccl_config",
        "thrust/version.h",
    ):
        component = {
            "cub": "cub",
            "thrust": "thrust",
            "cuda": "libcudacxx/include",
        }[relative.split("/")[0]]
        for header in (bundle / relative, unrelated / component / relative):
            header.parent.mkdir(parents=True, exist_ok=True)
            header.touch()
    executable = prefix / "lib/cuda-coop-tile/resolve_headers"
    executable.parent.mkdir(parents=True)
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            '-DCUDA_COOP_TILE_INSTALLED_INCLUDE_RELATIVE="../../include/cccl"',
            f"-I{NATIVE_ROOT}",
            f"-I{_sdk_include()}",
            f"-I{nvrtc_include}",
            str(NATIVE_ROOT.parent / "test/support/include_paths.cpp"),
            str(NATIVE_ROOT / "provider/runtime/include_paths.cpp"),
            str(nvrtc_library),
            f"-Wl,-rpath,{nvrtc_library.parent}",
            "-ldl",
            "-o",
            str(executable),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    env = os.environ.copy()
    for name in (
        "CUDA_COOP_CCCL_ROOT",
        "CCCL_ROOT",
        "CCCL_DIR",
        "CUDA_COOP_TILE_PROVIDER_INCLUDE_PATHS",
        "CUDA_COOP_TILE_INCLUDE_PATHS",
        "CUDA_COOP_TILE_CUDA_ROOT",
        "CUDA_HOME",
        "CUDA_ROOT",
        "CUDA_PATH",
        "CUDA_TOOLKIT_PATH",
    ):
        env.pop(name, None)

    def resolve(program=executable):
        return subprocess.run(
            [str(program)],
            check=False,
            env=env,
            capture_output=True,
            text=True,
        )

    result = resolve()
    assert result.returncode == 0, result.stderr
    paths = [Path(line) for line in result.stdout.splitlines()]
    assert paths[0] == bundle
    assert unrelated / "cub" not in paths

    outside_build = tmp_path / "outside-build/cpp"
    config_dir = outside_build / "Release"
    config_dir.mkdir(parents=True)
    (config_dir / "cuda-coop-tile-cccl-root.txt").write_bytes(
        f"{unrelated}\r\n".encode()
    )
    outside_program = config_dir / executable.name
    shutil.copy2(executable, outside_program)
    result = resolve(outside_program)
    assert result.returncode == 0, result.stderr
    assert (
        Path(result.stdout.splitlines()[0]) == unrelated / "libcudacxx/include"
    )

    cmake_dir = prefix / "lib/cmake/cccl"
    cmake_dir.mkdir(parents=True)
    (cmake_dir / "cccl-config.cmake").touch()
    env["CCCL_DIR"] = str(cmake_dir)
    assert Path(resolve().stdout.splitlines()[0]) == bundle
    del env["CCCL_DIR"]

    no_bundle = tmp_path / "no-bundle"
    shutil.copy2(executable, no_bundle)
    assert not resolve(no_bundle).stdout.strip()
    explicit = tmp_path / "cuda-headers"
    explicit.mkdir()
    (explicit / "cuda_runtime.h").touch()
    env["CUDA_COOP_TILE_PROVIDER_INCLUDE_PATHS"] = str(explicit)
    assert Path(resolve().stdout.splitlines()[1]) == explicit

    # A child can inherit the previous Python process's exported bundle and
    # CUDA headers while selecting another checkout for this compilation.
    env["CUDA_COOP_TILE_PROVIDER_INCLUDE_PATHS"] = "\x1f".join(
        map(str, (bundle, explicit))
    )
    env["CUDA_COOP_CCCL_ROOT"] = str(unrelated)
    result = resolve()
    assert result.returncode == 0, result.stderr
    paths = [Path(line) for line in result.stdout.splitlines()]
    assert paths[0] == unrelated / "libcudacxx/include"
    assert bundle not in paths
    assert explicit in paths

    env["CUDA_COOP_CCCL_ROOT"] = str(bundle)
    result = resolve()
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.splitlines()[0]) == bundle

    env["CUDA_COOP_CCCL_ROOT"] = str(tmp_path / "missing")
    env["CCCL_ROOT"] = str(unrelated)
    result = resolve()
    assert result.returncode != 0
    assert "[LP-HEADERS-001]" in result.stderr
    assert "CUDA_COOP_CCCL_ROOT" in result.stderr
