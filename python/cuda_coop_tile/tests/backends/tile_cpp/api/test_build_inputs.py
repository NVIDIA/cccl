# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import os
import subprocess
from pathlib import Path

from ....support.paths import REPO_ROOT


def test_cmake_reconfigures_external_build_inputs(tmp_path):
    source = tmp_path / "source"
    build = tmp_path / "build"
    caller = tmp_path / "调用者"
    for directory in (source, build, caller):
        directory.mkdir()

    helper = REPO_ROOT / "tile/cpp/cmake/resolve-build-input.cmake"
    (source / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.21)
project(check_build_inputs NONE)
set(CCCL_SOURCE_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}")
include("{helper.as_posix()}")
_cuda_coop_tile_resolve_build_input(CUDA_COOP_TILE_SDK_ROOT PATH "SDK")
_cuda_coop_tile_resolve_build_input(
  CUDA_COOP_TILE_INTERFACE_TRANSLATOR FILEPATH "translator")
file(WRITE "${{CMAKE_BINARY_DIR}}/resolved.txt"
  "${{CUDA_COOP_TILE_SDK_ROOT}}\n${{CUDA_COOP_TILE_INTERFACE_TRANSLATOR}}")
""",
        encoding="utf-8",
    )
    for location in (caller / "first", build / "first", caller / "second"):
        (location / "sdk").mkdir(parents=True)
        (location / "translate").touch()

    def configure(selection, *flags):
        env = os.environ | {
            "CUDA_COOP_TILE_SDK_ROOT": f"{selection}/sdk",
            "CUDA_COOP_TILE_INTERFACE_TRANSLATOR": f"{selection}/translate",
        }
        subprocess.run(
            ["cmake", "-S", source, "-B", build, *flags],
            env=env,
            cwd=caller,
            check=True,
        )
        return [
            Path(line)
            for line in (build / "resolved.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    first = [build / "first/sdk", build / "first/translate"]
    second = [caller / "second/sdk", caller / "second/translate"]
    assert configure("first") == first
    assert configure("second") == second
    assert configure("second", "-DCUDA_COOP_TILE_SDK_ROOT=first/sdk") == [
        first[0],
        second[1],
    ]
    assert configure(
        "first", "-DCUDA_COOP_TILE_INTERFACE_TRANSLATOR=second/translate"
    ) == [
        first[0],
        second[1],
    ]
    assert configure("first") == [first[0], second[1]]


def test_cmake_requires_only_the_external_translator(tmp_path):
    env = os.environ.copy()
    for name in (
        "CUDA_COOP_TILE_SDK_ROOT",
        "CUDA_COOP_TILE_INTERFACE_TRANSLATOR",
    ):
        env.pop(name, None)
    result = subprocess.run(
        ["cmake", "-S", REPO_ROOT / "tile", "-B", tmp_path],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "CUDA_COOP_TILE_INTERFACE_TRANSLATOR" in result.stderr
    cache = (
        (tmp_path / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    )
    assert "CUDA_COOP_TILE_SDK_ROOT:PATH=" in cache
    assert "CUDA_COOP_TILE_INTERFACE_TRANSLATOR:FILEPATH=" in cache
