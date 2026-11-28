# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import subprocess
import sys
import tarfile
from pathlib import PurePosixPath

from ...support.paths import PACKAGE_ROOT


def test_sdist_contains_native_sources_and_licenses(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--sdist",
            "-C",
            f"build-dir={tmp_path / 'build'}",
            "--outdir",
            str(tmp_path),
            str(PACKAGE_ROOT),
        ],
        check=True,
    )
    (archive_path,) = tmp_path.glob("*.tar.gz")
    with tarfile.open(archive_path) as archive:
        paths = {
            PurePosixPath(*PurePosixPath(member.name).parts[1:])
            for member in archive.getmembers()
        }
    assert {
        PurePosixPath(name)
        for name in (
            "_tile/cpp/tilelib/coop_linkage_provider.cpp",
            "_tile/cpp/tilelib/interface/cuda_coop_tile.mlir",
            "_cccl/libcudacxx/include/cuda/__cccl_config",
            "_cccl/cub/cub/version.cuh",
            "_cccl/thrust/thrust/version.h",
            "_cccl/LICENSE",
            "_cccl/cub/LICENSE.TXT",
            "_cccl/libcudacxx/LICENSE.TXT",
            "_cccl/thrust/LICENSE",
        )
    } <= paths
    for path in paths:
        assert path.name not in {
            "LinkageProviderAPI.h",
            "TileIRBytecodeBuilder.h",
            "TileIRBytecodeBuilder.c",
            "cuda-tile-translate",
            "cuda-tile-translate.exe",
        }
        assert not {"CMakeFiles", "__pycache__", ".venv"} & set(path.parts)
