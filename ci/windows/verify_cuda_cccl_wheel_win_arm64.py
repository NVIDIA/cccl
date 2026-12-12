# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Validate the installed interpreter's wheel tags and bundled CUDA binaries."""

import struct
import sys
import sysconfig
import zipfile
from pathlib import Path


def verify_wheel(wheel_path: Path) -> None:
    platform = sysconfig.get_platform()
    assert platform == "win-arm64", platform

    python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    abi_tag = python_tag
    if sysconfig.get_config_var("Py_GIL_DISABLED") in (1, "1"):
        abi_tag += "t"
    suffix = f"-{python_tag}-{abi_tag}-win_arm64.whl"
    assert wheel_path.name.endswith(suffix), f"Expected {suffix}, got {wheel_path.name}"

    with zipfile.ZipFile(wheel_path) as wheel:
        binaries = [
            path
            for path in wheel.namelist()
            if path.startswith("cuda/compute/cu13/") and path.endswith((".pyd", ".dll"))
        ]
        assert any(path.endswith(".pyd") for path in binaries), (
            "Missing Cython extension"
        )
        assert "cuda/compute/cu13/cccl/cccl.c.parallel.dll" in binaries, (
            "Missing CCCL DLL"
        )
        for path in binaries:
            with wheel.open(path) as binary:
                header = binary.read(64)
                assert header[:2] == b"MZ", path
                binary.seek(struct.unpack_from("<I", header, 0x3C)[0])
                assert binary.read(6) == b"PE\0\0\x64\xaa", f"{path} is not ARM64"


if __name__ == "__main__":
    verify_wheel(Path(sys.argv[1]))
