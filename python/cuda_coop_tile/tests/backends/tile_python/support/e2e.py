# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run primitive tests with installed cuTile and the selected CUDA toolkit."""

import importlib
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from ....support.paths import PACKAGE_ROOT


@contextmanager
def checkout_frontend(monkeypatch):
    # Keep the real compiler and its extension paired with their cuda parent.
    importlib.import_module("cuda.tile")

    init_file = PACKAGE_ROOT / "cuda/coop/tile/__init__.py"
    monkeypatch.syspath_prepend(str(PACKAGE_ROOT))

    def competing_editable(finder):
        path = getattr(finder, "known_source_files", {}).get("cuda.coop.tile")
        return path is not None and Path(path).resolve() != init_file

    monkeypatch.setattr(
        sys,
        "meta_path",
        [f for f in sys.meta_path if not competing_editable(f)],
    )
    include_env = "CUDA_COOP_TILE_PROVIDER_INCLUDE_PATHS"
    monkeypatch.setenv(include_env, os.environ.get(include_env, ""))
    loaded = sys.modules.get("cuda.coop.tile")
    origin = getattr(loaded, "__file__", None)
    if origin and Path(origin).resolve() == init_file:
        # Keep the same function objects cuTile may already have registered.
        yield
        return

    for module_name in list(sys.modules):
        if module_name == "cuda.coop" or module_name.startswith("cuda.coop."):
            monkeypatch.delitem(sys.modules, module_name)

    cuda_package = sys.modules["cuda"]
    monkeypatch.setitem(cuda_package.__dict__, "coop", None)
    del cuda_package.coop
    monkeypatch.setattr(
        cuda_package,
        "__path__",
        [str(PACKAGE_ROOT / "cuda"), *cuda_package.__path__],
    )
    try:
        tile = importlib.import_module("cuda.coop.tile")
        assert Path(tile.__file__).resolve() == init_file
        yield
    finally:
        for name in list(sys.modules):
            if name == "cuda.coop" or name.startswith("cuda.coop."):
                del sys.modules[name]


def configure_e2e_environment(monkeypatch):
    from cuda.coop.tile._cpp import _get_tile_library_linker_input

    # Missing libraries fail instead of silently dropping runtime coverage.
    _get_tile_library_linker_input()
    toolkit = os.environ.get("CUDA_COOP_TILE_CUDA_ROOT")
    if toolkit:
        root = Path(toolkit).resolve()
        if not (root / "bin/nvcc").is_file():
            pytest.fail(
                f"CUDA_COOP_TILE_CUDA_ROOT is not a CUDA toolkit: {root}"
            )
        for name in (
            "CUDA_HOME",
            "CUDA_PATH",
            "CUDA_ROOT",
            "CUDA_TOOLKIT_PATH",
        ):
            monkeypatch.setenv(name, str(root))
        monkeypatch.setenv(
            "PATH", str(root / "bin") + os.pathsep + os.environ.get("PATH", "")
        )


def import_e2e_modules():
    import cuda.tile as ct
    import torch

    import cuda.coop.tile as coop

    if not torch.cuda.is_available():
        pytest.fail("Tile runtime tests require a CUDA GPU visible to torch")
    expected = os.environ.get("CUDA_COOP_TILE_E2E_SM_ARCH")
    if expected:
        major, minor = torch.cuda.get_device_capability()
        assert expected == f"sm_{major}{minor}", (
            "wrong GPU architecture selected"
        )
    return torch, ct, coop
