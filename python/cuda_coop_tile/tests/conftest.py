# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import os
import sys
from pathlib import Path

import pytest

from .support.paths import PACKAGE_ROOT

_SOURCE_SELECTED = pytest.StashKey[bool]()
_INSTALLED_TEST = (
    Path(__file__).parent / "integration/packaging/test_tile_installed.py"
)


def pytest_collectstart(collector):
    if (
        not isinstance(collector, pytest.Module)
        or collector.path == _INSTALLED_TEST
    ):
        return
    config = collector.config
    if config.stash.get(_SOURCE_SELECTED, False):
        return
    config.stash[_SOURCE_SELECTED] = True
    # Collection itself imports C++ configuration helpers. Select the checkout
    # before any test module can bind an object from a competing editable.
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    patch.syspath_prepend(str(PACKAGE_ROOT))
    init_file = PACKAGE_ROOT / "cuda/coop/tile/__init__.py"

    def competing_editable(finder):
        path = getattr(finder, "known_source_files", {}).get("cuda.coop.tile")
        return path is not None and Path(path).resolve() != init_file

    patch.setattr(
        sys,
        "meta_path",
        [f for f in sys.meta_path if not competing_editable(f)],
    )
    # Preserve the loaded cuTile compiler and its native extension. Packages
    # imported later follow sys.path without loading optional dependencies here.
    for name, path in (
        ("cuda", PACKAGE_ROOT / "cuda"),
        ("cuda.coop", init_file.parents[1]),
    ):
        parent = sys.modules.get(name)
        if parent is not None:
            patch.setattr(parent, "__path__", [str(path), *parent.__path__])

    loaded = sys.modules.get("cuda.coop.tile")
    origin = getattr(loaded, "__file__", None)
    if origin and Path(origin).resolve() == init_file:
        return

    def tile_modules():
        return [
            name
            for name in sys.modules
            if name == "cuda.coop.tile" or name.startswith("cuda.coop.tile.")
        ]

    def remove_checkout_modules():
        parent = sys.modules.get("cuda.coop")
        if parent is not None and "tile" in vars(parent):
            del parent.tile
        for name in tile_modules():
            del sys.modules[name]

    config.add_cleanup(remove_checkout_modules)
    for name in tile_modules():
        patch.delitem(sys.modules, name)
    coop = sys.modules.get("cuda.coop")
    if coop is not None:
        patch.delattr(coop, "tile", raising=False)


@pytest.fixture(autouse=True)
def _restore_provider_include_paths(monkeypatch):
    # A lowering can export include paths for a compiler child process.
    name = "CUDA_COOP_TILE_PROVIDER_INCLUDE_PATHS"
    monkeypatch.setenv(name, os.environ.get(name, ""))
