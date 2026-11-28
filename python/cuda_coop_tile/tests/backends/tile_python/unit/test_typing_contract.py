# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
from pathlib import Path

from ....support.paths import PACKAGE_ROOT, TESTS_ROOT


def test_tile_public_typing_fixture_passes_strict_pyright(tmp_path) -> None:
    importlib.import_module("cuda.tile")
    fixture = TESTS_ROOT / "support" / "fixtures" / "typing_tile_surfaces.py"
    assert "# pyright: strict" in fixture.read_text(encoding="utf-8")
    config = tmp_path / "pyrightconfig.json"
    config.write_text(json.dumps({"extraPaths": [str(PACKAGE_ROOT)]}))
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pyright",
            "--project",
            str(config),
            str(fixture),
            "--pythonversion",
            "3.11",
            "--pythonpath",
            sys.executable,
            "--outputjson",
        ],
        check=False,
        cwd=TESTS_ROOT,
        capture_output=True,
        text=True,
    )
    report = json.loads(completed.stdout)

    assert report["version"] == "1.1.414"
    assert completed.returncode == 0, json.dumps(
        report.get("generalDiagnostics"), indent=2
    )
    assert report["summary"]["errorCount"] == 0
    assert report["summary"]["warningCount"] == 0


def test_public_stubs_match_runtime_marker_signatures():
    package = PACKAGE_ROOT / "cuda/coop/tile"

    def signatures(filename):
        module = ast.parse((package / filename).read_text(encoding="utf-8"))
        return {
            node.name: (ast.unparse(node.args), ast.unparse(node.returns))
            for node in module.body
            if isinstance(node, ast.FunctionDef)
            and not node.name.startswith("_")
        }

    runtime = signatures("_api.py")
    stubs = signatures("__init__.pyi")
    assert runtime == {
        name: (args.replace("_Tile", "Tile"), result.replace("_Tile", "Tile"))
        for name, (args, result) in stubs.items()
    }


def test_package_namespace_matches_public_exports():
    import cuda.coop.tile as coop

    assert (
        Path(coop.__file__).resolve()
        == PACKAGE_ROOT / "cuda/coop/tile/__init__.py"
    )
    assert dir(coop) == sorted(coop.__all__)
    assert not any(
        hasattr(coop, name)
        for name in ("annotations", "importlib", "Lock", "Mapping", "_")
    )
