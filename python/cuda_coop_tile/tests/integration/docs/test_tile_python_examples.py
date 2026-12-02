# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run the complete Python snippets from the primitive reference."""

import importlib.util
import sys

import pytest

from ...backends.tile_python.support.e2e import (
    configure_e2e_environment,
    import_e2e_modules,
)
from ...support.paths import REPO_ROOT
from ._tile_examples import code_blocks

pytestmark = [
    pytest.mark.backend_tile_python,
    pytest.mark.runtime,
    pytest.mark.gpu,
]

# Families whose Python example is still written inline on the primitive page.
# A family leaves this tuple in the commit that moves its example into a
# program under examples/, which tests/integration/examples then runs.
_PAGES = REPO_ROOT / "docs/tile/python/primitives"
PRIMITIVES = tuple(
    name
    for name in (
        "exchange_shuffle",
        "adjacent_discontinuity",
        "histogram",
        "run_length_decode",
        "merge_sort",
        "radix_sort_rank",
    )
    if (_PAGES / f"{name}.rst").is_file()
)


def _load_example(source, name, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("primitive", PRIMITIVES)
def test_tile_python_documentation_examples(primitive, tmp_path, monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, _, _ = import_e2e_modules()
    page = _PAGES / f"{primitive}.rst"
    examples = code_blocks(page, "python")
    assert len(examples) == 1, page
    complete = [block for block in examples if "@ct.kernel" in block["code"]]
    assert len(complete) == 1, page
    source = tmp_path / f"{primitive}_example.py"
    source.write_text(complete[0]["code"], encoding="utf-8")
    name = f"_coop_tile_documentation_{primitive}"
    _load_example(source, name, monkeypatch)
    torch.cuda.synchronize()
