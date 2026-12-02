# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Keep documented signatures and source excerpts aligned with the API."""

from __future__ import annotations

import ast
import copy
import re
from pathlib import Path

from ...support.paths import PACKAGE_ROOT, REPO_ROOT
from ._tile_examples import code_blocks

DOCS_ROOT = REPO_ROOT / "docs"
TILE_DOCS = DOCS_ROOT / "tile"
TILE_SOURCE = PACKAGE_ROOT / "cuda" / "coop" / "tile"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _functions(path: Path) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for node in ast.parse(_read(path), filename=str(path)).body
        if isinstance(node, ast.FunctionDef)
    }


def _exports() -> set[str]:
    tree = ast.parse(_read(TILE_SOURCE / "__init__.py"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_API_SYMBOLS"
            for target in node.targets
        ):
            return set(ast.literal_eval(node.value))
    raise AssertionError("Tile primitive export list not found")


def _parameters(function: ast.FunctionDef) -> str:
    arguments = copy.deepcopy(function.args)
    for node in ast.walk(arguments):
        if isinstance(node, ast.arg):
            node.annotation = None
    return ast.dump(arguments, include_attributes=False)


def _directives(page: Path, name: str):
    pattern = re.compile(rf"^( *)\.\. {re.escape(name)}::(.*)$")
    lines = _read(page).splitlines(keepends=True)
    for index, line in enumerate(lines):
        match = pattern.match(line)
        if match is None:
            continue
        indent = len(match.group(1))
        body = []
        for following in lines[index + 1 :]:
            if (
                following.strip()
                and len(following) - len(following.lstrip()) <= indent
            ):
                break
            body.append(following[indent:])
        yield match.group(2), "".join(body)


def _resolve(page: Path, target: str) -> Path:
    if target.startswith("/"):
        return (DOCS_ROOT / target.lstrip("/")).resolve()
    return (page.parent / target).resolve()


def _literal_sources():
    for page in TILE_DOCS.rglob("*.rst"):
        for target, body in _directives(page, "literalinclude"):
            options = {
                key: value.strip()
                for key, value in re.findall(
                    r"^ *:([\w-]+):([^\n]*)$", body, re.MULTILINE
                )
            }
            yield page, _resolve(page, target.strip()), options


def _hand_written_signatures() -> dict[str, str]:
    """Signatures typed into the primitive pages that are not yet converted."""
    documented = {}
    for page in (TILE_DOCS / "python" / "primitives").glob("*.rst"):
        for signature, _ in _directives(page, "py:function"):
            function = ast.parse(f"def {signature.strip()}:\n    ...\n").body[0]
            assert function.name not in documented, function.name
            documented[function.name] = _parameters(function)
    return documented


def _rendered_from_docstrings() -> list[str]:
    """Names the API reference renders from their docstrings."""
    api = TILE_DOCS / "python" / "api.rst"
    return [name.strip() for name, _ in _directives(api, "autofunction")]


def _documented_parameters(docstring: str) -> list[str]:
    """Names in the docstring's Parameters section, in order."""
    lines = docstring.splitlines()
    if "Parameters" not in lines:
        return []
    start = lines.index("Parameters") + 2
    names = []
    for number in range(start, len(lines)):
        line = lines[number]
        following = lines[number + 1] if number + 1 < len(lines) else ""
        if line and following and set(following) == {"-"}:
            break
        if line and not line.startswith(" ") and " : " in line:
            names += [name.strip() for name in line.split(" : ")[0].split(",")]
    return names


def test_rendered_docstrings_document_the_parameters_of_the_signature():
    # The primitives, the functions that locate the C++ files, and register.
    functions = {
        name: function
        for module in ("_api.py", "_cpp.py", "_register.py")
        for name, function in _functions(TILE_SOURCE / module).items()
    }
    for name in _rendered_from_docstrings():
        assert name in functions, name
        arguments = functions[name].args
        signature = [
            argument.arg
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
            )
        ]
        documented = _documented_parameters(ast.get_docstring(functions[name]))
        assert documented == signature, name


def test_tile_sphinx_reference_documents_each_export_once():
    hand_written = _hand_written_signatures()
    rendered = _rendered_from_docstrings()
    exports = _exports()

    repeated = sorted(
        name for name in set(rendered) if rendered.count(name) > 1
    )
    assert not repeated, repeated
    both = sorted(hand_written.keys() & set(rendered))
    assert not both, f"documented by hand and from the docstring: {both}"
    assert hand_written.keys() | (set(rendered) & exports) == exports

    runtime = _functions(TILE_SOURCE / "_api.py")
    stubs = _functions(TILE_SOURCE / "__init__.pyi")
    for name in sorted(exports):
        assert _parameters(runtime[name]) == _parameters(stubs[name]), name
        if name in hand_written:
            assert hand_written[name] == _parameters(runtime[name]), name


def test_stub_docstrings_match_runtime_docstrings():
    # IDEs read the stub and help() reads the runtime module.
    runtime = _functions(TILE_SOURCE / "_api.py")
    stubs = _functions(TILE_SOURCE / "__init__.pyi")
    for name in sorted(_exports()):
        assert ast.get_docstring(stubs[name]) == ast.get_docstring(
            runtime[name]
        ), name
    package = ast.parse(_read(TILE_SOURCE / "__init__.py"))
    stub = ast.parse(_read(TILE_SOURCE / "__init__.pyi"))
    assert ast.get_docstring(stub) == ast.get_docstring(package)


def test_tile_sphinx_literal_examples_select_valid_source():
    sources = list(_literal_sources())
    assert sources
    for page, path, options in sources:
        lines = _read(path).splitlines(keepends=True)
        for option in ("start-at", "start-after", "end-at", "end-before"):
            if option not in options:
                continue
            # Sphinx skips the first remaining line for end-before.
            matching = [
                index
                for index, line in enumerate(lines)
                if options[option] in line and (option != "end-before" or index)
            ]
            assert len(matching) == 1, (page, path, option, options[option])
            index = matching[0]
            if option == "start-at":
                lines = lines[index:]
            elif option == "start-after":
                lines = lines[index + 1 :]
            elif option == "end-at":
                lines = lines[: index + 1]
            else:
                lines = lines[:index]
        assert any(line.strip() for line in lines), (page, path)
        if options.get("language") == "python":
            dedent = int(options.get("dedent", "0"))
            snippet = "".join(
                line[dedent:] if line.strip() else line for line in lines
            )
            ast.parse(snippet, filename=f"{page}:{path}")


def test_tile_sphinx_inline_python_examples_parse():
    for page in TILE_DOCS.rglob("*.rst"):
        for block in code_blocks(page, "python"):
            ast.parse(block["code"], filename=f"{page}:{block['line']}")
