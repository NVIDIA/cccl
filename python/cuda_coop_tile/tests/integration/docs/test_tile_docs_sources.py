# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the Tile documentation sources for mistakes that Sphinx hides.

``docs/conf.py`` suppresses docutils warnings. A ``literalinclude`` with a
missing file or marker then disappears from the built page while the build
passes. An ``automodule`` directive in the Python API reference also changes
the module of every entry below it until ``currentmodule`` restores the public
one.

Every kernel a page shows comes from a file that a test compiles or runs.
A page holds no inline Python or C++ code block. ``_INLINE_CODE`` names the
exceptions and gives the reason for each. The Examples page links every
example program, and each of its rows names the primitives its programs call.

These tests read the RST pages and the package docstrings as text. They never
import the package or touch a GPU.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import takewhile
from pathlib import Path
from textwrap import dedent

import pytest

from ...support import example_output
from ...support.paths import PACKAGE_ROOT, REPO_ROOT
from ._tile_cpp_examples import example_programs
from ._tile_examples import code_blocks

_SPHINX_ROOT = REPO_ROOT / "docs"
_DOCS_ROOT = _SPHINX_ROOT / "tile"
_SOURCE_ROOT = PACKAGE_ROOT / "cuda" / "coop" / "tile"
# Sphinx resolves an include in a docstring from the page that renders it.
_API_PAGE = _DOCS_ROOT / "python" / "api.rst"

_LITERALINCLUDE = re.compile(r"^(\s*)\.\. literalinclude::(.*)$")
_LIST_MARKER = re.compile(r"^\s*(?:[-+*]|(?:\d+|#)\.)\s+")
_EXPLICIT_MARKUP = re.compile(r"\.\.\s+(?:[\w:-]+::|\[|_|\|)")
_LITERAL_DIRECTIVE = re.compile(r"\.\. (?:code|code-block|sourcecode|raw)::")
_OPTION = re.compile(r":([\w-]+):\s*(.*)")
_MARKER_OPTIONS = ("start-after", "start-at", "end-before", "end-at")
_UNIQUE_MARKER_OPTIONS = ("start-after", "end-before")
# Every directive that documents an object: the autodoc family and
# hand-written ``py:`` entries.
_AUTODOC = re.compile(r"^\s*\.\. (auto\w+|py:\w+)::")
_NOT_AN_ENTRY = ("py:module", "py:currentmodule")
_PUBLIC_MODULE = ".. currentmodule:: cuda.coop.tile"
_DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_DIRECTIVE = re.compile(r"^(\s*)\.\. ([\w:-]+)::\s*(.*)$")

# Included code comes from an example program, which a test compiles or runs.
# The MLIR interface is the one exception, shown on the contributor page.
_CODE_ROOTS = (
    "python/cuda_coop_tile/examples",
    "tile/cpp/examples",
    "tile/cpp/tilelib/interface",
)

# The pages with an inline Python or C++ code block, relative to
# ``docs/tile``. Each has one such block, named by its first line, and the
# reason says why that block is in no tested file.
_INLINE_CODE = {
    "python/installation.rst": (
        "from importlib.metadata import version",
        "A script that prints the installed versions and paths. It has no "
        "kernel, and a reader runs it outside the checkout.",
    ),
}

_EXAMPLES_PAGE = _DOCS_ROOT / "examples.rst"
_DOWNLOAD = re.compile(r":download:`(?:[^`<]*<([^`<>]+)>|([^`<>]+))`")
_PRIMITIVE_ROLE = re.compile(r":func:`~cuda\.coop\.tile\.(\w+)`")

_LANGUAGE_TABS = {"Python": "python", "C++": "cpp"}
_SYNC_GROUP = "lang"


@dataclass(frozen=True)
class _Include:
    """One ``literalinclude`` directive."""

    source: Path
    line: int
    target: str
    options: dict[str, str]


@dataclass(frozen=True)
class _Directive:
    """One directive with its argument, options and nested lines."""

    name: str
    line: int
    indent: int
    argument: str
    options: dict[str, str]
    body: list[tuple[int, str]] = field(repr=False)


def _rst_lines(text: str) -> list[str]:
    """Hide comments and literal blocks while preserving source positions."""
    lines = text.expandtabs().splitlines()
    ignored_indent = None
    for index, line in enumerate(lines):
        content = line.lstrip()
        indent = len(line) - len(content)
        if ignored_indent is not None:
            if not content or indent > ignored_indent:
                lines[index] = ""
                continue
            ignored_indent = None

        if marker := _LIST_MARKER.match(line):
            indent = marker.end()
            content = line[indent:]
            lines[index] = " " * indent + content
        if content.rstrip() == "..":
            # A blank line after a bare ".." terminates the empty comment.
            if index + 1 < len(lines) and lines[index + 1].strip():
                ignored_indent = indent
        elif content.startswith(".. "):
            if not _EXPLICIT_MARKUP.match(content) or _LITERAL_DIRECTIVE.match(
                content
            ):
                ignored_indent = indent
        elif content.rstrip().endswith("::"):
            ignored_indent = indent
        if ignored_indent is not None:
            lines[index] = ""
    return lines


def _parse_includes(
    text: str, source: Path, first_line: int = 1
) -> list[_Include]:
    """Return the ``literalinclude`` directives in RST ``text``.

    The file name sits on the directive line or on the line below it.
    Options follow until a blank line.
    """
    lines = _rst_lines(text)
    includes = []
    for index, line in enumerate(lines):
        directive = _LITERALINCLUDE.match(line)
        if directive is None:
            continue
        block = [directive[2].strip()]
        for follower in lines[index + 1 :]:
            entry = follower.strip()
            indent = len(follower) - len(follower.lstrip())
            if not entry or indent <= len(directive[1]):
                break
            block.append(entry)
        arguments = takewhile(lambda item: not _OPTION.match(item), block)
        includes.append(
            _Include(
                source=source,
                line=first_line + index,
                target=" ".join(filter(None, arguments)),
                options={
                    option[1]: option[2]
                    for option in map(_OPTION.match, block)
                    if option
                },
            )
        )
    return includes


def _parse_directives(text: str, names: tuple[str, ...]) -> list[_Directive]:
    """Return the directives called ``names``, outside comments and code."""
    lines = _rst_lines(text)
    found = []
    for index, line in enumerate(lines):
        directive = _DIRECTIVE.match(line)
        if directive is None or directive[2] not in names:
            continue
        indent = len(directive[1])
        body = []
        for offset, follower in enumerate(lines[index + 1 :], index + 2):
            if (
                follower.strip()
                and len(follower) - len(follower.lstrip()) <= indent
            ):
                break
            body.append((offset, follower))
        options = {}
        for _, follower in body:
            option = _OPTION.fullmatch(follower.strip())
            if option is None:
                break
            options[option[1]] = option[2]
        found.append(
            _Directive(
                name=directive[2],
                line=index + 1,
                indent=indent,
                argument=directive[3].strip(),
                options=options,
                body=body,
            )
        )
    return found


def _docstrings(module: Path) -> Iterator[tuple[int, str]]:
    """Yield each docstring with its source line numbers and RST indentation."""
    tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
    for node in ast.walk(tree):
        if isinstance(node, _DOCUMENTED):
            text = ast.get_docstring(node, clean=False)
            if text:
                # Autodoc dedents the body independently of the opening line.
                # Keep leading blank lines so diagnostics point into the file.
                first, newline, body = text.expandtabs().partition("\n")
                normalized = first.lstrip() + newline + dedent(body)
                yield node.body[0].lineno, normalized


def _page_includes(docs_root: Path) -> list[_Include]:
    return [
        include
        for page in sorted(docs_root.rglob("*.rst"))
        for include in _parse_includes(page.read_text(encoding="utf-8"), page)
    ]


def _docstring_includes(source_root: Path) -> list[_Include]:
    return [
        include
        for module in sorted(source_root.rglob("*.py"))
        for first_line, text in _docstrings(module)
        for include in _parse_includes(text, module, first_line)
    ]


def _marker_problems(lines: list[str], options: dict[str, str]) -> list[str]:
    """Describe the markers that Sphinx would fail to find in ``lines``.

    Sphinx takes the first line that contains the start text and looks for
    the end text in the lines that remain. It skips an ``end-before`` match
    on the first of those lines. A ``start-after`` or ``end-before`` marker
    must also be unique so that the include keeps pointing at one region.
    """
    for first, second in (
        ("start-at", "start-after"),
        ("end-at", "end-before"),
    ):
        if first in options and second in options:
            return [f"cannot use both :{first}: and :{second}:"]
    if "pyobject" in options and options.keys() & _MARKER_OPTIONS:
        return ["select the snippet with :pyobject: or with start/end markers"]

    problems = []
    start = 0  # Sphinx searches for the end text below this line number.
    for name in _MARKER_OPTIONS:
        if name not in options:
            continue
        marker = options[name]
        option = f":{name}: {marker!r}"
        hits = [n for n, line in enumerate(lines, 1) if marker in line]
        where = ", ".join(map(str, hits))
        if not hits:
            problems.append(f"{option} matches 0 lines")
        elif name in _UNIQUE_MARKER_OPTIONS and len(hits) > 1:
            problems.append(
                f"{option} matches {len(hits)} lines ({where}), expected 1"
            )
        elif name == "start-after":
            start = hits[0]
        elif name == "start-at":
            start = hits[0] - 1
        elif hits[-1] <= start + (name == "end-before"):
            problems.append(
                f"{option} matches 0 lines below the start marker "
                f"(found on line {where})"
            )
    return problems


def _target_path(target: str, directory: Path) -> Path:
    if target.startswith("/"):
        return (_SPHINX_ROOT / target.lstrip("/")).resolve()
    return (directory / target).resolve()


def _include_problems(include: _Include, directory: Path) -> list[str]:
    """Check the file and markers of one directive read from ``directory``."""
    path = _target_path(include.target, directory)
    if not path.is_file():
        return [f"file not found: {path}"]
    lines = path.read_text(encoding="utf-8").splitlines()
    return _marker_problems(lines, include.options)


def _automodules_without_reset(text: str) -> list[str]:
    """List the ``automodule`` directives that leave their module current.

    ``.. currentmodule:: cuda.coop.tile`` must follow each one before the
    next directive that documents an object, autodoc or hand-written.
    Entries below it otherwise document the private module path.
    """
    missing = []
    pending = None
    for number, line in enumerate(_rst_lines(text), 1):
        if line.strip() == _PUBLIC_MODULE:
            pending = None
        elif directive := _AUTODOC.match(line):
            if directive[1] in _NOT_AN_ENTRY:
                continue
            if pending:
                missing.append(pending)
            pending = None
            if directive[1] == "automodule":
                pending = f"line {number}: {line.strip()}"
    if pending:
        missing.append(pending)
    return missing


def _tab_problems(text: str) -> list[str]:
    """Describe language tab sets that are incomplete or not synchronized.

    A tab set with a Python or a C++ tab holds both, and its tabs name the
    shared sync group so that a reader's choice carries to the next page.
    """
    problems = []
    for tab_set in _parse_directives(text, ("tab-set",)):
        body = "\n".join(line for _, line in tab_set.body)
        items = [
            item
            for item in _parse_directives(body, ("tab-item",))
            if item.argument in _LANGUAGE_TABS
        ]
        if not items:
            continue
        where = f"line {tab_set.line}"
        titles = [item.argument for item in items]
        if sorted(titles) != sorted(_LANGUAGE_TABS):
            problems.append(f"{where}: tab set has {titles}, expected both")
        if tab_set.options.get("sync-group") != _SYNC_GROUP:
            problems.append(
                f"{where}: tab set lacks :sync-group: {_SYNC_GROUP}"
            )
        for item in items:
            key = _LANGUAGE_TABS[item.argument]
            if item.options.get("sync") != key:
                problems.append(
                    f"{where}: {item.argument} tab lacks :sync: {key}"
                )
    return problems


def _figure_problems(text: str, directory: Path) -> list[str]:
    problems = []
    for figure in _parse_directives(text, ("figure", "image")):
        where = f"line {figure.line}: {figure.name} {figure.argument}"
        if not _target_path(figure.argument, directory).is_file():
            problems.append(f"{where}: file not found")
        if not figure.options.get("alt"):
            problems.append(f"{where}: no :alt: text")
    return problems


def _first_level(directive: _Directive) -> list[str]:
    """Return the least indented lines of a directive's content."""
    lines = [
        line
        for _, line in directive.body
        if line.strip() and not _OPTION.fullmatch(line.strip())
    ]
    if not lines:
        return []
    indent = min(len(line) - len(line.lstrip()) for line in lines)
    return [
        line.strip()
        for line in lines
        if len(line) - len(line.lstrip()) == indent
    ]


def _glossary_terms(text: str) -> list[str]:
    """Return the terms that the ``glossary`` directives of a page declare."""
    return [
        term
        for directive in _parse_directives(text, ("glossary",))
        for term in _first_level(directive)
    ]


def _shared_glossary_terms(sphinx_root: Path, section: str) -> list[str]:
    """Report terms that a page of ``section`` and another page declare."""
    declared: dict[str, list[str]] = {}
    for page in sorted(sphinx_root.rglob("*.rst")):
        name = page.relative_to(sphinx_root).as_posix()
        if any(part.startswith("_") for part in Path(name).parts):
            continue
        for term in _glossary_terms(page.read_text(encoding="utf-8")):
            declared.setdefault(term, []).append(name)
    return [
        f"{term}: {', '.join(pages)}"
        for term, pages in sorted(declared.items())
        if len(pages) > 1
        and any(page.startswith(f"{section}/") for page in pages)
    ]


def _inline_code_pages(docs_root: Path) -> set[str]:
    """Pages under ``docs_root`` with an inline Python or C++ code block."""
    return {
        page.relative_to(docs_root).as_posix()
        for page in docs_root.rglob("*.rst")
        if code_blocks(page, "python") or code_blocks(page, "cpp")
    }


def _example_programs() -> set[Path]:
    """Every example program, in Python and in C++."""
    python = (PACKAGE_ROOT / "examples").rglob("*.py")
    cpp = (REPO_ROOT / "tile" / "cpp" / "examples").rglob("*.cu")
    return {path for path in (*python, *cpp) if path.name != "__init__.py"}


def _downloads(text: str, directory: Path) -> list[Path]:
    """The file of each ``:download:`` role in RST ``text``."""
    return [
        _target_path((explicit or bare).strip(), directory)
        for explicit, bare in _DOWNLOAD.findall("\n".join(_rst_lines(text)))
    ]


def _program_link_problems(
    text: str, directory: Path, programs: set[Path]
) -> list[str]:
    """Links to files that do not exist, and programs with no link."""
    linked = _downloads(text, directory)
    problems = [
        f"links a file that does not exist: {path}"
        for path in linked
        if not path.is_file()
    ]
    problems += [
        f"no link to {path}" for path in sorted(programs - set(linked))
    ]
    return problems


def _row_primitive_problems(
    text: str, directory: Path, public: set[str]
) -> list[str]:
    """Table rows whose ``:func:`` roles differ from their programs' calls.

    A program names a primitive as ``coop.name`` in Python and as
    ``coop::name`` in C++.
    """
    problems = []
    for row in re.split(r"^ +\* - ", text, flags=re.MULTILINE)[1:]:
        named = set(_PRIMITIVE_ROLE.findall(row))
        for program in _downloads(row, directory):
            if not program.is_file():
                continue
            source = program.read_text(encoding="utf-8")
            calls = set(re.findall(r"\bcoop(?:\.|::)(\w+)", source)) & public
            if calls != named:
                problems.append(
                    f"{program.name} calls {sorted(calls)}, "
                    f"and its row names {sorted(named)}"
                )
    return problems


def _python_blocks(text: str) -> list[str]:
    """Return the body of each ``code-block:: python`` in RST ``text``."""
    lines = text.expandtabs().splitlines()
    blocks = []
    for index, line in enumerate(lines):
        directive = re.fullmatch(
            r"( *)\.\. (?:code-block|code|sourcecode):: (?:python3?|py)\s*",
            line,
        )
        if directive is None:
            continue
        body = []
        for follower in lines[index + 1 :]:
            indent = len(follower) - len(follower.lstrip())
            if follower.strip() and indent <= len(directive[1]):
                break
            body.append(follower)
        blocks.append(dedent("\n".join(body)))
    return blocks


def _primitive_statements(source: str) -> set[str]:
    """Return each simple statement that calls a ``coop.`` function.

    Statements are compared as syntax trees, so line breaks and spacing do
    not matter.
    """
    found = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)):
            continue
        for call in ast.walk(node):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "coop"
            ):
                found.add(ast.unparse(node))
                break
    return found


def _kernel_statements(source: str) -> set[str]:
    """Return each whole ``@ct.kernel`` function and the constants beside it.

    A kernel is compared with its decorator and signature, so a shown kernel
    equals one tested kernel. A source with a kernel also yields its
    module-level assignments, such as the length of a tile.
    """
    tree = ast.parse(source)
    found = {
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(
            ast.unparse(decorator).startswith("ct.kernel")
            for decorator in node.decorator_list
        )
    }
    if found:
        found.update(
            ast.unparse(node)
            for node in tree.body
            if isinstance(node, ast.Assign)
        )
    return found


def _shown_statements(source: str) -> set[str]:
    """Statements a reader may copy: primitive calls and whole kernels."""
    return _primitive_statements(source) | _kernel_statements(source)


def _tested_statements() -> set[str]:
    """Statements of the kernels that the example and docs tests run."""
    sources = sorted((PACKAGE_ROOT / "examples").glob("*.py"))
    sources += sorted(Path(__file__).parent.glob("test_*_documentation.py"))
    return {
        statement
        for source in sources
        for statement in _shown_statements(source.read_text(encoding="utf-8"))
    }


def _public_docstrings() -> dict[str, str | None]:
    """The package docstring and the docstring of each public function."""
    package = ast.parse((_SOURCE_ROOT / "__init__.py").read_text("utf-8"))
    api = ast.parse((_SOURCE_ROOT / "_api.py").read_text("utf-8"))
    docstrings = {"cuda.coop.tile": ast.get_docstring(package)}
    docstrings.update(
        {
            node.name: ast.get_docstring(node)
            for node in api.body
            if isinstance(node, ast.FunctionDef)
        }
    )
    return docstrings


def _documented_statements() -> dict[str, set[str]]:
    """Map each public docstring to the primitive calls its examples make."""
    documented = {}
    for name, text in _public_docstrings().items():
        documented[name] = {
            statement
            for block in _python_blocks(text or "")
            for statement in _shown_statements(block)
        }
    return documented


def _label(include: _Include) -> str:
    source = include.source.relative_to(REPO_ROOT).as_posix()
    return f"{source}:{include.line}"


def _report(include: _Include, problems: list[str]) -> str:
    header = f"{_label(include)}: literalinclude {include.target}"
    return "\n  ".join([header, *problems])


def _pages() -> list[Path]:
    return sorted(_DOCS_ROOT.rglob("*.rst"))


_PAGE_INCLUDES = _page_includes(_DOCS_ROOT)


def test_literalincludes_were_found() -> None:
    assert _PAGE_INCLUDES, f"no literalinclude under {_DOCS_ROOT}"


@pytest.mark.parametrize("include", _PAGE_INCLUDES, ids=_label)
def test_page_literalinclude_finds_file_and_markers(include: _Include) -> None:
    problems = _include_problems(include, include.source.parent)
    assert not problems, _report(include, problems)


def test_docstring_literalincludes_find_file_and_markers() -> None:
    reports = [
        _report(include, problems)
        for include in _docstring_includes(_SOURCE_ROOT)
        if (problems := _include_problems(include, _API_PAGE.parent))
    ]
    assert not reports, "\n".join(reports)


@pytest.mark.parametrize("include", _PAGE_INCLUDES, ids=_label)
def test_included_code_comes_from_a_tested_tree(include: _Include) -> None:
    path = _target_path(include.target, include.source.parent)
    roots = [REPO_ROOT / root for root in _CODE_ROOTS]
    if path.suffix in {".py", ".cu"}:
        assert {"start-after", "start-at"} & include.options.keys(), _label(
            include
        )
        # The two first-program pages show block_scan through main.
        full_program = (
            include.source == _DOCS_ROOT / "python/index.rst"
            and path
            == REPO_ROOT / "python/cuda_coop_tile/examples/block_scan.py"
        ) or (
            include.source == _DOCS_ROOT / "cpp/index.rst"
            and path == REPO_ROOT / "tile/cpp/examples/block_scan.cu"
        )
        if not full_program:
            assert {"end-before", "end-at"} & include.options.keys(), _label(
                include
            )
        if include.source.parent == _DOCS_ROOT / "primitives":
            assert {"start-after", "end-before"} <= include.options.keys(), (
                _label(include)
            )
    assert any(root in path.parents for root in roots), _report(
        include, [f"not under any of {', '.join(_CODE_ROOTS)}"]
    )


def test_inline_code_is_only_on_the_listed_pages() -> None:
    found = _inline_code_pages(_DOCS_ROOT)
    new = sorted(found - _INLINE_CODE.keys())
    assert not new, (
        "move this code into a tested file and include it with "
        f"literalinclude: {new}"
    )
    stale = sorted(_INLINE_CODE.keys() - found)
    assert not stale, f"remove from _INLINE_CODE: {stale}"
    for page, (first_line, reason) in _INLINE_CODE.items():
        blocks = [
            block["code"].splitlines()[0]
            for language in ("python", "cpp")
            for block in code_blocks(_DOCS_ROOT / page, language)
        ]
        assert blocks == [first_line], (
            f"{page}: only the listed block is exempt, found {blocks}"
        )
        assert reason.strip(), page


def test_docstring_examples_are_lines_of_tested_kernels() -> None:
    tested = _tested_statements()
    reports = []
    for name, statements in sorted(_documented_statements().items()):
        if not statements:
            reports.append(f"{name}: the docstring shows no call")
        for statement in sorted(statements - tested):
            reports.append(f"{name}: no tested kernel has: {statement}")
    assert not reports, "\n".join(reports)


def test_pages_quote_what_the_examples_print() -> None:
    for page, line in example_output.QUOTED:
        text = (_DOCS_ROOT / page).read_text(encoding="utf-8")
        assert line in text, f"{page} does not show: {line}"
    # A shared page quotes one line for both languages.
    python = example_output.PYTHON["scan"].strip("[]").replace(",", "")
    assert example_output.CPP["scan"].endswith(python)
    shifted = example_output.PYTHON["reduce"].partition("]")[0].strip("[")
    begins = f"begins {shifted.replace(',', '')},"
    assert begins in example_output.CPP["reduce"]
    ranked = example_output.PYTHON["topk"].rpartition("[")[2].strip("]")
    assert example_output.CPP["topk"].endswith(ranked.replace(",", ""))
    run_ids = example_output.PYTHON["run_ids"].partition("]")[0].strip("[")
    assert f"begin {run_ids.replace(',', '')} " in example_output.CPP["run_ids"]
    blocked = example_output.PYTHON["exchange_shuffle"].strip("[]")
    first_four = " ".join(blocked.split(", ")[:4])
    assert f"begins {first_four} " in example_output.CPP["exchange_shuffle"]
    # The C++ line of every program holds the numbers of its Python line, in
    # the same order. ``in`` advances the iterator, which keeps the order.
    for name, cpp in example_output.CPP.items():
        printed = iter(re.findall(r"-?\d+", cpp))
        for number in re.findall(r"-?\d+", example_output.PYTHON[name]):
            assert number in printed, f"{name}: C++ does not print {number}"


def test_every_python_example_has_a_recorded_line() -> None:
    programs = {
        path.stem
        for path in (PACKAGE_ROOT / "examples").glob("*.py")
        if path.name != "__init__.py"
    }
    assert programs == example_output.PYTHON.keys()


def test_primitives_index_names_every_function_once() -> None:
    """The Functions column of the family table is the public API."""
    index = _DOCS_ROOT / "primitives" / "index.rst"
    page = index.read_text(encoding="utf-8").splitlines()
    rows = page[page.index(".. list-table::") + 1 :]
    named = []
    cell = 0
    # The table is the indented lines under its directive. A row starts
    # with ``* -`` and each later cell with ``-``.
    for line in takewhile(lambda line: line[:1] in ("", " "), rows):
        if line.lstrip().startswith("* - "):
            cell = 0
        elif line.lstrip().startswith("- "):
            cell += 1
        if cell == 2:
            named += re.findall(r"``(\w+)``", line)
    public = [name for name in _public_docstrings() if "." not in name]
    assert len(public) >= 31, public
    assert sorted(named) == sorted(public)


def test_families_are_listed_in_one_order() -> None:
    """The family table, its toctree and both references use one order.

    The sections of the Python reference set it.
    """
    index = _DOCS_ROOT / "primitives" / "index.rst"
    families = {
        page.stem.replace("_", "-"): page.stem
        for page in index.parent.glob("*.rst")
        if page != index
    }
    orders = {}
    for language in ("python", "cpp"):
        page = (_DOCS_ROOT / language / "api.rst").read_text(encoding="utf-8")
        labels = re.findall(
            rf"^\.\. _tile-{language}-([a-z-]+):$", page, re.MULTILINE
        )
        orders[language] = [
            families[label] for label in labels if label in families
        ]
    order = orders["python"]
    assert sorted(order) == sorted(families.values()) and len(order) == 9
    assert orders["cpp"] == order
    text = index.read_text(encoding="utf-8")
    rows = re.findall(r"^ +\* - :doc:`[^<`]+<(\w+)>`$", text, re.MULTILINE)
    assert rows == order
    (toctree,) = _parse_directives(text, ("toctree",))
    listed = [line.strip() for _, line in toctree.body if line.strip()]
    assert [name for name in listed if not name.startswith(":")] == order


def test_examples_page_links_every_program() -> None:
    programs = _example_programs()
    assert len(programs) >= 31, sorted(programs)
    # The example tests take the same files.
    run = {
        path
        for path in (PACKAGE_ROOT / "examples").glob("*.py")
        if path.name != "__init__.py"
    } | set(example_programs(REPO_ROOT))
    assert programs == run, sorted(programs ^ run)
    problems = _program_link_problems(
        _EXAMPLES_PAGE.read_text(encoding="utf-8"),
        _EXAMPLES_PAGE.parent,
        programs,
    )
    assert not problems, "\n".join(problems)


def test_examples_page_names_the_primitives_each_program_calls() -> None:
    public = {name for name in _public_docstrings() if "." not in name}
    problems = _row_primitive_problems(
        _EXAMPLES_PAGE.read_text(encoding="utf-8"),
        _EXAMPLES_PAGE.parent,
        public,
    )
    assert not problems, "\n".join(problems)


def test_code_directives_name_a_known_language() -> None:
    """Every code block is spelled the way the other checks read it.

    The inline-code guard and the docstring guard look for ``code-block``
    directives with ``cpp`` or ``python``. Another spelling of the directive
    or of the language, or a block with no language, would slip past them.
    """
    loose = re.compile(
        r"^\s*\.\.\s+(?:code-block|code|sourcecode)\s*::", re.IGNORECASE
    )
    on_pages = re.compile(
        r"\s*\.\. code-block:: (?:bash|console|cpp|powershell|python|text)\s*"
    )
    in_docstrings = re.compile(r"\s*\.\. code-block:: python\s*")
    reports = []
    for page in _pages():
        name = page.relative_to(_DOCS_ROOT).as_posix()
        lines = page.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, start=1):
            if loose.match(line) and not on_pages.fullmatch(line):
                reports.append(f"{name}:{number}: {line.strip()}")
    for name, text in sorted(_public_docstrings().items()):
        for line in (text or "").splitlines():
            if loose.match(line) and not in_docstrings.fullmatch(line):
                reports.append(f"docstring of {name}: {line.strip()}")
    assert not reports, "\n".join(reports)


def test_language_tabs_hold_both_languages_and_are_synchronized() -> None:
    reports = []
    for page in _pages():
        name = page.relative_to(_DOCS_ROOT).as_posix()
        problems = _tab_problems(page.read_text(encoding="utf-8"))
        if problems:
            reports.append("\n  ".join([name, *problems]))
    assert not reports, "\n".join(reports)


def test_figures_exist_and_have_alt_text() -> None:
    reports = []
    for page in _pages():
        problems = _figure_problems(
            page.read_text(encoding="utf-8"), page.parent
        )
        if problems:
            name = page.relative_to(_DOCS_ROOT).as_posix()
            reports.append("\n  ".join([name, *problems]))
    assert not reports, "\n".join(reports)


def test_glossary_terms_are_declared_once_in_the_site() -> None:
    # Sphinx keeps one table of glossary terms for the whole site, and the
    # docs build fails when two pages declare the same term. The cutlass
    # glossary declares "tile", "primitive", "run" and "key-value pair", so
    # the Tile glossary is a definition list with the glossary's class.
    shared = _shared_glossary_terms(_SPHINX_ROOT, "tile")
    assert not shared, "\n  ".join(["declared on two pages:", *shared])


def test_tile_glossary_is_in_alphabetical_order() -> None:
    text = (_DOCS_ROOT / "glossary.rst").read_text(encoding="utf-8")
    listings = [
        directive
        for directive in _parse_directives(text, ("rst-class",))
        if directive.argument == "glossary"
    ]
    assert len(listings) == 1
    terms = _first_level(listings[0])
    assert len(terms) >= 20
    assert terms == sorted(terms, key=str.casefold)


def test_api_automodules_restore_public_module() -> None:
    missing = _automodules_without_reset(_API_PAGE.read_text(encoding="utf-8"))
    page = _API_PAGE.relative_to(REPO_ROOT).as_posix()
    header = f"{page}: add '{_PUBLIC_MODULE}' after"
    assert not missing, "\n  ".join([header, *missing])


# The remaining tests run the checkers on small inputs with known mistakes.
_EXAMPLE_FILE = """\
# begin
value = 1
# end
value = 2
# end
# last
"""
_EXAMPLE_PAGE = """\
.. literalinclude:: example.py
   :start-at: value = 1
   :end-at: # end

.. literalinclude:: example.py
   :start-after: # begin
   :end-before: # end
.. literalinclude::
   example.py
   :language: python
   :start-after: # last
   :end-before: # begin

.. literalinclude:: example.py
   :start-at: value
   :end-before: # absent

.. literalinclude:: absent.py
"""


def test_include_checker_reports_broken_directives(tmp_path: Path) -> None:
    (tmp_path / "example.py").write_text(_EXAMPLE_FILE, encoding="utf-8")
    includes = _parse_includes(_EXAMPLE_PAGE, tmp_path / "page.rst")
    problems = [_include_problems(include, tmp_path) for include in includes]

    assert [include.line for include in includes] == [1, 5, 8, 14, 18]
    assert problems == [
        [],
        [":end-before: '# end' matches 2 lines (3, 5), expected 1"],
        [
            ":end-before: '# begin' matches 0 lines below the start marker "
            "(found on line 1)"
        ],
        [":end-before: '# absent' matches 0 lines"],
        [f"file not found: {tmp_path / 'absent.py'}"],
    ]


def test_nested_includes_and_commented_examples(tmp_path: Path) -> None:
    page = """\
.. Disabled example:

   .. literalinclude:: removed.py

* .. note::

     .. literalinclude:: nested.py

  .. code-block:: rst

     .. literalinclude:: documentation-only.py

* .. literalinclude:: listed.py

* Example::

     .. literalinclude:: shown-only.py

  .. literalinclude:: after-example.py

.. tab-set::

   .. tab-item:: C++

      .. literalinclude:: tabbed.cu
         :language: cpp
"""
    includes = _parse_includes(page, tmp_path / "page.rst")
    assert [(item.line, item.target) for item in includes] == [
        (7, "nested.py"),
        (13, "listed.py"),
        (19, "after-example.py"),
        (25, "tabbed.cu"),
    ]


@pytest.mark.parametrize(
    "options,problem",
    [
        (
            {"start-at": "value", "start-after": "# begin"},
            "cannot use both :start-at: and :start-after:",
        ),
        (
            {"end-at": "value", "end-before": "# last"},
            "cannot use both :end-at: and :end-before:",
        ),
        (
            {"pyobject": "scan", "end-before": "# last"},
            "select the snippet with :pyobject: or with start/end markers",
        ),
    ],
)
def test_include_checker_rejects_conflicting_selectors(
    options: dict[str, str], problem: str
) -> None:
    assert _marker_problems(_EXAMPLE_FILE.splitlines(), options) == [problem]


@pytest.mark.parametrize(
    "opening,line", [("Example::", 6), ("\n\n    Example::", 8)]
)
def test_docstring_include_after_literal_block(
    tmp_path: Path, opening: str, line: int
) -> None:
    module = tmp_path / "example.py"
    module.write_text(
        f'''\
def example():
    """{opening}

        .. literalinclude:: shown-only.py

    .. literalinclude:: missing.py
    """
''',
        encoding="utf-8",
    )
    (include,) = _docstring_includes(tmp_path)
    assert (include.target, include.line) == ("missing.py", line)


_API_SECTION = f"""\
.. automodule:: cuda.coop.tile
   :no-members:

{_PUBLIC_MODULE}

.. autofunction:: exclusive_sum
"""
_API_AUTOMODULE = "line 1: .. automodule:: cuda.coop.tile"


@pytest.mark.parametrize(
    "text,missing",
    [
        pytest.param(_API_SECTION, [], id="reset-follows"),
        pytest.param(
            _API_SECTION.replace(
                _PUBLIC_MODULE, f".. Disabled reset:\n\n   {_PUBLIC_MODULE}"
            ),
            [_API_AUTOMODULE],
            id="commented-reset",
        ),
        pytest.param(
            _API_SECTION.replace(_PUBLIC_MODULE, ""),
            [_API_AUTOMODULE],
            id="reset-missing",
        ),
        pytest.param(
            _API_SECTION.replace(_PUBLIC_MODULE, _PUBLIC_MODULE + "._api"),
            [_API_AUTOMODULE],
            id="reset-names-another-module",
        ),
        pytest.param(
            _API_SECTION.partition(_PUBLIC_MODULE)[0],
            [_API_AUTOMODULE],
            id="reset-missing-at-end-of-page",
        ),
    ],
)
def test_automodule_checker_requires_reset(
    text: str, missing: list[str]
) -> None:
    assert _automodules_without_reset(text) == missing


_TABS = """\
.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: example.py

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: example.cu
"""


@pytest.mark.parametrize(
    "text,problems",
    [
        pytest.param(_TABS, [], id="synchronized"),
        pytest.param(
            _TABS.replace("   :sync-group: lang\n", ""),
            ["line 1: tab set lacks :sync-group: lang"],
            id="no-group",
        ),
        pytest.param(
            _TABS.replace("      :sync: cpp\n", ""),
            ["line 1: C++ tab lacks :sync: cpp"],
            id="no-key",
        ),
        pytest.param(
            _TABS.partition("   .. tab-item:: C++")[0],
            ["line 1: tab set has ['Python'], expected both"],
            id="one-language",
        ),
        pytest.param(
            _TABS.replace("Python", "128 threads").replace(
                "C++", "256 threads"
            ),
            [],
            id="not-language-tabs",
        ),
    ],
)
def test_tab_checker(text: str, problems: list[str]) -> None:
    assert _tab_problems(text) == problems


def test_figure_checker_reports_missing_file_and_alt(tmp_path: Path) -> None:
    (tmp_path / "drawn.svg").write_text("<svg/>", encoding="utf-8")
    page = """\
.. figure:: drawn.svg
   :alt: Four values and their running sum.

   A caption.

.. figure:: drawn.svg

.. image:: absent.svg
   :alt: Nothing.
"""
    assert _figure_problems(page, tmp_path) == [
        "line 6: figure drawn.svg: no :alt: text",
        "line 8: image absent.svg: file not found",
    ]


def test_statement_finder_ignores_formatting_and_other_calls() -> None:
    docstring = """\
Summary.

.. code-block:: python

    values = ct.load(counts, index=(0,), shape=(256,))
    largest = coop.exclusive_scan(
        values, scan_op="max", initial_value=0
    )
"""
    kernel = (
        "def kernel(counts):\n"
        "    values = ct.load(counts, index=(0,), shape=(256,))\n"
        "    largest = coop.exclusive_scan("
        'values, scan_op="max", initial_value=0)\n'
    )
    (block,) = _python_blocks(docstring)
    statements = _primitive_statements(block)
    assert len(statements) == 1
    assert statements == _primitive_statements(kernel)


def test_glossary_checker_reports_a_term_on_two_pages(tmp_path: Path) -> None:
    glossary = ".. glossary::\n   :sorted:\n\n   {}\n      Text.\n"
    (tmp_path / "tile").mkdir()
    (tmp_path / "other").mkdir()
    (tmp_path / "_build").mkdir()
    (tmp_path / "tile" / "glossary.rst").write_text(
        glossary.format("tile") + "\n   block\n      Text.\n",
        encoding="utf-8",
    )
    (tmp_path / "other" / "glossary.rst").write_text(
        glossary.format("tile") + "\n   group\n      Text.\n",
        encoding="utf-8",
    )
    (tmp_path / "_build" / "copy.rst").write_text(
        glossary.format("block"), encoding="utf-8"
    )
    assert _shared_glossary_terms(tmp_path, "tile") == [
        "tile: other/glossary.rst, tile/glossary.rst"
    ]
    assert _shared_glossary_terms(tmp_path, "python") == []


def test_inline_code_finder(tmp_path: Path) -> None:
    (tmp_path / "prose.rst").write_text(
        "Run it:\n\n.. code-block:: bash\n\n   python scan.py\n",
        encoding="utf-8",
    )
    (tmp_path / "kernel.rst").write_text(
        ".. code-block:: cpp\n\n   auto sums = coop::exclusive_sum(counts);\n",
        encoding="utf-8",
    )
    (tmp_path / "short.rst").write_text(
        ".. code:: python\n\n   sums = coop.exclusive_sum(values)\n",
        encoding="utf-8",
    )
    (tmp_path / "source.rst").write_text(
        ".. sourcecode:: cpp\n\n   auto sums = coop::exclusive_sum(counts);\n",
        encoding="utf-8",
    )
    assert _inline_code_pages(tmp_path) == {
        "kernel.rst",
        "short.rst",
        "source.rst",
    }


def test_examples_page_checkers(tmp_path: Path) -> None:
    scan = tmp_path / "scan.py"
    scan.write_text(
        "import cuda.coop.tile as coop\nsums = coop.exclusive_sum(values)\n",
        encoding="utf-8",
    )
    twin = tmp_path / "scan.cu"
    twin.write_text(
        "const auto sums = coop::inclusive_sum(values);\n", encoding="utf-8"
    )
    topk = tmp_path / "topk.py"
    topk.write_text("top = coop.topk_max_keys(keys, k=3)\n", encoding="utf-8")
    page = """\
.. list-table::

   * - Program
   * - :download:`scan.py`,
       :download:`scan.cu
       <scan.cu>`

       A running sum

       :func:`~cuda.coop.tile.exclusive_sum`
   * - :download:`absent.py <absent.py>`

       A program that was deleted

       :func:`~cuda.coop.tile.topk_max_keys`
"""
    assert _program_link_problems(page, tmp_path, {scan, twin, topk}) == [
        f"links a file that does not exist: {tmp_path / 'absent.py'}",
        f"no link to {topk}",
    ]
    public = {"exclusive_sum", "inclusive_sum", "topk_max_keys"}
    assert _row_primitive_problems(page, tmp_path, public) == [
        "scan.cu calls ['inclusive_sum'], and its row names ['exclusive_sum']"
    ]
