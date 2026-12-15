# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check documentation sources for mistakes that Sphinx hides.

``docs/conf.py`` suppresses docutils warnings. A ``literalinclude`` with a
missing file or marker then disappears from the built page while the build
passes. An ``automodule`` directive in ``api.rst`` also changes the module of
every entry below it until ``currentmodule`` restores the public one.

These tests read every ``literalinclude`` in CCCL: the RST pages, the header
comments of the C++ libraries, and the docstrings of the Python packages.
They read the sources as text. They need a CCCL checkout. They never import a
package or touch a GPU.
"""

from __future__ import annotations

import ast
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import takewhile
from pathlib import Path
from textwrap import dedent

import pytest

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PACKAGE_ROOT.parents[1]
_SPHINX_ROOT = _REPO_ROOT / "docs"
_DOCS_ROOT = _SPHINX_ROOT / "python" / "coop_cutlass"
_SOURCE_ROOT = _PACKAGE_ROOT / "cuda" / "coop" / "cutlass"
# The sources of the other projects, each with the folder of the pages that
# show it. Sphinx resolves an include path from that folder.
_HEADER_ROOTS = {
    _REPO_ROOT / project / headers: _SPHINX_ROOT / project / "api"
    for project, headers in (
        ("cub", "cub"),
        ("cudax", "include"),
        ("libcudacxx", "include"),
        ("thrust", "thrust"),
    )
}
_DOCSTRING_ROOTS = {
    _REPO_ROOT / "python" / package / "cuda": _SPHINX_ROOT / "python"
    for package in ("cuda_cccl", "cuda_stf")
}
# ``gen_docs.bash`` writes these folders into ``docs``. Sphinx skips them.
_BUILD_FOLDERS = ("_build", "env")

if not _DOCS_ROOT.is_dir():
    pytest.skip(
        f"documentation checks need a CCCL checkout: {_DOCS_ROOT} is missing",
        allow_module_level=True,
    )

_LITERALINCLUDE = re.compile(r"^(\s*)\.\. literalinclude::(.*)$")
_COMMENT_LEADER = re.compile(r"^\s*(//[/!]|/\*[*!]|\*)")
_START_WORD = re.compile(r"\b(?:begin|start)\b")
_LIST_MARKER = re.compile(r"^\s*(?:[-+*]|(?:\d+|#)\.)\s+")
_EXPLICIT_MARKUP = re.compile(r"\.\.\s+(?:[\w:-]+::|\[|_|\|)")
_LITERAL_DIRECTIVE = re.compile(r"\.\. (?:code|code-block|sourcecode|raw)::")
_OPTION = re.compile(r":([\w-]+):\s*(.*)")
_MARKER_OPTIONS = ("start-after", "start-at", "end-before", "end-at")
_UNIQUE_MARKER_OPTIONS = ("start-after", "end-before")
_GITHUB_BLOB = re.compile(
    r"https://github\.com/NVIDIA/cccl/blob/([^/\s>?#][^\s>?#]*)"
)
# Every directive that documents an object: the autodoc family and
# hand-written ``py:`` entries.
_AUTODOC = re.compile(r"^\s*\.\. (auto\w+|py:\w+)::")
_NOT_AN_ENTRY = ("py:module", "py:currentmodule")
_PUBLIC_MODULE = ".. currentmodule:: cuda.coop.cutlass"
_DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass(frozen=True)
class _Include:
    """One ``literalinclude`` directive and the text written above it."""

    source: Path
    line: int
    target: str
    options: dict[str, str]
    text_above: str = field(repr=False)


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

    The file name sits on the directive line or, as in the package
    docstrings, on the line below it. Options follow until a blank line.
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
                text_above="\n".join(lines[:index]),
            )
        )
    return includes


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
        if page.relative_to(docs_root).parts[0] not in _BUILD_FOLDERS
        for include in _parse_includes(page.read_text(encoding="utf-8"), page)
    ]


def _comment_lines(text: str) -> Iterator[str]:
    """Yield each line of a header with only its Doxygen comment text.

    The ``//!`` or ``*`` that starts a comment line becomes spaces, so that
    the comment text keeps its indentation. A line of code becomes ``x``,
    which ends the comment above it.
    """
    in_block = False  # Between ``/**`` and ``*/``.
    for line in text.splitlines():
        leader = _COMMENT_LEADER.match(line)
        kind = leader[1] if leader else ""
        if not in_block and not kind.startswith("/"):
            yield "x"
            continue
        yield " " * len(leader[0]) + line[leader.end() :] if leader else line
        in_block = (in_block or kind.startswith("/*")) and "*/" not in line


def _header_includes(header_root: Path) -> list[_Include]:
    """Return the includes in the comments of the headers in ``header_root``."""
    includes = []
    for header in sorted(header_root.rglob("*")):
        if not header.is_file():
            continue
        # A folder of headers can also hold a file that is not text.
        text = header.read_text(encoding="utf-8", errors="replace")
        if "literalinclude::" not in text:
            continue
        includes += _parse_includes("\n".join(_comment_lines(text)), header)
    return includes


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
    after = options.get("start-after")
    if after and not options.keys() & {"end-before", "end-at"}:
        end = _START_WORD.sub("end", after)
        hits = [n for n, line in enumerate(lines, 1) if end in line]
        if hits and end != after:
            problems.append(
                f":start-after: {after!r} has no :end-before:, "
                f"but line {hits[0]} has {end!r}"
            )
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


def _include_path(target: str, directory: Path) -> Path:
    if target.startswith("/"):
        return (_SPHINX_ROOT / target.lstrip("/")).resolve()
    return (directory / target).resolve()


def _include_problems(include: _Include, directory: Path) -> list[str]:
    """Check the file and markers of one directive read from ``directory``."""
    path = _include_path(include.target, directory)
    if not path.is_file():
        return [f"file not found: {path}"]
    lines = path.read_text(encoding="utf-8").splitlines()
    return _marker_problems(lines, include.options)


def _link_problems(include: _Include) -> list[str]:
    """Require a GitHub link to the included file above a docstring include."""
    path = _include_path(include.target, _DOCS_ROOT)
    repo_path = Path(os.path.relpath(path, _REPO_ROOT)).as_posix()
    paths = _GITHUB_BLOB.findall(include.text_above)
    if any(path.endswith("/" + repo_path) for path in paths):
        return []
    return [f"no GitHub link to {repo_path} above the directive"]


def _automodules_without_reset(text: str) -> list[str]:
    """List the ``automodule`` directives that leave their module current.

    ``.. currentmodule:: cuda.coop.cutlass`` must follow each one before the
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


def _label(include: _Include) -> str:
    source = include.source.relative_to(_REPO_ROOT).as_posix()
    return f"{source}:{include.line}"


def _report(include: _Include, problems: list[str]) -> str:
    header = f"{_label(include)}: literalinclude {include.target}"
    return "\n  ".join([header, *problems])


def _params(collect, roots: dict[Path, Path]) -> list:
    return [
        pytest.param(include, pages, id=_label(include))
        for source_root, pages in roots.items()
        for include in collect(source_root)
    ]


_PAGE_INCLUDES = _page_includes(_SPHINX_ROOT)
_DOCSTRING_INCLUDES = _docstring_includes(_SOURCE_ROOT)
_HEADER_INCLUDES = _params(_header_includes, _HEADER_ROOTS)
_OTHER_DOCSTRING_INCLUDES = _params(_docstring_includes, _DOCSTRING_ROOTS)


def test_literalincludes_were_found() -> None:
    assert _PAGE_INCLUDES, f"no literalinclude under {_SPHINX_ROOT}"
    assert _DOCSTRING_INCLUDES, f"no literalinclude under {_SOURCE_ROOT}"
    assert _HEADER_INCLUDES, "no literalinclude in a header"
    assert _OTHER_DOCSTRING_INCLUDES, "no literalinclude in another package"


def test_source_and_page_folders_exist() -> None:
    # The docs build writes each ``api`` folder into the folder of its project.
    pages = [api.parent for api in _HEADER_ROOTS.values()]
    for folder in [*_HEADER_ROOTS, *_DOCSTRING_ROOTS, *pages]:
        assert folder.is_dir(), f"{folder} is missing"


@pytest.mark.parametrize("include", _PAGE_INCLUDES, ids=_label)
def test_page_literalinclude_finds_file_and_markers(include: _Include) -> None:
    problems = _include_problems(include, include.source.parent)
    assert not problems, _report(include, problems)


@pytest.mark.parametrize("include", _DOCSTRING_INCLUDES, ids=_label)
def test_docstring_literalinclude_finds_file_markers_and_link(
    include: _Include,
) -> None:
    # Docstrings render on api.rst, so Sphinx resolves their includes there.
    problems = _include_problems(include, _DOCS_ROOT) + _link_problems(include)
    assert not problems, _report(include, problems)


@pytest.mark.parametrize(
    "include,pages", _HEADER_INCLUDES + _OTHER_DOCSTRING_INCLUDES
)
def test_other_literalinclude_finds_file_and_markers(
    include: _Include, pages: Path
) -> None:
    problems = _include_problems(include, pages)
    assert not problems, _report(include, problems)


def test_api_automodules_restore_public_module() -> None:
    api = _DOCS_ROOT / "api.rst"
    missing = _automodules_without_reset(api.read_text(encoding="utf-8"))
    page = api.relative_to(_REPO_ROOT).as_posix()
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

.. literalinclude:: example.py
   :start-after: # begin
"""


def test_include_checker_reports_broken_directives(tmp_path: Path) -> None:
    (tmp_path / "example.py").write_text(_EXAMPLE_FILE, encoding="utf-8")
    includes = _parse_includes(_EXAMPLE_PAGE, tmp_path / "page.rst")
    problems = [_include_problems(include, tmp_path) for include in includes]

    assert [include.line for include in includes] == [1, 5, 8, 14, 18, 20]
    assert problems == [
        [],
        [":end-before: '# end' matches 2 lines (3, 5), expected 1"],
        [
            ":end-before: '# begin' matches 0 lines below the start marker "
            "(found on line 1)"
        ],
        [":end-before: '# absent' matches 0 lines"],
        [f"file not found: {tmp_path / 'absent.py'}"],
        [":start-after: '# begin' has no :end-before:, but line 3 has '# end'"],
    ]


_EXAMPLE_HEADER = """\
//! @rst
//! .. literalinclude:: ../../../cub/test/example.cu
//!     :start-after: example-begin sum
//!     :end-before: example-end sum-init
//!
//!  .. literalinclude:: ../../../cub/test/example.cu
//!      :start-after: example-begin sum-init
//!      :end-before: example-end absent
//! @endrst
using policy = detail::sum::
  policy;

/**
 * @rst
 * .. literalinclude:: ../../../cub/test/absent.cu
 * @endrst
 */
"""
_EXAMPLE_TEST = """\
// example-begin sum
// example-end sum
// example-begin sum-init
// example-end sum-init
"""


def test_header_checker_reports_broken_directives(tmp_path: Path) -> None:
    headers = tmp_path / "cub" / "cub"
    tests = tmp_path / "cub" / "test"
    headers.mkdir(parents=True)
    tests.mkdir()
    (headers / "example.cuh").write_text(_EXAMPLE_HEADER, encoding="utf-8")
    (tests / "example.cu").write_text(_EXAMPLE_TEST, encoding="utf-8")
    includes = _header_includes(headers)
    pages = tmp_path / "docs" / "cub" / "api"
    problems = [_include_problems(include, pages) for include in includes]

    assert [include.line for include in includes] == [2, 6, 15]
    assert problems == [
        [
            ":start-after: 'example-begin sum' matches 2 lines (1, 3), "
            "expected 1"
        ],
        [":end-before: 'example-end absent' matches 0 lines"],
        [f"file not found: {tests / 'absent.cu'}"],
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
"""
    includes = _parse_includes(page, tmp_path / "page.rst")
    assert [(item.line, item.target) for item in includes] == [
        (7, "nested.py"),
        (13, "listed.py"),
        (19, "after-example.py"),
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


def test_root_relative_include_finds_file_and_link() -> None:
    target = "/python/coop_cutlass/debugger_walkthrough.py"
    link = f"https://github.com/NVIDIA/cccl/blob/main/docs{target}"
    (include,) = _parse_includes(
        f"{link}\n\n.. literalinclude:: {target}", _DOCS_ROOT / "api.rst"
    )
    assert _include_problems(include, _DOCS_ROOT) == []
    assert _link_problems(include) == []


_EXAMPLE_MODULE = '''\
def scan():
    """Scan values.

    `Full example and test on GitHub
    <https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/examples/scan.py>`__

    .. literalinclude::
        ../../../python/cuda_coop_cutlass/examples/scan.py
        :language: python
    """
'''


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


@pytest.mark.parametrize(
    "original,replacement,valid",
    [
        ("main", "feature/scan", True),
        ("main", "v3.0", True),
        ("main", "a" * 40, True),
        ("scan.py>", "reduce.py>", False),
        ("NVIDIA/cccl", "other/cccl", False),
        ("NVIDIA/cccl", "NVIDIA/other", False),
        ("blob/main", "tree/main", False),
    ],
)
def test_docstring_checker_requires_link_to_included_file(
    tmp_path: Path, original: str, replacement: str, valid: bool
) -> None:
    module = tmp_path / "example.py"
    module.write_text(
        _EXAMPLE_MODULE.replace(original, replacement), encoding="utf-8"
    )
    (include,) = _docstring_includes(tmp_path)

    assert (include.line, include.options) == (7, {"language": "python"})
    if valid:
        assert _link_problems(include) == []
    else:
        assert _link_problems(include) == [
            "no GitHub link to python/cuda_coop_cutlass/examples/scan.py "
            "above the directive"
        ]


_API_SECTION = f"""\
.. automodule:: cuda.coop.cutlass._temp_storage
   :no-members:

{_PUBLIC_MODULE}

.. autoclass:: TempStorage
"""
_API_AUTOMODULE = "line 1: .. automodule:: cuda.coop.cutlass._temp_storage"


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
            _API_SECTION.replace(_PUBLIC_MODULE, _PUBLIC_MODULE + "._types"),
            [_API_AUTOMODULE],
            id="reset-names-another-module",
        ),
        pytest.param(
            _API_SECTION.partition(_PUBLIC_MODULE)[0],
            [_API_AUTOMODULE],
            id="reset-missing-at-end-of-page",
        ),
        pytest.param(
            ".. automodule:: cuda.coop.cutlass._group_reduce\n" + _API_SECTION,
            ["line 1: .. automodule:: cuda.coop.cutlass._group_reduce"],
            id="stacked-automodules-share-one-reset",
        ),
    ],
)
def test_automodule_checker_requires_reset(
    text: str, missing: list[str]
) -> None:
    assert _automodules_without_reset(text) == missing
