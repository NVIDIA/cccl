# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Keep the Tile documentation explorers generated, complete and truthful.

An explorer draws one case from a table that ``tile_explorer_cases`` writes
from the reference model. These tests read the tables as text and data. They
need no browser and no GPU. ``test_explorer_reference.py`` checks the model
itself against kernels.
"""

from __future__ import annotations

import ast
import functools
import inspect
import re
from itertools import dropwhile, takewhile
from pathlib import Path

import pytest

from ...support import tile_explorer_cases as cases
from ...support.paths import PACKAGE_ROOT, REPO_ROOT

_EXTENSION = REPO_ROOT / "docs" / "_ext" / "coop_visualization.py"
_API = PACKAGE_ROOT / "cuda" / "coop" / "tile" / "_api.py"
_CI_SCRIPT = REPO_ROOT / "ci" / "test_cuda_coop_tile.sh"
_HELPER = cases.STATIC / "coop-tile.js"
_DOCS_ROOT = REPO_ROOT / "docs" / "tile"
_DIRECTIVE = ".. coop-visualization:: "

# A Tile explorer shows values at positions. The compiler chooses how the
# kernel's workers compute them, so an explorer does not describe that.
# Argument names such as block_threads are single words and do not match.
_PHYSICAL_WORDS = re.compile(
    r"\b(threads?|lanes?|warps?|shared memory|barriers?|registers?)\b",
    re.IGNORECASE,
)

_FAMILIES = sorted(cases.TABLES)


def _table(family: str) -> dict:
    return cases.TABLES[family]()


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return []


def _extension_table(name: str) -> dict[str, str]:
    tree = ast.parse(_EXTENSION.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in the Sphinx extension")


def _registered_explorers() -> dict[str, str]:
    return _extension_table("_TILE_EXPLORERS")


def _default_case(table: dict) -> dict:
    """The case an explorer draws before the reader changes anything."""
    function = table["default_function"]
    settings = {}
    for control in table["controls"]:
        if not cases._shown(control, function, settings):
            continue
        offered = cases._choices(control, function, settings)
        values = [choice["value"] for choice in offered]
        default = control["default"]
        settings[control["id"]] = default if default in values else values[0]
    return table["cases"][cases.case_key(function, settings)]


def _fallbacks() -> dict[str, tuple[Path, list[str]]]:
    """Each explorer under docs/tile: its page and its fallback lines."""
    found: dict[str, tuple[Path, list[str]]] = {}
    for page in sorted(_DOCS_ROOT.rglob("*.rst")):
        lines = page.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines):
            if not line.startswith(_DIRECTIVE):
                continue
            name = line.removeprefix(_DIRECTIVE).strip()
            assert name not in found, f"{name} is on two pages"
            body = takewhile(
                lambda text: not text.strip() or text.startswith("   "),
                lines[number + 1 :],
            )
            found[name] = (page, [text.strip() for text in body])
    return found


def _api_parameters() -> dict[str, set[str]]:
    """The parameter names of each public function."""
    tree = ast.parse(_API.read_text(encoding="utf-8"))
    return {
        node.name: {
            argument.arg
            for argument in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            )
            # A parameter annotated None exists to reject its use.
            if ast.unparse(argument.annotation) != "None"
        }
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }


# The keyword that names an operation, and where the package lists the
# names it accepts.
_OPERATION_TABLES = {
    "scan_op": ("scan.py", "_SCAN_OP_TO_KIND"),
    "binary_op": ("reduce.py", "_BINARY_OP_TO_KIND"),
}


def _operations(keyword: str) -> set[str]:
    """The operation names that ``keyword`` accepts."""
    module, name = _OPERATION_TABLES[keyword]
    source = PACKAGE_ROOT / "cuda" / "coop" / "tile" / "_block" / module
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            return set(ast.literal_eval(node.value)) - {None}
    raise AssertionError(f"{name} not found")


def _keyword_values(statement: str) -> dict[str, object]:
    """The literal keyword values of the primitive call in ``statement``."""
    for node in ast.walk(ast.parse(statement)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            return {
                keyword.arg: ast.literal_eval(keyword.value)
                for keyword in node.keywords
            }
    raise AssertionError(f"no call in: {statement}")


def _call_shape(statement: str) -> tuple[str, int, tuple[str, ...]]:
    """The primitive a statement calls and the keywords it passes."""
    for node in ast.walk(ast.parse(statement)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "coop"
        ):
            return (
                node.func.attr,
                len(node.args),
                tuple(sorted(k.arg for k in node.keywords)),
            )
    raise AssertionError(f"no primitive call in: {statement}")


def _tested_call_shapes() -> set[tuple[str, int, tuple[str, ...]]]:
    sources = sorted((PACKAGE_ROOT / "examples").glob("*.py"))
    sources += sorted(
        (PACKAGE_ROOT / "tests/integration/docs").glob(
            "test_*_documentation.py"
        )
    )
    shapes = set()
    for source in sources:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Assign, ast.Expr)):
                try:
                    shapes.add(_call_shape(ast.unparse(node)))
                except AssertionError:
                    continue
    return shapes


def test_explorers_tables_and_family_pages_are_the_same_nine() -> None:
    assert len(_FAMILIES) == 9
    tables = {
        cases.explorer_of(family): cases.path_of(family).name
        for family in _FAMILIES
    }
    assert _registered_explorers() == tables
    # No case file is left from a table that is gone.
    on_disk = sorted(
        path.name for path in cases.STATIC.glob("coop-tile-*.cases.js")
    )
    assert on_disk == sorted(tables.values())
    pages = sorted(
        page.stem
        for page in (_DOCS_ROOT / "primitives").glob("*.rst")
        if page.stem != "index"
    )
    assert pages == _FAMILIES
    assert _HELPER.is_file()


@pytest.mark.parametrize("family", _FAMILIES)
def test_case_table_on_disk_is_current(family: str) -> None:
    path = cases.path_of(family)
    assert path.is_file(), path
    assert path.read_text(encoding="utf-8") == cases.render(_table(family)), (
        "regenerate with: python -m tests.support.tile_explorer_cases --write"
    )
    assert cases.parse(path.read_text(encoding="utf-8")) == _table(family)


@pytest.mark.parametrize("family", _FAMILIES)
def test_every_setting_has_a_complete_case(family: str) -> None:
    table = _table(family)
    functions = [function["id"] for function in table["functions"]]
    assert table["default_function"] in functions
    assert table["caption"]
    # A button shows the whole name of its function. The name may only hold
    # zero-width spaces, where a narrow button breaks the line.
    for function in table["functions"]:
        assert function["label"].replace("\u200b", "") == function["id"]
    expected = {
        cases.case_key(function, settings)
        for function in functions
        for settings in cases.settings_of(table, function)
    }
    assert table["cases"].keys() == expected
    for key, case in table["cases"].items():
        rows = {row["id"]: row for row in case["rows"]}
        assert case["detail"] and case["summary"], key
        assert [line["language"] for line in case["call"]] == ["Python", "C++"]
        assert case["frames"], key
        for frame in case["frames"]:
            assert frame["label"] and frame["description"], key
            assert frame["cells"].keys() <= rows.keys(), key
            for name, cells in frame["cells"].items():
                assert len(cells) == rows[name]["count"], (key, name)
            # A cell may point at the positions its value came from.
            sentences = []
            for cells in frame["cells"].values():
                for cell in cells:
                    if not isinstance(cell, dict):
                        continue
                    sources = [
                        *cell.get("u", []),
                        *filter(None, [cell.get("f")]),
                    ]
                    for name, position in sources:
                        assert 0 <= position < rows[name]["count"], key
                    if "e" in cell:
                        sentences.append(cell["e"])
            # A sentence is a value's accessible name, so no two are alike.
            # Every drawn cell carries its own, and the script's default is
            # unused. An empty position is None.
            assert len(set(sentences)) == len(sentences), key
            assert len(sentences) == sum(
                cell is not None
                for cells in frame["cells"].values()
                for cell in cells
            ), key
        for row in rows.values():
            if "addresses" in row:
                assert len(row["addresses"]) == row["count"], key
        if "selected" in case:
            name, _, index = case["selected"].partition(":")
            first = case["frames"][0]["cells"][name]
            assert first[int(index)] is not None, key


@pytest.mark.parametrize("family", _FAMILIES)
def test_control_defaults_are_choices(family: str) -> None:
    table = _table(family)
    for control in table["controls"]:
        choices = control["choices"]
        lists = [choices] if isinstance(choices, list) else choices.values()
        offered = set()
        for listed in lists:
            values = [choice["value"] for choice in listed]
            assert values, control["id"]
            assert len(set(values)) == len(values), control["id"]
            offered.update(values)
        # The explorer falls back to the first choice of a function that
        # does not list the default, so the default need only be offered
        # somewhere.
        assert control["default"] in offered, control["id"]


@pytest.mark.parametrize("family", _FAMILIES)
def test_a_control_that_follows_another_follows_an_earlier_one(
    family: str,
) -> None:
    """``by`` names an earlier control, with choices for each of its values."""
    earlier: dict[str, set[str]] = {}
    for control in _table(family)["controls"]:
        choices = control["choices"]
        if "by" in control:
            assert control["by"] in earlier, control["id"]
            assert choices.keys() == earlier[control["by"]], control["id"]
        lists = [choices] if isinstance(choices, list) else choices.values()
        earlier[control["id"]] = {
            choice["value"] for listed in lists for choice in listed
        }


@pytest.mark.parametrize("family", _FAMILIES)
def test_explorer_text_describes_values_not_workers(family: str) -> None:
    found = sorted(
        {
            f"{match[0]!r} in: {text}"
            for text in _strings(_table(family))
            for match in [_PHYSICAL_WORDS.search(text)]
            if match
        }
    )
    assert not found, "\n".join(found)


@pytest.mark.parametrize("family", _FAMILIES)
def test_default_call_matches_a_tested_kernel(family: str) -> None:
    python = _default_case(_table(family))["call"][0]["text"]
    assert _call_shape(python) in _tested_call_shapes(), python


@pytest.mark.parametrize("family", _FAMILIES)
def test_every_call_line_is_a_real_call(family: str) -> None:
    """Each printed call names the case's function and real parameters."""
    from cuda.coop.tile import _api

    parameters = _api_parameters()
    for key, case in _table(family)["cases"].items():
        function = key.partition("|")[0]
        python, cpp = (line["text"] for line in case["call"])
        name, positional, keywords = _call_shape(python)
        assert name == function, key
        assert set(keywords) <= parameters[function], key
        inspect.signature(getattr(_api, name)).bind(
            *([None] * positional), **dict.fromkeys(keywords)
        )
        passed = _keyword_values(python)
        for keyword in _OPERATION_TABLES.keys() & passed.keys():
            assert passed[keyword] in _operations(keyword), key
        # A C++ call may name an axis: coop::sum<1>(matrix).
        assert re.search(rf"\bcoop::{function}[(<]", cpp), key


# The function object of each operation in C++, written out so that a wrong
# table in the generator fails here.
_CPP_FUNCTORS = {
    "+": "cuda::std::plus<>{}",
    "*": "cuda::std::multiplies<>{}",
    "min": "cuda::minimum<>{}",
    "max": "cuda::maximum<>{}",
}


def _api_defaults(function: str) -> dict[str, object]:
    """The default of each parameter of a public function that has one."""
    tree = ast.parse(_API.read_text(encoding="utf-8"))
    (node,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == function
    ]
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    with_default = positional[len(positional) - len(args.defaults) :]
    pairs = [
        *zip(with_default, args.defaults),
        *zip(args.kwonlyargs, args.kw_defaults),
    ]
    return {
        argument.arg: ast.literal_eval(default)
        for argument, default in pairs
        if default is not None
    }


def _numbers(text: str) -> list[int]:
    return [int(number) for number in re.findall(r"\d+", text)]


def test_scan_explorer_text_matches_its_setting() -> None:
    """Each result is the model's and combines the start with the positions
    it names, its sentence gives those numbers, and both call lines make the
    call of the setting."""
    from ...support import tile_reference

    table = cases.scan_table()
    for function, (inclusive, start_name) in cases.SCAN_FUNCTIONS.items():
        named_operation = function.endswith("_scan")
        for settings in cases.settings_of(table, function):
            key = cases.case_key(function, settings)
            case = table["cases"][key]
            scan_op = settings.get("scan_op", "+")
            start = None
            if settings[start_name] != cases.NOT_PASSED:
                start = int(settings[start_name])
            size = len(cases.SCAN_VALUES) // int(settings["tiles"])
            results = case["frames"][0]["cells"]["result"]
            combine = tile_reference.SCAN_OPERATIONS[scan_op]
            for first in range(0, len(cases.SCAN_VALUES), size):
                values = cases.SCAN_VALUES[first : first + size]
                expected = tile_reference.scan(
                    values, inclusive=inclusive, scan_op=scan_op, start=start
                )
                for index, cell in enumerate(results[first : first + size]):
                    assert cell["v"] == expected[index], key
                    # A result names the positions of its own tile.
                    last = first + index + (1 if inclusive else 0)
                    used = [position for _, position in cell["u"]]
                    assert used == list(range(first, last)), key
                    terms = [] if start is None else [start]
                    terms += [cases.SCAN_VALUES[position] for position in used]
                    named, _, combined = cell["e"].partition(": ")
                    assert named.endswith(f"result[{index}] is {cell['v']}"), (
                        key
                    )
                    # A sum with nothing before it is zero.
                    value = functools.reduce(combine, terms) if terms else 0
                    assert value == cell["v"], key
                    if len(terms) > 1:
                        assert _numbers(combined) == terms, key

            python, cpp = (line["text"] for line in case["call"])
            setting = {}
            arguments = ["values"]
            if named_operation:
                setting["scan_op"] = scan_op
                arguments.append(_CPP_FUNCTORS[scan_op])
            if start is not None:
                setting[start_name] = start
                arguments.append(str(start))
            assert _keyword_values(python) == setting, key
            assert f"coop::{function}({', '.join(arguments)});" in cpp, key
            assert ("up to and including" in case["detail"]) == inclusive, key


def test_reduce_explorer_text_matches_its_setting() -> None:
    """Each result is the model's and combines the positions it names, its
    sentence gives those numbers, both call lines make the call of the
    setting, and the detail names the row or the column."""
    from ...support import tile_reference

    table = cases.reduce_table()
    for function in cases.REDUCE_FUNCTIONS:
        for settings in cases.settings_of(table, function):
            key = cases.case_key(function, settings)
            case = table["cases"][key]
            options = cases._reduce_options(function, settings)
            shape, axis, keepdims, broadcast, binary_op = options
            expected, result_shape = tile_reference.reduce(
                cases.REDUCE_VALUES,
                shape,
                axis=axis,
                keepdims=keepdims,
                broadcast=broadcast,
                binary_op=binary_op,
            )
            results = case["frames"][0]["cells"]["result"]
            assert [cell["v"] for cell in results] == expected, key
            assert case["summary"] == (
                f"result, shape {result_shape!r}: "
                + ", ".join(map(str, expected))
            ), key
            combine = tile_reference.REDUCE_OPERATIONS[binary_op]
            for cell in results:
                used = [cases.REDUCE_VALUES[index] for _, index in cell["u"]]
                assert functools.reduce(combine, used) == cell["v"], key
                named, _, combined = cell["e"].partition(": ")
                assert named.endswith(f" is {cell['v']}"), key
                assert _numbers(combined) == used, key

            python, cpp = (line["text"] for line in case["call"])
            passed = {**_api_defaults(function), **_keyword_values(python)}
            setting = {
                "axis": axis,
                "keepdims": keepdims,
                "broadcast": broadcast,
            }
            if function == "reduce":
                setting["binary_op"] = binary_op
            assert {name: passed[name] for name in setting} == setting, key
            reduced = sorted(
                int(one) for one in re.findall(rf"coop::{function}<(\d)>", cpp)
            )
            if len(shape) == 1:
                assert reduced == ([] if broadcast else [0]), key
            else:
                assert reduced == ([0, 1] if axis is None else [axis]), key
            if function == "reduce":
                calls = cpp.count("coop::reduce")
                assert cpp.count(_CPP_FUNCTORS[binary_op]) == calls, key

            along = axis if len(shape) == 2 else None
            named = {1: {"row"}, 0: {"column"}}.get(along, set())
            words = set(re.findall(r"\b(row|column)\b", case["detail"]))
            assert words == named, key


def test_topk_explorer_text_matches_its_setting() -> None:
    """Both call lines pass the counts of the setting, the detail names the
    end of the order the function selects from, and each result's sentence
    gives its position, its key and where the key came from."""
    table = cases.topk_table()
    for function, (largest, pairs) in cases.TOPK_FUNCTIONS.items():
        for settings in cases.settings_of(table, function):
            key = cases.case_key(function, settings)
            case = table["cases"][key]
            _, k, valid = cases._topk_options(settings)
            python, cpp = (line["text"] for line in case["call"])
            passed = {**_api_defaults(function), **_keyword_values(python)}
            assert (passed["k"], passed["valid_items"]) == (k, valid), key
            counts = [k] if valid is None else [k, valid]
            tiles = ["keys", "values"] if pairs else ["keys"]
            arguments = ", ".join([*tiles, *map(str, counts)])
            assert f"coop::{function}({arguments});" in cpp, key
            words = set(re.findall(r"\b(largest|smallest)\b", case["detail"]))
            assert words <= {"largest" if largest else "smallest"}, key

            frame = case["frames"][0]["cells"]
            for name in ("result", "result_values")[: 2 if pairs else 1]:
                for index, cell in enumerate(frame[name]):
                    if "f" not in cell:
                        continue
                    source = [index, cell["v"], cell["f"][1]]
                    assert _numbers(cell["e"])[:3] == source, key


def test_cpp_calls_are_generated_and_compiled() -> None:
    """The frontend stage compiles every C++ call an explorer prints."""
    path = cases.CPP_CALLS
    assert path.is_file(), path
    assert path.read_text(encoding="utf-8") == cases.render_cpp_calls(), (
        "regenerate with: python -m tests.support.tile_explorer_cases --write"
    )
    for family in _FAMILIES:
        for call in cases.cpp_calls(_table(family)):
            assert call in path.read_text(encoding="utf-8"), call
    script = _CI_SCRIPT.read_text(encoding="utf-8")
    start = script.index("for name in ")
    compiled = script[start : script.index("; do", start)].split()
    name = path.stem.removeprefix("tile_cpp_")
    assert name in compiled, (
        f"{name} is not in the frontend loop of the CI script"
    )


def test_every_explorer_is_on_its_family_page() -> None:
    pages = {name: page for name, (page, _) in _fallbacks().items()}
    assert pages == {
        cases.explorer_of(family): _DOCS_ROOT / "primitives" / f"{family}.rst"
        for family in _FAMILIES
    }


@pytest.mark.parametrize("family", _FAMILIES)
def test_fallback_shows_the_default_case(family: str) -> None:
    """Without JavaScript a reader sees the same case as the explorer draws."""
    _, fallback = _fallbacks()[cases.explorer_of(family)]
    case = _default_case(_table(family))
    text = " ".join(fallback)
    for line in case["call"]:
        assert f"``{line['text']}``" in text, line["text"]

    start = fallback.index(".. code-block:: text")
    # The table is the first block of lines under the directive.
    table = dropwhile(lambda line: not line, fallback[start + 1 :])
    rows = [line.split() for line in takewhile(bool, table)]
    shown = {row[0]: row[1:] for row in rows}
    frame = case["frames"][-1]["cells"]
    # A position that is not drawn is written as three dots.
    expected = {
        row["label"]: [
            "..."
            if cell is None
            else str(cell["v"] if isinstance(cell, dict) else cell)
            for cell in frame[row["id"]]
        ]
        for row in case["rows"]
    }
    # The first row names the positions: its own labels when it has them.
    first = case["rows"][0]
    positions = first.get("addresses") or range(first["count"])
    expected["position"] = [str(position) for position in positions]
    assert shown == expected


@pytest.mark.parametrize("family", _FAMILIES)
def test_api_entries_link_to_the_family_page(family: str) -> None:
    pages = _extension_table("_TILE_API_PAGES")
    assert set(pages.values()) == set(_FAMILIES)
    assert _extension_table("_TILE_PAGE_TITLES").keys() == set(_FAMILIES)
    table = _table(family)
    documented = table["reference"]
    assert {function["id"] for function in table["functions"]} <= set(
        documented
    )
    assert set(documented) <= _api_parameters().keys()
    for name in documented:
        assert pages.get(name) == family, name
    assert sorted(n for n, page in pages.items() if page == family) == sorted(
        documented
    )


def test_reference_scan_matches_hand_computed_values() -> None:
    from ...support import tile_reference

    values = [2, 1, 3, 2]
    assert tile_reference.scan(values, inclusive=False) == [0, 2, 3, 6]
    assert tile_reference.scan(values, inclusive=True) == [2, 3, 6, 8]
    assert tile_reference.scan(values, inclusive=False, start=10) == [
        10,
        12,
        13,
        16,
    ]
    assert tile_reference.scan(values, inclusive=True, start=10) == [
        12,
        13,
        16,
        18,
    ]
    assert tile_reference.scan(
        values, inclusive=False, scan_op="max", start=0
    ) == [0, 2, 2, 3]
    assert tile_reference.scan(values, inclusive=True, scan_op="*") == [
        2,
        2,
        6,
        12,
    ]
    with pytest.raises(ValueError):
        tile_reference.scan(values, inclusive=False, scan_op="max")


def test_reference_reduce_matches_hand_computed_values() -> None:
    from ...support import tile_reference

    values = [2, 1, 3, 2, 4, 1, 2, 3]
    reduce = tile_reference.reduce
    assert reduce(values, (8,)) == ([18], ())
    assert reduce(values, (8,), axis=0, keepdims=True) == ([18], (1,))
    assert reduce(values, (8,), broadcast=True) == ([18] * 8, (8,))
    assert reduce(values, (2, 4)) == ([18], ())
    assert reduce(values, (2, 4), keepdims=True) == ([18], (1, 1))
    assert reduce(values, (2, 4), axis=1) == ([8, 10], (2,))
    assert reduce(values, (2, 4), axis=-1, keepdims=True) == (
        [8, 10],
        (2, 1),
    )
    assert reduce(values, (2, 4), axis=0) == ([6, 2, 5, 5], (4,))
    assert reduce(values, (2, 4), axis=0, keepdims=True) == (
        [6, 2, 5, 5],
        (1, 4),
    )
    assert reduce(values, (2, 4), axis=(0, 1), keepdims=True) == (
        [18],
        (1, 1),
    )
    assert reduce(values, (2, 4), axis=1, broadcast=True) == (
        [8, 8, 8, 8, 10, 10, 10, 10],
        (2, 4),
    )
    assert reduce(values, (2, 4), axis=0, broadcast=True) == (
        [6, 2, 5, 5, 6, 2, 5, 5],
        (2, 4),
    )
    assert reduce(values, (2, 4), axis=1, binary_op="min") == ([1, 1], (2,))
    assert reduce(values, (2, 4), axis=1, binary_op="max") == ([3, 4], (2,))
    assert reduce(values, (2, 4), axis=0, binary_op="*") == (
        [8, 1, 6, 6],
        (4,),
    )
    # The model rejects what a kernel rejects.
    for axis in (2, -3, (1, 1), (1, -1)):
        with pytest.raises(ValueError):
            reduce(values, (2, 4), axis=axis)
    with pytest.raises(ValueError):
        reduce(values[:5], (2, 4))


def test_reference_topk_matches_hand_computed_values() -> None:
    from ...support import tile_reference

    keys = [5, 2, 8, 1, 9, 3, 7, 4]
    topk = tile_reference.topk
    assert topk(keys, k=3, largest=True) == [7, 8, 9]
    assert topk(keys, k=3, largest=False) == [1, 2, 3]
    assert topk(keys, k=3, largest=True, valid_items=5) == [5, 8, 9]
    assert topk(keys, k=5, largest=False, valid_items=3) == [2, 5, 8]
    assert topk(keys, k=0, largest=True) == []
    assert topk(keys, k=3, largest=True, valid_items=0) == []
    assert topk(keys, k=8, largest=True, valid_items=8) == sorted(keys)
    # Equal keys at the cutoff: the result holds as many as fit.
    assert topk([4, 7, 8, 1, 9, 4, 7, 2], k=3, largest=True) == [7, 8, 9]
    # The model rejects what a kernel rejects.
    for k, valid_items in ((-1, None), (9, None), (3, -1), (3, 9)):
        with pytest.raises(ValueError):
            topk(keys, k=k, largest=True, valid_items=valid_items)


def test_topk_explorer_draws_a_result_the_model_permits() -> None:
    """The selected positions hold the model's keys, each position once."""
    table = cases.topk_table()
    for function, (largest, pairs) in cases.TOPK_FUNCTIONS.items():
        for settings in cases.settings_of(table, function):
            keys, k, valid = cases._topk_options(settings)
            case = table["cases"][cases.case_key(function, settings)]
            frame = case["frames"][0]["cells"]
            defined = [cell for cell in frame["result"] if "f" in cell]
            sources = [cell["f"][1] for cell in defined]
            assert len(set(sources)) == len(sources), settings
            assert all(source < (valid or len(keys)) for source in sources)
            assert [cell["v"] for cell in defined] == [
                keys[source] for source in sources
            ]
            expected = tile_reference_topk(keys, k, largest, valid)
            assert sorted(cell["v"] for cell in defined) == expected
            # The defined positions come first and the rest are undefined.
            undefined = frame["result"][len(defined) :]
            assert all(cell["v"] == "?" for cell in undefined), settings
            if pairs:
                for key, value in zip(frame["result"], frame["result_values"]):
                    if "f" in key:
                        assert value["f"] == ["values", key["f"][1]]
                        assert value["v"] == cases.TOPK_VALUES[key["f"][1]]
                    else:
                        assert value["v"] == "?"


def tile_reference_topk(keys, k, largest, valid):
    from ...support import tile_reference

    return tile_reference.topk(keys, k=k, largest=largest, valid_items=valid)


# -- Exchange and shuffle -----------------------------------------------------


def test_reference_exchange_matches_hand_computed_values() -> None:
    from ...support import tile_reference

    values = [5, 2, 8, 1, 9, 3, 7, 4]
    to_blocked = tile_reference.exchange_striped_to_blocked
    to_striped = tile_reference.exchange_blocked_to_striped
    # Two runs of four become four groups of two, and back.
    assert to_blocked(values, block_threads=4) == [5, 9, 2, 3, 8, 7, 1, 4]
    assert to_striped(values, block_threads=4) == [5, 8, 9, 7, 2, 1, 3, 4]
    # Four runs of two.
    assert to_blocked(values, block_threads=2) == [5, 8, 9, 7, 2, 1, 3, 4]
    assert to_striped(values, block_threads=2) == [5, 9, 2, 3, 8, 7, 1, 4]
    # One run as long as the tile changes nothing.
    assert to_blocked(values, block_threads=8) == values
    assert to_striped(values, block_threads=8) == values
    for width in (1, 2, 4, 8):
        blocked = to_blocked(values, block_threads=width)
        assert to_striped(blocked, block_threads=width) == values
        striped = to_striped(values, block_threads=width)
        assert to_blocked(striped, block_threads=width) == values
    for width in (0, 3, 16):
        with pytest.raises(ValueError):
            to_blocked(values, block_threads=width)
        with pytest.raises(ValueError):
            to_striped(values, block_threads=width)


def test_reference_shuffle_matches_hand_computed_values() -> None:
    from ...support import tile_reference

    values = [5, 2, 8, 1, 9, 3, 7, 4]
    offset = tile_reference.shuffle_offset
    rotate = tile_reference.shuffle_rotate
    assert tile_reference.shuffle_up(values) == [5, 5, 2, 8, 1, 9, 3, 7]
    assert tile_reference.shuffle_down(values) == [2, 8, 1, 9, 3, 7, 4, 4]
    assert offset(values, distance=3) == [1, 9, 3, 7, 4, 3, 7, 4]
    assert offset(values, distance=-3) == [5, 2, 8, 5, 2, 8, 1, 9]
    assert offset(values, distance=7) == [4, 2, 8, 1, 9, 3, 7, 4]
    assert offset(values, distance=-7) == [5, 2, 8, 1, 9, 3, 7, 5]
    assert offset(values, distance=0) == values
    assert offset(values) == tile_reference.shuffle_down(values)
    assert offset(values, distance=-1) == tile_reference.shuffle_up(values)
    assert rotate(values, distance=3) == [1, 9, 3, 7, 4, 5, 2, 8]
    assert rotate(values, distance=7) == [4, 5, 2, 8, 1, 9, 3, 7]
    assert rotate(values, distance=0) == values
    assert rotate(values) == [2, 8, 1, 9, 3, 7, 4, 5]
    for distance in (8, -8):
        with pytest.raises(ValueError):
            offset(values, distance=distance)
    for distance in (8, -1):
        with pytest.raises(ValueError):
            rotate(values, distance=distance)


def test_reference_exchange_shuffle_matches_recorded_kernel_results() -> None:
    """The ends of what kernels returned for the values 0, 1, 2 and so on,
    recorded when this test was written."""
    from ...support import tile_reference

    def ends(result, count):
        return result[:count], result[-count:]

    values = list(range(256))
    to_blocked = tile_reference.exchange_striped_to_blocked
    to_striped = tile_reference.exchange_blocked_to_striped
    assert ends(to_blocked(values, block_threads=32), 4) == (
        [0, 32, 64, 96],
        [159, 191, 223, 255],
    )
    assert ends(to_striped(values, block_threads=32), 4) == (
        [0, 8, 16, 24],
        [231, 239, 247, 255],
    )
    assert ends(to_blocked(values, block_threads=64), 4) == (
        [0, 64, 128, 192],
        [63, 127, 191, 255],
    )
    assert ends(to_striped(values, block_threads=64), 4) == (
        [0, 4, 8, 12],
        [243, 247, 251, 255],
    )
    assert to_blocked(values, block_threads=128)[:6] == [0, 128, 1, 129, 2, 130]
    assert to_blocked(values, block_threads=256) == values
    assert ends(tile_reference.shuffle_up(values), 3) == (
        [0, 0, 1],
        [252, 253, 254],
    )
    assert ends(tile_reference.shuffle_down(values), 3) == (
        [1, 2, 3],
        [254, 255, 255],
    )
    offset = tile_reference.shuffle_offset
    rotate = tile_reference.shuffle_rotate
    assert ends(offset(values), 3) == ([1, 2, 3], [254, 255, 255])
    assert ends(rotate(values), 3) == ([1, 2, 3], [254, 255, 0])
    values = list(range(128))
    assert ends(offset(values, distance=5), 3) == ([5, 6, 7], [125, 126, 127])
    assert ends(offset(values, distance=127), 3) == (
        [127, 1, 2],
        [125, 126, 127],
    )
    assert ends(offset(values, distance=-127), 3) == ([0, 1, 2], [125, 126, 0])
    assert ends(rotate(values, distance=3), 3) == ([3, 4, 5], [0, 1, 2])
    assert ends(rotate(values, distance=127), 3) == (
        [127, 0, 1],
        [124, 125, 126],
    )


def test_exchange_shuffle_explorer_draws_what_the_model_returns() -> None:
    """Each value, link and sentence of a case agrees with the model."""
    from ...support import tile_reference

    table = cases.exchange_shuffle_table()
    values = cases.EXCHANGE_SHUFFLE_VALUES
    drawn = cases.EXCHANGE_SHUFFLE_DRAWN
    gap = drawn.index(None)
    # The values are distinct, so a value names the one position it left.
    assert sorted(set(values)) == sorted(values)
    assert drawn[:gap] == list(range(gap))
    assert drawn[gap + 1 :] == list(range(drawn[gap + 1], len(values)))
    assert cases.EXCHANGE_SHUFFLE_GAP == f"{gap}..{drawn[gap + 1] - 1}"
    addresses = [
        cases.EXCHANGE_SHUFFLE_GAP if position is None else position
        for position in drawn
    ]
    column = {position: index for index, position in enumerate(drawn)}
    taken = re.compile(r"result\[(\d+)\] is (-?\d+), from values\[(\d+)\]")
    for function in cases.EXCHANGE_SHUFFLE_FUNCTIONS:
        model = getattr(tile_reference, function)
        for settings in cases.settings_of(table, function):
            options = cases._exchange_shuffle_options(settings)
            expected = model(values, **options)
            case = table["cases"][cases.case_key(function, settings)]
            assert [row["addresses"] for row in case["rows"]] == [
                addresses,
                addresses,
            ], settings
            (frame,) = case["frames"]
            for index, position in enumerate(drawn):
                value = frame["cells"]["values"][index]
                result = frame["cells"]["result"][index]
                if position is None:
                    assert value is None and result is None
                    continue
                source = values.index(expected[position])
                assert result["v"] == expected[position], settings
                # A value from a position that is not drawn comes from the gap.
                assert result["f"] == ["values", column.get(source, gap)]
                assert taken.match(result["e"]).groups() == (
                    str(position),
                    str(expected[position]),
                    str(source),
                ), result["e"]
                assert value["v"] == values[position]
                assert value["e"].startswith(
                    f"values[{position}] is {values[position]}"
                )
                takers = [
                    str(taker)
                    for taker, item in enumerate(expected)
                    if item == values[position]
                ]
                assert re.findall(r"result\[(\d+)\]", value["e"]) == takers
            # Two drawn positions share a color. No row shows their values
            # side by side.
            for row in frame["cells"].values():
                for left, right in zip(row, row[1:]):
                    if left is None or right is None:
                        continue
                    assert (
                        left["v"] == right["v"]
                        or left["c"] != right["c"]
                        or left["c"] == cases.EXCHANGE_SHUFFLE_NOT_DRAWN_COLOR
                    ), (settings, left["v"], right["v"])


# -- Adjacent difference and discontinuity ------------------------------------


def test_reference_adjacent_discontinuity_matches_hand_computed_values() -> (
    None
):
    from ...support import tile_reference

    left = tile_reference.adjacent_difference_subtract_left
    right = tile_reference.adjacent_difference_subtract_right
    heads = tile_reference.discontinuity_flag_heads
    tails = tile_reference.discontinuity_flag_tails
    both = tile_reference.discontinuity_flag_heads_and_tails

    runs = [2, 2, 5, 5, 5, 1, 4, 4]
    assert left(runs) == [2, 0, 3, 0, 0, -4, 3, 0]
    assert right(runs) == [0, -3, 0, 0, 4, -3, 0, 4]
    assert heads(runs) == [1, 0, 1, 0, 0, 1, 1, 0]
    assert tails(runs) == [0, 1, 0, 0, 1, 1, 0, 1]
    assert both(runs) == (heads(runs), tails(runs))
    # The running sum of the head flags numbers the runs from 1.
    run_ids = tile_reference.scan(heads(runs), inclusive=True)
    assert run_ids == [1, 1, 2, 2, 2, 3, 4, 4]

    distinct = [3, 1, 4, 1, 5, 9, 2, 6]
    assert left(distinct) == [3, -2, 3, -3, 4, 4, -7, 4]
    assert right(distinct) == [2, -3, 3, -4, -4, 7, -4, 6]
    assert both(distinct) == ([1] * 8, [1] * 8)

    # A tile is taken on its own. These are the halves of ``runs``, which
    # split its three 5s.
    assert left(runs[4:]) == [5, -4, 3, 0]
    assert right(runs[:4]) == [0, -3, 0, 5]
    assert heads(runs[4:]) == [1, 1, 1, 0]
    assert tails(runs[:4]) == [0, 1, 0, 1]

    # One run: only its ends are flagged, and each difference keeps the
    # value at one end.
    same = [7, 7, 7, 7]
    assert left(same) == [7, 0, 0, 0]
    assert right(same) == [0, 0, 0, 7]
    assert both(same) == ([1, 0, 0, 0], [0, 0, 0, 1])
    assert left([9]) == right([9]) == [9]
    assert both([9]) == ([1], [1])

    # A NaN differs from every value, itself included, and -0.0 equals 0.0.
    nan, inf = float("nan"), float("inf")
    floats = [0.0, -0.0, nan, nan, 1.0, 1.0, inf, inf, -inf, 2.0]
    assert heads(floats) == [1, 0, 1, 1, 1, 0, 1, 0, 1, 1]
    assert tails(floats) == [0, 1, 1, 1, 0, 1, 0, 1, 1, 1]
    assert [str(difference) for difference in left(floats)] == [
        "0.0",
        "-0.0",
        "nan",
        "nan",
        "nan",
        "0.0",
        "inf",
        "nan",
        "-inf",
        "inf",
    ]


def _check_neighbor_cell(
    cell, row, function, index, tile, tiles, size, frame
) -> None:
    """One result cell of the Adjacent difference and discontinuity explorer.

    Its sources are the positions it was computed from, in its own tile, and
    its sentence states the numbers drawn at those positions.
    """
    start = tile * size
    drawn = [value["v"] for value in frame["values"]]
    where = f"In block {tile}, " if tiles > 1 else ""
    own = f"{where}{row}[{index}] is {cell['v']}: "
    assert cell["e"].startswith(own), cell["e"]
    said = cell["e"].removeprefix(own)
    sources = [tuple(source) for source in cell.get("u", [])]
    # Every row draws a position in the color of the value above it.
    assert cell["c"] == frame["values"][start + index]["c"]

    if row == "run_ids":
        flags = [frame["heads"][start + p]["v"] for p in range(index + 1)]
        assert sources == [("heads", start + p) for p in range(index + 1)]
        assert cell["v"] == sum(flags)
        if index:
            assert said.startswith(" + ".join(map(str, flags)) + ", "), said
            assert f"Position {index} is in run {cell['v']} of" in said, said
        else:
            assert said.startswith("heads[0]. ") and "first run" in said, said
        return

    # A difference and a head flag look at the value before a position.
    before = row == "heads" or function.endswith("_left")
    neighbor = index - 1 if before else index + 1
    flag = row != "differences"
    if flag:
        assert ("begins" if row == "heads" else "ends") in said, said
        # Only a zero is muted.
        assert cell.get("m", False) == (cell["v"] == 0)
    if 0 <= neighbor < size:
        value, other = drawn[start + index], drawn[start + neighbor]
        assert sources == sorted(
            [("values", start + index), ("values", start + neighbor)]
        )
        if not flag:
            assert cell["v"] == value - other
            assert said == (
                f"values[{index}] - values[{neighbor}] = {value} - {other}."
            )
        elif cell["v"]:
            assert value != other
            assert said.startswith(
                f"values[{index}] is {value} and values[{neighbor}] is {other},"
            ), said
            assert said.endswith(f"at position {index}."), said
        else:
            assert value == other
            assert said.startswith(
                f"values[{index}] and values[{neighbor}] are both {value}, "
                "so no run "
            ), said
            assert said.endswith(f"at position {index}."), said
        return

    # The first or the last position of a tile: nothing in the tile to
    # subtract or compare.
    if flag:
        assert cell["v"] == 1 and not sources
    else:
        assert cell["v"] == drawn[start + index]
        assert sources == [("values", start + index)]
        assert said.startswith(f"values[{index}] itself. "), said
    beside = start + neighbor
    if 0 <= beside < len(drawn):
        # The neighboring tile holds a value there, and the sentence names it.
        meets = "ends" if before else "begins"
        other_tile = tile - 1 if before else tile + 1
        assert (
            f"The value {drawn[beside]} that {meets} block {other_tile} is in "
            "another tile" in said
        ), said
    else:
        word = "before" if before else "after"
        assert f"o value comes {word} position {index}" in said, said


def test_adjacent_discontinuity_explorer_draws_what_the_model_returns() -> None:
    """Every case draws the model's results for each tile on its own."""
    from ...support import tile_reference

    reference = {
        (
            "adjacent_difference_subtract_left",
            "differences",
        ): tile_reference.adjacent_difference_subtract_left,
        (
            "adjacent_difference_subtract_right",
            "differences",
        ): tile_reference.adjacent_difference_subtract_right,
        (
            "discontinuity_flag_heads",
            "heads",
        ): tile_reference.discontinuity_flag_heads,
        ("discontinuity_flag_heads", "run_ids"): lambda part: (
            tile_reference.scan(
                tile_reference.discontinuity_flag_heads(part), inclusive=True
            )
        ),
        (
            "discontinuity_flag_tails",
            "tails",
        ): tile_reference.discontinuity_flag_tails,
        ("discontinuity_flag_heads_and_tails", "heads"): lambda part: (
            tile_reference.discontinuity_flag_heads_and_tails(part)[0]
        ),
        ("discontinuity_flag_heads_and_tails", "tails"): lambda part: (
            tile_reference.discontinuity_flag_heads_and_tails(part)[1]
        ),
    }
    table = cases.adjacent_discontinuity_table()
    seen = set()
    for function in cases.ADJACENT_DISCONTINUITY_FUNCTIONS:
        for settings in cases.settings_of(table, function):
            values, tiles, rows = cases._adjacent_discontinuity_options(
                function, settings
            )
            case = table["cases"][cases.case_key(function, settings)]
            frame = case["frames"][0]["cells"]
            assert [row["id"] for row in case["rows"]] == ["values", *rows]
            assert [cell["v"] for cell in frame["values"]] == values
            size = len(values) // tiles
            for row in case["rows"]:
                if tiles == 1:
                    assert "addresses" not in row and "groups" not in row
                    continue
                assert row["addresses"] == [*range(size)] * tiles
                assert [group["label"] for group in row["groups"]] == [
                    f"block {tile}" for tile in range(tiles)
                ]
            runs = 0
            for tile in range(tiles):
                start = tile * size
                part = values[start : start + size]
                # A new color starts with each run of each tile.
                heads = tile_reference.discontinuity_flag_heads(part)
                for index, head in enumerate(heads):
                    runs += head
                    color = frame["values"][start + index]["c"]
                    assert color == (runs - 1) % 8
                for row in rows:
                    expected = reference[function, row](part)
                    for index in range(size):
                        cell = frame[row][start + index]
                        assert cell["v"] == expected[index], (settings, row)
                        _check_neighbor_cell(
                            cell, row, function, index, tile, tiles, size, frame
                        )
                    seen.add((function, row))
            for row in rows:
                drawn = ", ".join(str(cell["v"]) for cell in frame[row])
                assert f"{row}: {drawn}." in case["summary"], settings
            # The call lines declare the rows that are drawn.
            names = [row for row in rows if row != "run_ids"]
            declared = f"[{', '.join(names)}]" if len(names) > 1 else names[0]
            python, cpp = (line["text"].split("\n") for line in case["call"])
            assert python[0] == f"{', '.join(names)} = coop.{function}(values)"
            assert cpp[0] == f"auto {declared} = coop::{function}(values);"
            # Numbering the runs is a second call, on a second line.
            second = (
                [
                    "run_ids = coop.inclusive_sum(heads)",
                    "auto run_ids = coop::inclusive_sum(heads);",
                ]
                if "run_ids" in rows
                else []
            )
            assert python[1:] + cpp[1:] == second, settings
    assert seen == reference.keys()


# -- Histogram ----------------------------------------------------------------


def test_reference_histogram_matches_hand_computed_values() -> None:
    from ...support import tile_reference

    histogram = tile_reference.histogram
    # 4 three times, 1 twice, 0 once, and 2 in the other 26 positions.
    samples = [4, 1, 4, 0, 1, 4, *[2] * 26]
    assert histogram(samples, bins=32) == [1, 2, 26, 0, 3, *[0] * 27]
    # The result has one position for each bin, whatever the tile's length.
    assert histogram(samples, bins=64) == [1, 2, 26, 0, 3, *[0] * 59]
    assert histogram(samples, bins=128) == [1, 2, 26, 0, 3, *[0] * 123]
    assert histogram(samples) == [1, 2, 26, 0, 3, *[0] * 251]
    assert tile_reference.histogram_256(samples) == histogram(samples)
    # The last bin counts the largest sample the bins allow.
    assert histogram([31, 0, 31, 31], bins=32) == [1, *[0] * 30, 3]
    assert tile_reference.histogram_256([255, 7, 255]) == [
        *[0] * 7,
        1,
        *[0] * 247,
        2,
    ]
    # A padded position is a sample of zero.
    assert histogram([5, 5, 5, 0, 0, 0, 0, 0], bins=32) == [
        5,
        0,
        0,
        0,
        0,
        3,
        *[0] * 26,
    ]
    for sample, bins in ((32, 32), (64, 64), (128, 128), (255, 32)):
        assert histogram([0, sample], bins=bins) == [1, *[0] * (bins - 1)]
    with pytest.raises(ValueError, match="outside"):
        histogram([-1], bins=32)
    for bins in (0, 16, 96, 512):
        with pytest.raises(ValueError, match="bins"):
            histogram([0], bins=bins)


def _histogram_positions(sentence: str, items: int) -> tuple[int, list[int]]:
    """The sample value a count's sentence names and every position it gives.

    A sentence lists positions one by one, as a range, or both.
    """
    listed = [int(p) for p in re.findall(r"samples\[(\d+)\]", sentence)]
    whole = re.search(
        r"from position (\d+) to position (\d+) is (\d+)", sentence
    )
    padded = re.search(r"the (\d+) padded positions, (\d+) to (\d+)", sentence)
    if whole:
        first, last, value = map(int, whole.groups())
        listed += range(first, last + 1)
    elif padded:
        count, first, last = map(int, padded.groups())
        assert count == last - first + 1, sentence
        assert last == items - 1, sentence
        listed += range(first, last + 1)
        value = 0
    else:
        value = int(re.search(r"(?:is|are) (\d+)\.$", sentence)[1])
    return value, listed


def test_histogram_explorer_draws_what_the_model_counts() -> None:
    """Every case: its samples, its counts and what each sentence names."""
    from ...support import tile_reference

    table = cases.histogram_table()
    gap = cases.HISTOGRAM_GAP
    items = cases.HISTOGRAM_ITEMS
    checked = 0
    for function in cases.HISTOGRAM_FUNCTIONS:
        for settings in cases.settings_of(table, function):
            bins, pattern = cases._histogram_options(function, settings)
            samples = cases._histogram_samples(pattern, bins)
            assert len(samples) == items, settings
            expected = tile_reference.histogram(samples, bins=bins)
            if function == "histogram_256":
                assert expected == tile_reference.histogram_256(samples)
            case = table["cases"][cases.case_key(function, settings)]
            sample_row, count_row = case["rows"]
            assert [sample_row["id"], count_row["id"]] == ["samples", "counts"]
            frame = case["frames"][0]["cells"]

            # Each drawn sample is the tile's sample at the position its
            # label names. The gap stands for positions that all hold the
            # sample drawn after it.
            labels = sample_row["addresses"]
            assert labels[-1] == items - 1, settings
            held = []
            for index, (label, cell) in enumerate(
                zip(labels, frame["samples"])
            ):
                if label == gap:
                    first, last = labels[index - 1] + 1, labels[index + 1] - 1
                    hidden = set(samples[first : last + 1])
                    assert hidden == {samples[last + 1]}, settings
                    assert cell["v"] == gap
                    assert f"Positions {first} to {last} " in cell["e"]
                    held.append(samples[last + 1])
                else:
                    value = samples[label]
                    assert cell["v"] == value, (settings, label)
                    assert cell["e"].startswith(f"samples[{label}] is {value}")
                    assert cell["e"].endswith(f"adds one to counts[{value}].")
                    held.append(value)

            # Each drawn count is the model's count of the bin its label
            # names, and the counts that are not drawn are zero.
            bin_labels = count_row["addresses"]
            assert bin_labels[-1] == bins - 1, settings
            shown = [label for label in bin_labels if label != gap]
            assert not any(
                count for b, count in enumerate(expected) if b not in shown
            ), settings
            for label, cell in zip(bin_labels, frame["counts"]):
                if label == gap:
                    first, last = shown[5] + 1, shown[6] - 1
                    assert cell["v"] == gap
                    assert f"counts[{first}] to counts[{last}] " in cell["e"]
                    continue
                count = expected[label]
                assert cell["v"] == count, (settings, label)
                assert cell["e"].startswith(f"counts[{label}] is {count}:")
                assert cell.get("m", False) == (count == 0), (settings, label)
                # A count points at every drawn cell that holds its value.
                sources = cell.get("u", [])
                assert all(row == "samples" for row, _ in sources)
                assert [index for _, index in sources] == [
                    index for index, value in enumerate(held) if value == label
                ], (settings, label)
                if not count:
                    assert cell["e"].endswith(f"no sample is {label}.")
                    continue
                # Its sentence names the positions that hold that value:
                # each of them, once.
                value, named = _histogram_positions(cell["e"], items)
                assert value == label, cell["e"]
                assert named == [
                    position
                    for position, sample in enumerate(samples)
                    if sample == label
                ], cell["e"]

            # The cell that opens selected is a count of at least one sample.
            row, _, index = case["selected"].partition(":")
            assert row == "counts" and frame["counts"][int(index)]["v"] > 0
            # A partly filled tile names its padding, which holds zeros.
            groups = sample_row.get("groups", [])
            assert bool(groups) == (pattern == "padding"), settings
            if groups:
                array, padding = groups
                assert array["start"] == 0
                assert padding["start"] == array["count"]
                assert padding["start"] + padding["count"] == len(labels)
                assert set(held[padding["start"] :]) == {0}
            # The result names every count that is not zero, and the total.
            summary = case["summary"]
            for b, count in enumerate(expected):
                assert (f"counts[{b}] is {count}" in summary) == bool(count)
            assert f"The other {expected.count(0)} counts are 0." in summary
            assert f"add up to {sum(expected)}," in summary
            assert sum(expected) == items
            assert f"the result has {bins} counts" in case["detail"]
            python, cpp = (line["text"] for line in case["call"])
            if function == "histogram":
                assert f"bins={bins})" in python and f"<{bins}>" in cpp
            # A note goes with the samples it is about, and a call of 256
            # samples in fewer than 128 bins says it needs a worker hint.
            notes = case.get("notes", [])
            assert len(set(notes)) == len(notes), settings
            no_bin = pattern == "largest" and bins < 256
            for words, shown in (
                ("needs a worker hint", bins < 128),
                (f"Only samples below {bins}", no_bin),
                ("With 256 bins", pattern == "largest" and bins == 256),
                ("every position of the tile", pattern == "padding"),
            ):
                assert any(words in note for note in notes) == shown, (
                    settings,
                    words,
                )
            checked += 1
    assert checked == len(table["cases"]) == 15


# -- Run-length decode --------------------------------------------------------


def test_reference_run_length_decode_matches_hand_computed_values() -> None:
    from ...support import tile_reference

    decode = tile_reference.run_length_decode
    with_offsets = tile_reference.run_length_decode_with_offsets
    highest = 2**32 - 1
    # The sequence is 7, 7, 7, 4, 9, 9.
    values, lengths = [7, 4, 9], [3, 1, 2]
    assert tile_reference.run_length_starts(lengths) == [0, 3, 4, 6]
    assert with_offsets(values, lengths, decoded_items=8) == (
        [7, 7, 7, 4, 9, 9, 0, 0],
        [0, 1, 2, 0, 0, 1, highest, highest],
    )
    # A window that starts inside a run: the offset still counts from the
    # start of the run.
    assert with_offsets(
        values, lengths, decoded_items=8, decoded_window_offset=2
    ) == ([7, 4, 9, 9, 0, 0, 0, 0], [2, 0, 0, 1] + [highest] * 4)
    assert decode(
        values, lengths, decoded_items=8, decoded_window_offset=2
    ) == [
        7,
        4,
        9,
        9,
        0,
        0,
        0,
        0,
    ]
    # The last item alone, then a window at the end and one past it.
    assert with_offsets(
        values, lengths, decoded_items=4, decoded_window_offset=5
    ) == ([9, 0, 0, 0], [1, highest, highest, highest])
    for start in (6, 100, highest):
        assert with_offsets(
            values, lengths, decoded_items=4, decoded_window_offset=start
        ) == ([0] * 4, [highest] * 4)

    # A result shorter than the sequence 3, 3, 3, 3, 3, 8, 8, 8, 8 holds a
    # part of it, and consecutive windows hold consecutive parts.
    long_values, long_lengths = [3, 8], [5, 4]
    windows = [
        with_offsets(
            long_values, long_lengths, decoded_items=4, decoded_window_offset=at
        )
        for at in (0, 4, 8)
    ]
    assert windows == [
        ([3, 3, 3, 3], [0, 1, 2, 3]),
        ([3, 8, 8, 8], [4, 0, 1, 2]),
        ([8, 0, 0, 0], [3, highest, highest, highest]),
    ]

    # Two neighboring runs with one value stay two runs.
    assert with_offsets([7, 7, 9], [2, 3, 1], decoded_items=8) == (
        [7, 7, 7, 7, 7, 9, 0, 0],
        [0, 1, 0, 1, 2, 0, highest, highest],
    )
    # Runs of length zero after the others add nothing, whatever their value.
    assert with_offsets([7, 4, 5, 6], [2, 1, 0, 0], decoded_items=4) == (
        [7, 7, 4, 0],
        [0, 1, 0, highest],
    )
    assert with_offsets([5, 6], [0, 0], decoded_items=2) == (
        [0, 0],
        [highest, highest],
    )
    # A run value of 0 and padding differ only in the offset.
    assert with_offsets([0, 6], [2, 1], decoded_items=4) == (
        [0, 0, 6, 0],
        [0, 1, 0, highest],
    )
    # The padding offset is the largest value of the length type.
    assert with_offsets([7], [1], decoded_items=2, length_bits=64) == (
        [7, 0],
        [0, 2**64 - 1],
    )
    # One run of 2**32 - 1 items: the last item is at position 1.
    assert with_offsets(
        [9], [highest], decoded_items=3, decoded_window_offset=highest - 2
    ) == ([9, 9, 0], [highest - 2, highest - 1, highest])


@pytest.mark.parametrize(
    "lengths,offset",
    [
        # A run of length zero before a longer run.
        ([1, 0, 3], 0),
        ([0, 3, 2], 0),
        # Lengths that add up to more than a uint32 holds.
        ([2**31, 2**31], 0),
        # An offset that is not a value of the length type.
        ([3, 1, 2], -1),
        ([3, 1, 2], 2**32),
    ],
)
def test_reference_run_length_decode_rejects_what_it_does_not_model(
    lengths, offset
) -> None:
    from ...support import tile_reference

    values = [5, 6, 7][: len(lengths)]
    with pytest.raises(ValueError):
        tile_reference.run_length_decode_with_offsets(
            values, lengths, decoded_items=4, decoded_window_offset=offset
        )
    with pytest.raises(ValueError):
        tile_reference.run_length_decode(
            values, lengths, decoded_items=4, decoded_window_offset=offset
        )


def _run_length_decode_listed(listed: str) -> list[int]:
    """A list that a Run-length decode text states, written out."""
    stated = []
    for entry in listed.replace(", then ", ", ").split(", "):
        if " repeated " in entry:
            value, _, count = entry.removesuffix(" times").partition(
                " repeated "
            )
            stated += [int(value)] * int(count)
        elif entry.endswith(" once"):
            stated.append(int(entry.removesuffix(" once")))
        elif " to " in entry:
            first, _, last = entry.partition(" to ")
            stated += range(int(first), int(last) + 1)
        else:
            stated.append(int(entry))
    return stated


def _run_length_decode_summary(summary: str) -> dict[str, list[int]]:
    """The lists that a Run-length decode summary states, written out."""
    stated = {}
    for part in summary.removesuffix(".").split(". "):
        name, _, listed = part.partition(": ")
        stated[name] = _run_length_decode_listed(listed)
    return stated


def test_run_length_decode_explorer_draws_what_the_model_returns() -> None:
    """Every case: the values drawn, where each came from and its sentence."""
    from ...support import tile_reference

    table = cases.run_length_decode_table()
    items = cases.RUN_LENGTH_DECODE_ITEMS
    # A position without an item holds the largest uint32, drawn as a word.
    highest = 4294967295
    for function, with_offsets in cases.RUN_LENGTH_DECODE_FUNCTIONS.items():
        for settings in cases.settings_of(table, function):
            run_values, run_lengths, offset = cases._rld_options(settings)
            start = offset or 0
            # The sequence written out, and the run of each of its items.
            pairs = list(zip(run_values, run_lengths))
            sequence = [value for value, n in pairs for _ in range(n)]
            run_of = [run for run, (_, n) in enumerate(pairs) for _ in range(n)]
            values, offsets = tile_reference.run_length_decode_with_offsets(
                run_values,
                run_lengths,
                decoded_items=items,
                decoded_window_offset=start,
            )
            assert values == tile_reference.run_length_decode(
                run_values,
                run_lengths,
                decoded_items=items,
                decoded_window_offset=start,
            )
            held = {
                "run_values": run_values,
                "run_lengths": run_lengths,
                "sequence": sequence,
                "values": values,
                "offsets": offsets,
            }
            results = ["values", "offsets"] if with_offsets else ["values"]
            # A sequence of more than nine items is drawn as two rows, its
            # first eight items and a gap, then its last four, so that no
            # row is wider than a tile. A sentence names an item of either
            # row as sequence[i].
            drawn_as = {"sequence_end": "sequence"}
            long = len(sequence) > 9
            names = ["run_values", "run_lengths", "sequence"]
            names += ["sequence_end"] if long else []
            names += results

            case = table["cases"][cases.case_key(function, settings)]
            rows = {row["id"]: row for row in case["rows"]}
            assert list(rows) == names, settings
            assert all(row["count"] <= 9 for row in case["rows"]), settings
            if long:
                assert rows["sequence"]["addresses"] == [*range(8), "..."]
                assert rows["sequence_end"]["addresses"] == list(
                    range(len(sequence) - 4, len(sequence))
                )
                assert rows["sequence_end"]["label"] == "sequence, last items"
            else:
                assert rows["sequence"]["addresses"] == list(
                    range(len(sequence))
                )
            # One frame draws the runs, the sequence and the result.
            (frame,) = case["frames"]
            last = frame["cells"]
            assert list(last) == names, settings

            def address(name: str, index: int):
                return rows[name]["addresses"][index]

            def pointed_at(source: str, position: int):
                """What a cell points at: the list it is in and its place."""
                return drawn_as.get(source, source), address(source, position)

            for row_name in names:
                name = drawn_as.get(row_name, row_name)
                for index, cell in enumerate(last[row_name]):
                    at = address(row_name, index)
                    where = (settings, row_name, at)
                    # A gap is drawn where the row skips positions.
                    assert (cell is None) == (at == "..."), where
                    if cell is None:
                        continue
                    number = held[name][at]
                    assert cell["v"] == ("max" if number == highest else number)
                    # The sentence opens with the cell and the number it
                    # holds, and names every cell that this one points at.
                    opening = rf"{name}\[{at}\] is {number}\b"
                    assert re.match(opening, cell["e"]), where
                    sources = [
                        *cell.get("u", []),
                        *filter(None, [cell.get("f")]),
                    ]
                    for source, position in sources:
                        listed, place = pointed_at(source, position)
                        assert f"{listed}[{place}]" in cell["e"], where

                    item = start + at
                    if name in ("run_values", "run_lengths"):
                        # A run of length zero is drawn muted.
                        assert cell.get("m", False) == (run_lengths[at] == 0)
                    elif name == "sequence":
                        run = run_of[at]
                        pointed = [pointed_at(s, i) for s, i in cell["u"]]
                        assert pointed == [
                            ("run_values", run),
                            ("run_lengths", run),
                        ], where
                        # An item outside the window is muted and says so.
                        inside = start <= at < start + items
                        assert cell.get("m", False) == (not inside), where
                        goes = f"values[{at - start}]" if inside else "left out"
                        assert goes in cell["e"], where
                    elif item >= len(sequence):
                        # Past the end of the sequence nothing is pointed at.
                        assert not sources, where
                        assert f"sequence[{item}]" in cell["e"] or (
                            name == "offsets" and "no item" in cell["e"]
                        ), where
                    elif name == "values":
                        source, position = cell["f"]
                        assert pointed_at(source, position) == (
                            "sequence",
                            item,
                        ), where
                        assert last[source][position]["v"] == cell["v"], where
                    else:
                        # An offset points at the first item of its run and
                        # at its own item, and is the distance between them.
                        start_of_run = run_of.index(run_of[item])
                        pointed = [pointed_at(s, i) for s, i in cell["u"]]
                        assert pointed == [
                            ("sequence", at)
                            for at in sorted({start_of_run, item})
                        ], where
                        assert cell["v"] == item - start_of_run, where

            # The summary states every position of the result.
            stated = _run_length_decode_summary(case["summary"])
            assert stated == {name: held[name] for name in results}, settings
            # The detail lists the sequence, run by run when it is long.
            detail = case["detail"]
            assert f"a sequence of {len(sequence)} items: " in detail, settings
            listed = detail.partition(" items: ")[2].partition(".")[0]
            assert _run_length_decode_listed(listed) == sequence, settings
            # Any text that states what a position holds states the model's
            # value.
            for text in _strings(case):
                for name, at, number in re.findall(
                    r"\b(\w+)\[(\d+)\] is (\d+|max)\b", text
                ):
                    expected = held[name][int(at)]
                    assert number == (
                        "max" if expected == highest else str(expected)
                    ) or (number, expected) == (str(highest), highest), text

            # The calls pass the settings, and the first selection is the
            # first position of the result.
            python, cpp = (line["text"] for line in case["call"])
            passed = {"decoded_items": items}
            arguments = "run_values, run_lengths"
            if offset is not None:
                passed["decoded_window_offset"] = offset
                arguments += f", {offset}"
            assert _keyword_values(python) == passed, settings
            assert cpp.endswith(f"coop::{function}<{items}>({arguments});")
            assert case["selected"] == "values:0", settings


# -- Merge sort ---------------------------------------------------------------


def test_reference_merge_sort_matches_hand_computed_values() -> None:
    from ...support import tile_reference

    keys = [5, 2, 8, 1, 9, 3, 7, 4]
    values = [10, 20, 30, 40, 50, 60, 70, 80]
    sort_keys = tile_reference.merge_sort_keys
    sort_pairs = tile_reference.merge_sort_pairs
    order = tile_reference.merge_sort_order

    assert sort_keys(keys) == [1, 2, 3, 4, 5, 7, 8, 9]
    assert sort_keys(keys, descending=True) == [9, 8, 7, 5, 4, 3, 2, 1]
    # The model returns new lists and leaves its arguments alone.
    assert keys == [5, 2, 8, 1, 9, 3, 7, 4]

    # Positions from valid_items on are read as oob_default, and the result
    # still has every position: oob_default sorts with the kept keys.
    assert tile_reference.merge_sort_input(
        keys, valid_items=3, oob_default=-1
    ) == [5, 2, 8, -1, -1, -1, -1, -1]
    assert sort_keys(keys, valid_items=5, oob_default=99) == [
        *[1, 2, 5, 8, 9],
        *[99, 99, 99],
    ]
    assert sort_keys(keys, valid_items=5, oob_default=0) == [
        *[0, 0, 0],
        *[1, 2, 5, 8, 9],
    ]
    assert sort_keys(keys, valid_items=5, oob_default=6) == [
        *[1, 2, 5],
        *[6, 6, 6],
        *[8, 9],
    ]
    assert sort_keys(keys, descending=True, valid_items=3, oob_default=6) == [
        8,
        6,
        6,
        6,
        6,
        6,
        5,
        2,
    ]
    assert sort_keys(keys, valid_items=0, oob_default=7) == [7] * 8
    assert sort_keys(keys, valid_items=8, oob_default=7) == sort_keys(keys)

    # Where each result came from. Equal keys keep the order of their
    # positions in both directions.
    assert order(keys) == [3, 1, 5, 7, 0, 6, 2, 4]
    assert order(keys, descending=True) == [4, 2, 6, 0, 7, 5, 1, 3]
    repeats = [8, 4, 8, 1, 9, 4, 7, 2]
    assert order(repeats) == [3, 7, 1, 5, 6, 0, 2, 4]
    assert order(repeats, descending=True) == [4, 0, 2, 6, 1, 5, 7, 3]

    # Each value stays with its key, and a position read as oob_default
    # has the value 0.
    assert sort_pairs(keys, values) == (
        [1, 2, 3, 4, 5, 7, 8, 9],
        [40, 20, 60, 80, 10, 70, 30, 50],
    )
    assert sort_pairs(
        keys, values, descending=True, valid_items=5, oob_default=0
    ) == ([9, 8, 5, 2, 1, 0, 0, 0], [50, 30, 10, 20, 40, 0, 0, 0])
    assert sort_pairs(repeats, values) == (
        [1, 2, 4, 4, 7, 8, 8, 9],
        [40, 80, 20, 60, 70, 10, 30, 50],
    )
    # keys[2] equals oob_default: its value comes before the three zeros.
    assert sort_pairs(keys, values, valid_items=5, oob_default=8) == (
        [1, 2, 5, 8, 8, 8, 8, 9],
        [40, 20, 10, 30, 0, 0, 0, 50],
    )

    # valid_items and oob_default come together, valid_items is from 0 to
    # the length of the tile, and the two tiles have one length.
    for options in (
        {"valid_items": 3},
        {"oob_default": 0},
        {"valid_items": 9, "oob_default": 0},
        {"valid_items": -1, "oob_default": 0},
    ):
        with pytest.raises(ValueError):
            sort_keys(keys, **options)
        with pytest.raises(ValueError):
            sort_pairs(keys, values, **options)
    with pytest.raises(ValueError):
        sort_pairs(keys, values[:4])


_MERGE_SORT_KEPT_KEY = re.compile(
    r"keys\[(\d+)\] is (-?\d+)(?:, the same as ([^.]+))?\. "
    r"It goes to result\[(\d+)\]\."
)
_MERGE_SORT_KEPT_VALUE = re.compile(
    r"values\[(\d+)\] is (-?\d+), the value of keys\[(\d+)\]\. "
    r"It goes to result_values\[(\d+)\]\."
)
_MERGE_SORT_PADDED = re.compile(
    r"valid_items=(\d+) leaves position (\d+) out, so the sort reads "
    r"(oob_default, -?\d+,|0) in place of (keys|values)\[(\d+)\], "
    r"which is (-?\d+)\. This (-?\d+) goes to (result|result_values)"
    r"\[(\d+)\]\."
)
_MERGE_SORT_RESULT = re.compile(
    r"result\[(\d+)\] is (-?\d+), (?:from keys\[(\d+)\]|the oob_default "
    r"read at position (\d+))\.(?: ([^.]+) (?:is|are) also (-?\d+), and "
    r"(the call does not fix the order of equal keys|equal keys cannot be "
    r"told apart)\.)?"
)
_MERGE_SORT_RESULT_VALUE = re.compile(
    r"result_values\[(\d+)\] is (-?\d+), (?:from values\[(\d+)\]|the value "
    r"read at position (\d+))\. It is the value of result\[(\d+)\]\."
    r"( The call may return the values of equal keys in any order\.)?"
)


def _merge_sort_named(text: str | None) -> set[str]:
    """The names in "keys[0], keys[2] and oob_default"."""
    return set(re.split(r", | and ", text)) if text else set()


def test_merge_sort_explorer_draws_what_the_model_returns() -> None:
    """Every cell of every case: its value, the position it names and the
    numbers in its sentence."""
    from ...support import tile_reference

    table = cases.merge_sort_table()
    values = cases.MERGE_SORT_VALUES
    for function, pairs in cases.MERGE_SORT_FUNCTIONS.items():
        for settings in cases.settings_of(table, function):
            keys, descending, valid, oob = cases._merge_sort_options(settings)
            options = {
                "descending": descending,
                "valid_items": valid,
                "oob_default": oob,
            }
            count = len(keys)
            part = count if valid is None else valid
            read = tile_reference.merge_sort_input(
                keys, valid_items=valid, oob_default=oob
            )
            carried = [*values[:part], *[0] * (count - part)]
            expected = tile_reference.merge_sort_keys(keys, **options)
            where = (function, settings)
            case = table["cases"][cases.case_key(function, settings)]

            # One frame without valid_items. With it, the first frame shows
            # what the sort reads and the second adds the result.
            names = [row["id"] for row in case["rows"]]
            inputs = ["keys", "values"] if pairs else ["keys"]
            assert names == [
                *inputs,
                *("result", "result_values")[: len(inputs)],
            ]
            frames = case["frames"]
            assert len(frames) == (1 if valid is None else 2), where
            assert list(frames[-1]["cells"]) and set(
                frames[-1]["cells"]
            ) == set(names)
            if valid is not None:
                assert set(frames[0]["cells"]) == set(inputs), where
                for name in inputs:
                    assert frames[0]["cells"][name] == frames[1]["cells"][name]
                assert case["selected"] == f"keys:{valid}"
                assert (
                    f"positions {valid} to {count - 1}"
                    in (frames[0]["description"])
                )
            frame = frames[-1]["cells"]

            # The result is the model's, and each result names one position
            # that the sort read that key at.
            result = frame["result"]
            assert [cell["v"] for cell in result] == expected, where
            sources = [cell["f"][1] for cell in result]
            assert all(cell["f"][0] == "keys" for cell in result)
            assert sorted(sources) == list(range(count)), where
            assert [read[source] for source in sources] == expected
            # Equal keys are drawn in the order of their positions.
            assert sources == tile_reference.merge_sort_order(keys, **options)

            def rivals(position):
                same = {
                    f"keys[{other}]"
                    for other in range(part)
                    if other != position and read[other] == read[position]
                }
                if position < part and read[position] in read[part:]:
                    same.add("oob_default")
                return same

            for index, cell in enumerate(result):
                source = sources[index]
                match = _MERGE_SORT_RESULT.fullmatch(cell["e"])
                assert match, cell["e"]
                at, value, kept, padded, others, same, rule = match.groups()
                assert (int(at), int(value)) == (index, cell["v"]), cell["e"]
                assert (kept, padded) == (
                    (str(source), None)
                    if source < part
                    else (None, str(source))
                ), cell["e"]
                assert _merge_sort_named(others) == rivals(source), cell["e"]
                if others:
                    assert int(same) == cell["v"]
                    assert rule.startswith("the call") == pairs, cell["e"]
                # A position read as oob_default is drawn in gray.
                assert (cell.get("c") == cases.MERGE_SORT_PADDING_COLOR) == (
                    source >= part
                )

            # What the sort reads: the kept keys, then oob_default.
            for position, cell in enumerate(frame["keys"]):
                assert cell["v"] == read[position], where
                landing = sources.index(position)
                if position < part:
                    match = _MERGE_SORT_KEPT_KEY.fullmatch(cell["e"])
                    assert match, cell["e"]
                    at, value, others, goes = match.groups()
                    assert (int(at), int(value), int(goes)) == (
                        position,
                        keys[position],
                        landing,
                    ), cell["e"]
                    assert _merge_sort_named(others) == rivals(position)
                    assert "c" not in cell
                else:
                    match = _MERGE_SORT_PADDED.fullmatch(cell["e"])
                    assert match, cell["e"]
                    assert match.groups() == (
                        str(valid),
                        str(position),
                        f"oob_default, {oob},",
                        "keys",
                        str(position),
                        str(keys[position]),
                        str(oob),
                        "result",
                        str(landing),
                    ), cell["e"]
                    assert cell["c"] == cases.MERGE_SORT_PADDING_COLOR

            if not pairs:
                assert "values" not in frame
                continue

            # Each value sits at the position of its key.
            model_keys, model_values = tile_reference.merge_sort_pairs(
                keys, values, **options
            )
            assert model_keys == expected
            result_values = frame["result_values"]
            assert [cell["v"] for cell in result_values] == model_values
            for index, cell in enumerate(result_values):
                source = sources[index]
                assert cell["f"] == ["values", source], where
                assert cell["v"] == carried[source], where
                match = _MERGE_SORT_RESULT_VALUE.fullmatch(cell["e"])
                assert match, cell["e"]
                at, value, kept, padded, of, any_order = match.groups()
                assert (int(at), int(value), int(of)) == (
                    index,
                    cell["v"],
                    index,
                ), cell["e"]
                assert (kept, padded) == (
                    (str(source), None)
                    if source < part
                    else (None, str(source))
                ), cell["e"]
                assert bool(any_order) == bool(rivals(source)), cell["e"]
                assert (cell.get("c") == cases.MERGE_SORT_PADDING_COLOR) == (
                    source >= part
                )
            for position, cell in enumerate(frame["values"]):
                assert cell["v"] == carried[position], where
                landing = sources.index(position)
                if position < part:
                    match = _MERGE_SORT_KEPT_VALUE.fullmatch(cell["e"])
                    assert match, cell["e"]
                    assert [int(group) for group in match.groups()] == [
                        position,
                        values[position],
                        position,
                        landing,
                    ], cell["e"]
                    assert "c" not in cell
                else:
                    match = _MERGE_SORT_PADDED.fullmatch(cell["e"])
                    assert match, cell["e"]
                    assert match.groups() == (
                        str(valid),
                        str(position),
                        "0",
                        "values",
                        str(position),
                        str(values[position]),
                        "0",
                        "result_values",
                        str(landing),
                    ), cell["e"]
                    assert cell["c"] == cases.MERGE_SORT_PADDING_COLOR


def test_merge_sort_explorer_says_what_the_drawn_result_shows() -> None:
    """The text around the picture: the summary, where the copies of
    ``oob_default`` land, and the note on equal keys."""
    from ...support import tile_reference

    table = cases.merge_sort_table()
    values = cases.MERGE_SORT_VALUES
    for function, pairs in cases.MERGE_SORT_FUNCTIONS.items():
        for settings in cases.settings_of(table, function):
            keys, descending, valid, oob = cases._merge_sort_options(settings)
            options = {
                "descending": descending,
                "valid_items": valid,
                "oob_default": oob,
            }
            case = table["cases"][cases.case_key(function, settings)]
            expected = tile_reference.merge_sort_keys(keys, **options)
            summary = "result: " + ", ".join(map(str, expected)) + "."
            if pairs:
                _, carried = tile_reference.merge_sort_pairs(
                    keys, values, **options
                )
                summary += (
                    " result_values: " + ", ".join(map(str, carried)) + "."
                )
            assert case["summary"] == summary

            detail = case["detail"]
            direction = (
                "from the largest to the smallest"
                if descending
                else "from the smallest to the largest"
            )
            assert direction in detail, detail
            assert ("its value" in detail) == pairs, detail
            if valid is None:
                assert "oob_default" not in detail
            else:
                count = len(keys)
                copies = count - valid
                last = count - 1
                reads = (
                    f"reads the first {valid} keys and values. At positions "
                    f"{valid} to {last} it reads oob_default, {oob}, as the "
                    "key and 0 as the value."
                    if pairs
                    else f"reads the first {valid} keys, and oob_default, "
                    f"{oob}, at positions {valid} to {last}."
                )
                assert (
                    f"{reads} It returns all {count} keys {direction}"
                ) in detail, detail
                assert f"its {copies} copies come" in detail, detail
                if oob not in keys[:valid]:
                    assert f"the first {valid} keys, so its" in detail, detail
                # Where the copies are in the result that is drawn.
                first = expected.index(oob)
                last = count - 1 - expected[::-1].index(oob)
                kept = keys[:valid]
                if oob in kept:
                    place = "next to th"
                    assert last - first + 1 == copies + kept.count(oob)
                elif last == count - 1:
                    place = "come last"
                elif first == 0:
                    place = "come first"
                else:
                    place = "come between them"
                assert place in detail, detail

            # A note names every group of equal keys that can be told apart
            # by position or by value.
            read = tile_reference.merge_sort_input(
                keys, valid_items=valid, oob_default=oob
            )
            part = len(keys) if valid is None else valid
            groups = []
            for key in sorted(set(read[:part])):
                names = [f"keys[{p}]" for p in range(part) if read[p] == key]
                if key in read[part:]:
                    names.append("oob_default")
                if len(names) > 1:
                    groups.append((names, key))
            notes = case.get("notes", [])
            assert len(notes) == (1 if groups else 0), settings
            for names, key in groups:
                listed = cases._listing(names)
                word = "both" if len(names) == 2 else "all"
                assert f"{listed} are {word} {key}." in notes[0], notes[0]
            if groups:
                assert ("may return the values" in notes[0]) == pairs
                assert ("cannot be told apart" in notes[0]) == (not pairs)


def test_merge_sort_explorer_offers_each_placement_of_oob_default() -> None:
    """The labels of the ``valid_items, oob_default`` choices hold for both
    sets of keys."""
    table = cases.merge_sort_table()
    controls = {control["id"]: control for control in table["controls"]}
    labels = {}
    for choice in controls["partial"]["choices"]:
        if choice["value"] == cases.NOT_PASSED:
            continue
        valid, oob = map(int, choice["value"].split(","))
        assert choice["label"].startswith(f"{valid}, {oob}: ")
        labels[oob] = (valid, choice["label"])
    assert sorted(labels) == [0, 6, 8, 99]
    for keys in cases.MERGE_SORT_KEYS.values():
        for oob, (valid, label) in labels.items():
            kept = keys[:valid]
            assert 0 < valid < len(keys)
            if "smaller than every key" in label:
                assert oob < min(keys)
            elif "larger than every key" in label:
                assert oob > max(keys)
            elif "between the keys" in label:
                assert min(kept) < oob < max(kept) and oob not in keys
            else:
                assert "equal to a key" in label and oob in kept
    # The keys that repeat still repeat among the kept ones.
    valid = labels[99][0]
    repeats = cases.MERGE_SORT_KEYS["repeats"][:valid]
    assert len(set(repeats)) < len(repeats)
    assert len(set(cases.MERGE_SORT_KEYS["distinct"])) == 8


# -- Radix sort and rank ------------------------------------------------------


def test_reference_radix_sort_matches_hand_computed_values() -> None:
    from ...support import tile_reference

    sort_keys = tile_reference.radix_sort_keys
    sort_pairs = tile_reference.radix_sort_pairs
    keys = [3, 1, 3, 0, 7, 4, 2, 5]
    values = list("abcdefgh")
    assert sort_keys(keys, key_bits=32) == [0, 1, 2, 3, 3, 4, 5, 7]
    assert sort_pairs(keys, values, key_bits=32) == (
        [0, 1, 2, 3, 3, 4, 5, 7],
        list("dbgacfhe"),
    )
    # Equal keys keep their order in both directions: a comes before c.
    assert sort_pairs(keys, values, key_bits=32, descending=True) == (
        [7, 5, 4, 3, 3, 2, 1, 0],
        list("ehfacgbd"),
    )
    # Bits 0 and 1 of the keys are 3, 1, 3, 0, 3, 0, 2, 1.
    low = {"key_bits": 32, "begin_bit": 0, "end_bit": 2}
    assert tile_reference.radix_digits(keys, **low) == [3, 1, 3, 0, 3, 0, 2, 1]
    assert tile_reference.radix_order(keys, **low) == [3, 5, 1, 7, 6, 0, 2, 4]
    assert sort_pairs(keys, values, **low) == (
        [0, 4, 1, 5, 2, 3, 3, 7],
        list("dfbhgace"),
    )
    assert sort_keys(keys, **low, descending=True) == [3, 3, 7, 2, 1, 5, 0, 4]
    # Bit 2 alone, and an end_bit that is left out.
    assert sort_keys(keys, key_bits=32, begin_bit=2, end_bit=3) == [
        3,
        1,
        3,
        0,
        2,
        7,
        4,
        5,
    ]
    assert sort_keys(keys, key_bits=32, begin_bit=2) == [3, 1, 3, 0, 2, 7, 4, 5]
    # An empty range of bits returns the keys as they are.
    assert sort_keys(keys, key_bits=32, begin_bit=5, end_bit=5) == keys
    assert sort_keys(keys, key_bits=32, end_bit=0, descending=True) == keys

    with pytest.raises(ValueError):
        sort_keys(keys, key_bits=32, begin_bit=3, end_bit=2)
    with pytest.raises(ValueError):
        sort_keys(keys, key_bits=32, end_bit=33)
    with pytest.raises(ValueError):
        sort_keys(keys, key_bits=32, begin_bit=-1)
    with pytest.raises(ValueError):
        sort_keys(keys, key_bits=32, kind="text")


def test_reference_radix_sort_reads_signed_and_float_keys() -> None:
    from ...support import tile_reference

    sort_keys = tile_reference.radix_sort_keys
    signed = {"key_bits": 8, "kind": "signed"}
    keys = [-1, 0, 1, -128, 127]
    assert sort_keys(keys, **signed) == [-128, -1, 0, 1, 127]
    assert sort_keys(keys, **signed, descending=True) == [127, 1, 0, -1, -128]
    # Read as unsigned, the same bits put the negative keys last.
    assert sort_keys(keys, key_bits=8) == [0, 1, 127, -128, -1]
    # The top bit of a signed key is compared flipped: 0 for a negative key.
    top = {"begin_bit": 7, "end_bit": 8}
    assert tile_reference.radix_digits(keys, **signed, **top) == [0, 1, 1, 0, 1]
    assert sort_keys(keys, **signed, **top) == [-1, -128, 0, 1, 127]
    assert sort_keys(keys, **signed, **top, descending=True) == [
        0,
        1,
        127,
        -1,
        -128,
    ]
    # The four lowest bits are 15, 0, 1, 0 and 15.
    assert sort_keys(keys, **signed, end_bit=4) == [0, -128, 1, -1, 127]

    # float32 keys, given as their bits.
    plus_zero, minus_zero = 0x00000000, 0x80000000
    one, minus_one = 0x3F800000, 0xBF800000
    infinity, minus_infinity = 0x7F800000, 0xFF800000
    nan, minus_nan = 0x7FC00000, 0xFFC00000
    floats = [
        plus_zero,
        one,
        minus_zero,
        nan,
        minus_infinity,
        minus_one,
        minus_nan,
        infinity,
    ]
    # The two zeros compare equal, so they keep their order in the tile.
    ascending = [
        minus_nan,
        minus_infinity,
        minus_one,
        plus_zero,
        minus_zero,
        one,
        infinity,
        nan,
    ]
    read = {"key_bits": 32, "kind": "float"}
    assert sort_keys(floats, **read) == ascending
    assert sort_keys(floats, **read, descending=True) == [
        nan,
        infinity,
        one,
        plus_zero,
        minus_zero,
        minus_one,
        minus_infinity,
        minus_nan,
    ]
    assert sort_keys([minus_zero, plus_zero], **read) == [minus_zero, plus_zero]


def test_reference_radix_rank_matches_hand_computed_values() -> None:
    from ...support import tile_reference

    rank = tile_reference.radix_rank_keys
    keys = [3, 1, 3, 0, 7, 4, 2, 5]
    # A rank compares four bits without an end_bit, here the whole of each
    # key. The sort is 0, 1, 2, 3, 3, 4, 5, 7.
    assert rank(keys, key_bits=32) == [3, 1, 4, 0, 7, 5, 2, 6]
    assert rank(keys, key_bits=32, descending=True) == [3, 6, 4, 7, 0, 2, 5, 1]
    # Bits 0 and 1 are 3, 1, 3, 0, 3, 0, 2, 1.
    low = {"key_bits": 32, "begin_bit": 0, "end_bit": 2}
    assert rank(keys, **low) == [5, 2, 6, 0, 7, 1, 4, 3]
    assert rank([3, 1, 3, 0], **low) == [2, 1, 3, 0]
    # sorted[rank[i]] is keys[i].
    ordered = tile_reference.radix_sort_keys(keys, **low)
    assert [ordered[position] for position in rank(keys, **low)] == keys
    # Without end_bit the range is radix_bits wide and stops at the top bit.
    assert rank([16, 1, 32, 2], key_bits=32, begin_bit=4) == [2, 0, 3, 1]
    assert rank([16, 1, 32, 2], key_bits=32, radix_bits=1) == [0, 3, 1, 2]
    assert rank([-1, 0, 1, -128], key_bits=8, begin_bit=6, kind="signed") == [
        1,
        2,
        3,
        0,
    ]

    signed = {"key_bits": 8, "kind": "signed", "begin_bit": 7, "end_bit": 8}
    assert rank([-1, 0, 1, -128, 127], **signed) == [0, 2, 3, 1, 4]
    assert rank([-1, 0, 1, -128, 127], **signed, descending=True) == [
        3,
        0,
        1,
        4,
        2,
    ]

    with pytest.raises(ValueError):
        rank(keys, key_bits=32, begin_bit=2, end_bit=2)
    with pytest.raises(ValueError):
        rank(keys, key_bits=32, begin_bit=0, end_bit=5)
    with pytest.raises(ValueError):
        rank(keys, key_bits=32, begin_bit=32)
    with pytest.raises(ValueError):
        rank(keys, key_bits=32, kind="float")


def _radix_call_arguments(case: dict) -> tuple[dict, list[int]]:
    """The keywords of the Python call and the integers of the C++ call."""
    python, cpp = (call["text"] for call in case["call"])
    call = ast.parse(python).body[0].value
    keywords = {
        keyword.arg: ast.literal_eval(keyword.value)
        for keyword in call.keywords
    }
    arguments = cpp[cpp.index("(") + 1 : cpp.rindex(")")]
    numbers = [
        int(argument)
        for argument in arguments.split(", ")
        if argument.isdigit()
    ]
    return keywords, numbers


def test_radix_explorer_draws_what_the_model_returns() -> None:
    """Every case shows the model's result and where each value came from."""
    from ...support import tile_reference

    table = cases.radix_sort_rank_table()
    keys, values = cases.RADIX_KEYS, cases.RADIX_VALUES
    positions = range(len(keys))
    read = {"key_bits": cases.RADIX_KEY_BITS, "kind": "signed"}
    for function, (pairs, ranks) in cases.RADIX_FUNCTIONS.items():
        for settings in cases.settings_of(table, function):
            begin, end, descending = cases._radix_options(settings)
            case = table["cases"][cases.case_key(function, settings)]
            frame = case["frames"][0]["cells"]

            # The Python call passes what the controls say, and the C++ call
            # names the same bits.
            passed, numbers = _radix_call_arguments(case)
            expected = {}
            if begin is not None:
                expected["begin_bit"] = begin
            if end is not None:
                expected["end_bit"] = end
            if descending:
                expected["descending"] = True
            assert passed == expected, settings
            first = begin or 0
            cpp = case["call"][1]["text"]
            if ranks:
                last = first + 4 if end is None else end
                assert numbers == [first, last][: len(numbers)], settings
                assert len(numbers) == (2 if end else 1 if begin else 0)
                assert ("radix_rank_policy<4, true>" in cpp) == descending
            else:
                last = 32 if end is None else end
                bounded = begin is not None or end is not None
                assert numbers == ([first, last] if bounded else []), settings
                assert ("cuda::std::greater<>{}" in cpp) == descending

            # The key a call compares is these bits of the key. Every key
            # is below 16, so the bits above bit 3 change no order.
            digits = [key >> first & (1 << last - first) - 1 for key in keys]

            def goes_before(one: int, other: int) -> bool:
                if digits[one] != digits[other]:
                    return (digits[one] > digits[other]) == descending
                return one < other

            ahead = [
                [one for one in positions if goes_before(one, position)]
                for position in positions
            ]
            written = [
                "".join(
                    str(key >> bit & 1) if first <= bit < last else "·"
                    for bit in (3, 2, 1, 0)
                )
                for key in keys
            ]
            assert [cell["v"] for cell in frame["keys"]] == keys
            assert [cell["v"] for cell in frame["bits"]] == written, settings
            for position, key in enumerate(keys):
                assert frame["keys"][position]["e"] == (
                    f"keys[{position}] is {key}, {key:04b} in binary."
                )
                sentence = frame["bits"][position]["e"]
                assert sentence.startswith(
                    f"bits[{position}] is {written[position]}:"
                )
                assert f"keys[{position}], which is {key}" in sentence
            # The case opens on a result that a key with equal bits precedes.
            row, _, chosen = case["selected"].partition(":")
            assert row == "result"

            if ranks:
                model = tile_reference.radix_rank_keys(keys, **read, **passed)
                assert model == [len(before) for before in ahead], settings
                assert [cell["v"] for cell in frame["result"]] == model
                for position, cell in enumerate(frame["result"]):
                    sentence = cell["e"]
                    before = ahead[position]
                    assert sentence.startswith(
                        f"result[{position}] is {model[position]}: a sort on "
                        f"the same bits puts keys[{position}], which is "
                        f"{keys[position]}, at position {model[position]}."
                    )
                    count = cases.RADIX_COUNTS[len(before)].capitalize()
                    assert f" {count} key" in sentence, sentence
                    # It names the keys that go before, and says why each
                    # does: other bits, or the same bits earlier in the tile.
                    clauses = sentence.partition(" before it: ")[2].split(
                        ", and "
                    )
                    named: dict[bool, list[int]] = {False: [], True: []}
                    for clause in clauses:
                        tied = "earlier in the tile" in clause
                        named[tied] += map(
                            int, re.findall(r"keys\[(\d+)\]", clause)
                        )
                        if clause and not tied:
                            assert ("larger" in clause) == descending
                            assert ("smaller" in clause) != descending
                    for tied in (False, True):
                        assert named[tied] == [
                            one
                            for one in before
                            if (digits[one] == digits[position]) == tied
                        ], sentence
                    assert cell["u"] == [
                        ["keys", position],
                        ["sorted", model[position]],
                    ]
                # The comparison row is the sort, and each rank points at it.
                for index, cell in enumerate(frame["sorted"]):
                    source = cell["f"][1]
                    assert cell["f"][0] == "keys"
                    assert model[source] == index, settings
                    assert cell["v"] == keys[source]
                    assert cell["e"] == (
                        f"A sort on the same bits puts keys[{source}], which "
                        f"is {keys[source]}, at position {index}. "
                        f"result[{source}] is {index}."
                    )
                order = sorted(positions, key=model.__getitem__)
                place = model[int(chosen)]
                assert digits[order[place]] == digits[order[place - 1]]
                continue

            if pairs:
                model, model_values = tile_reference.radix_sort_pairs(
                    keys, values, **read, **passed
                )
            else:
                model = tile_reference.radix_sort_keys(keys, **read, **passed)
            sources = [cell["f"][1] for cell in frame["result"]]
            assert all(cell["f"][0] == "keys" for cell in frame["result"])
            assert sorted(sources) == list(positions), settings
            assert [len(ahead[source]) for source in sources] == list(positions)
            assert [cell["v"] for cell in frame["result"]] == model
            assert model == [keys[source] for source in sources]
            place = int(chosen)
            assert digits[sources[place]] == digits[sources[place - 1]]
            for index, cell in enumerate(frame["result"]):
                source = sources[index]
                opening = (
                    f"result[{index}] is {model[index]}, from keys[{source}]."
                )
                assert cell["e"].startswith(opening), cell["e"]
                rest = cell["e"][len(opening) :]
                # A neighbor in the result with equal bits is named, with
                # the side of the tile it comes from.
                others = [
                    int(name) for name in re.findall(r"keys\[(\d+)\]", rest)
                ]
                neighbors = sources[max(index - 1, 0) : index + 2]
                if others:
                    (other,) = others
                    assert digits[other] == digits[source], cell["e"]
                    earlier = "earlier in the tile" in rest
                    assert earlier != ("later in the tile" in rest)
                    assert earlier == (other < source), cell["e"]
                    assert other == sources[index - 1 if earlier else index + 1]
                else:
                    assert [digits[one] for one in neighbors].count(
                        digits[source]
                    ) == 1, cell["e"]
                quoted = re.search(r" (?:is|are) ([01]+)[,.]", rest)
                if quoted:
                    assert quoted.group(1) == written[source].replace("·", "")
            if pairs:
                assert [cell["v"] for cell in frame["values"]] == values
                assert [
                    cell["v"] for cell in frame["result_values"]
                ] == model_values
                for index, cell in enumerate(frame["result_values"]):
                    source = sources[index]
                    assert cell["f"] == ["values", source]
                    assert cell["v"] == values[source]
                    assert cell["e"] == (
                        f"result_values[{index}] is {values[source]}, from "
                        f"values[{source}]. It is the value of "
                        f"result[{index}]."
                    )
                for position, cell in enumerate(frame["values"]):
                    assert cell["e"].startswith(
                        f"values[{position}] is {values[position]}, the "
                        f"value of keys[{position}]. It goes to "
                        f"result_values[{sources.index(position)}],"
                    )


def test_radix_explorer_shows_that_each_option_changes_the_result() -> None:
    """Two settings draw one result only when they compare the same bits."""
    table = cases.radix_sort_rank_table()
    for function in cases.RADIX_FUNCTIONS:
        drawn: dict[str, tuple[str, str, str]] = {}
        for settings in cases.settings_of(table, function):
            case = table["cases"][cases.case_key(function, settings)]
            # Every key is below 16, so a call without end_bit compares the
            # bits that end_bit=4 names.
            end = settings["end_bit"]
            compared = (
                settings["begin_bit"],
                "4" if end == cases.NOT_PASSED else end,
                settings["descending"],
            )
            assert drawn.setdefault(case["summary"], compared) == compared
            # A case whose end_bit changes nothing that is drawn says so.
            without = table["cases"][
                cases.case_key(
                    function, {**settings, "end_bit": cases.NOT_PASSED}
                )
            ]
            same = end != cases.NOT_PASSED and all(
                case[part] == without[part] for part in ("rows", "frames")
            )
            assert same == (end == "4"), settings
            assert case["detail"].endswith(cases.RADIX_SAME_PICTURE) == same
        assert len(drawn) == 12, function
