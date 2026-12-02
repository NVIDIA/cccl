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


def _call_shape(statement: str) -> tuple[str, tuple[str, ...]]:
    """The primitive a statement calls and the keywords it passes."""
    for node in ast.walk(ast.parse(statement)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "coop"
        ):
            return node.func.attr, tuple(sorted(k.arg for k in node.keywords))
    raise AssertionError(f"no primitive call in: {statement}")


def _tested_call_shapes() -> set[tuple[str, tuple[str, ...]]]:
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


def test_every_explorer_table_is_registered() -> None:
    registered = _registered_explorers()
    tables = {
        cases.explorer_of(family): cases.path_of(family).name
        for family in _FAMILIES
    }
    # The extension lists all nine families. A family has a table from the
    # commit that adds its page.
    assert tables.items() <= registered.items()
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
    parameters = _api_parameters()
    for key, case in _table(family)["cases"].items():
        function = key.partition("|")[0]
        python, cpp = (line["text"] for line in case["call"])
        name, keywords = _call_shape(python)
        assert name == function, key
        assert set(keywords) <= parameters[function], key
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
    assert set(_FAMILIES) <= set(pages.values())
    assert set(pages.values()) == _extension_table("_TILE_PAGE_TITLES").keys()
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

# The exchange_shuffle model tests go here.


# -- Adjacent difference and discontinuity ------------------------------------

# The adjacent_discontinuity model tests go here.


# -- Histogram ----------------------------------------------------------------

# The histogram model tests go here.


# -- Run-length decode --------------------------------------------------------

# The run_length_decode model tests go here.


# -- Merge sort ---------------------------------------------------------------

# The merge_sort model tests go here.


# -- Radix sort and rank ------------------------------------------------------

# The radix_sort_rank model tests go here.
