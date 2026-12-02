# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Keep the C++ reference page and the header naming the same functions.

``docs/tile/cpp/api.rst`` is written by hand: nothing renders it from
``tile.cuh``. These tests read the page, the header and the C++ sources as
text. They need no compiler and no GPU.
"""

from __future__ import annotations

import re

from ...support.paths import REPO_ROOT

_PAGE = REPO_ROOT / "docs" / "tile" / "cpp" / "api.rst"
_HEADER = REPO_ROOT / "tile" / "cpp" / "include" / "cuda" / "coop" / "tile.cuh"
_CI_SCRIPT = REPO_ROOT / "ci" / "test_cuda_coop_tile.sh"
_EXAMPLES = REPO_ROOT / "tile" / "cpp" / "examples"
_SUPPORT = REPO_ROOT / "tile" / "cpp" / "test" / "support"
_FAMILY_PAGES = REPO_ROOT / "docs" / "tile" / "primitives"

_NAME = r"[a-z_][a-z_0-9]*"
_ENTRY = re.compile(rf"^\.\. cpp:function::.*?\b({_NAME})\(", re.MULTILINE)
# A public function is declared with the API macro, or by a macro that takes
# the function's name and declares its overloads.
_DECLARED = re.compile(
    rf"_CCCL_COOP_TILE_API\s+inline\s+[^;{{()]*?\b({_NAME})\("
)
_DECLARED_BY_MACRO = re.compile(
    rf"^_CCCL_COOP_TILE_[A-Z_]+_OVERLOADS\(({_NAME}),", re.MULTILINE
)
_CALL = re.compile(rf"\b(?:coop|cuda::coop::tile)::({_NAME})\s*[(<]")
# A macro that declares overloads: its name, its parameters and its body,
# whose lines end in a backslash.
_MACRO = re.compile(
    r"^#\s*define (_CCCL_COOP_TILE_[A-Z_]+_OVERLOADS)\(([^)]*)\)"
    r"((?:.*\\\n)*.*\n)",
    re.MULTILINE,
)
# A helper in ``detail`` that checks an extent and has the extent's value.
_EXTENT_CHECK = re.compile(
    r"template <size_t (\w+)>\s*requires\(.*\)\s*"
    r"inline constexpr size_t (\w+) = \1;"
)


def _public_header() -> str:
    """The header without its ``detail`` namespaces."""
    kept = []
    inside = False
    for line in _HEADER.read_text(encoding="utf-8").splitlines():
        if line == "namespace detail":
            inside = True
        elif line == "} // namespace detail":
            inside = False
        elif not inside:
            kept.append(line)
    return "\n".join(kept)


def _macro_declarations(header: str) -> str:
    """The declarations that the header's overload macros expand to.

    Each use of a macro at the start of a line becomes the macro's body with
    its parameters replaced by the arguments.
    """
    expanded = []
    for name, parameters, body in _MACRO.findall(header):
        names = [parameter.strip() for parameter in parameters.split(",")]
        body = body.replace("\\\n", "\n")
        uses = re.findall(rf"^{name}\(([^)]*)\)$", header, re.MULTILINE)
        for use in uses:
            arguments = [argument.strip() for argument in use.split(",")]
            assert len(arguments) == len(names), (name, use)
            text = body
            for parameter, argument in zip(names, arguments):
                text = re.sub(rf"\b{parameter}\b", argument, text)
            expanded.append(text)
    return "\n".join(expanded)


def _header_functions() -> set[str]:
    header = _public_header()
    return set(_DECLARED.findall(header)) | set(
        _DECLARED_BY_MACRO.findall(header)
    )


def _page_functions() -> list[str]:
    return _ENTRY.findall(_PAGE.read_text(encoding="utf-8"))


def _family_sections() -> dict[str, str]:
    """The section of each family, by its label ``tile-cpp-<family>``.

    A section runs from its label to the next family's label, and the last
    one to the end of the page.
    """
    page = _PAGE.read_text(encoding="utf-8")
    families = sorted(
        path.stem
        for path in _FAMILY_PAGES.glob("*.rst")
        if path.stem != "index"
    )
    assert len(families) == 9, families
    sections = {}
    for family in families:
        label = f"tile-cpp-{family.replace('_', '-')}"
        first = f"\n.. _{label}:\n"
        assert page.count(first) == 1, label
        start = page.index(first) + 1
        end = page.find("\n.. _tile-cpp-", start)
        sections[label] = page[start : end if end != -1 else len(page)]
    return sections


def _compiled_sources() -> list:
    """The C++ files that the frontend stage and the example tests compile."""
    script = _CI_SCRIPT.read_text(encoding="utf-8")
    start = script.index("for name in ")
    listed = script[start : script.index("; do", start)]
    names = listed.removeprefix("for name in ").replace("\\", " ").split()
    sources = [_SUPPORT / f"tile_cpp_{name}.cu" for name in names]
    sources += sorted(_EXAMPLES.glob("*.cu"))
    sources += sorted(_EXAMPLES.glob("*/*.cu"))
    return sources


def test_page_and_header_name_the_same_functions() -> None:
    documented = set(_page_functions())
    declared = _header_functions()
    assert len(declared) >= 31, sorted(declared)
    assert documented == declared, (
        f"only on the page: {sorted(documented - declared)}, "
        f"only in the header: {sorted(declared - documented)}"
    )


def test_every_documented_function_is_called_in_a_compiled_file() -> None:
    sources = _compiled_sources()
    missing = [source for source in sources if not source.is_file()]
    assert not missing, missing
    called = {
        name
        for source in sources
        for name in _CALL.findall(source.read_text(encoding="utf-8"))
    }
    uncalled = sorted(set(_page_functions()) - called)
    assert not uncalled, uncalled


def _without_requires_clauses(text: str) -> str:
    """Remove each ``requires(...)`` clause from text without whitespace."""
    kept = []
    position = 0
    while (start := text.find("requires(", position)) != -1:
        kept.append(text[position:start])
        depth = 0
        for index in range(start + len("requires"), len(text)):
            depth += {"(": 1, ")": -1}.get(text[index], 0)
            if depth == 0:
                break
        else:
            raise AssertionError("unbalanced requires clause")
        position = index + 1
    kept.append(text[position:])
    return "".join(kept)


def _without_extent_checks(text: str) -> str:
    """Write each extent that a helper of the header checks as the extent.

    ``detail::histogram_bin_count<Bins>`` has the value ``Bins`` when its
    constraint holds, so the page shows ``ct::shape<Bins>``.
    """
    helpers = _EXTENT_CHECK.findall(_HEADER.read_text(encoding="utf-8"))
    assert helpers
    for _, name in helpers:
        text = re.sub(rf"\bdetail::{name}<(\w+)>", r"\1", text)
    return text


def test_entries_show_declarations_from_the_header() -> None:
    """A signature on the page is a whole declaration of the header.

    The page leaves out a declaration's ``requires`` clause, which names
    helpers of the header, and states the condition in the entry's text.
    A policy, an enumeration or an alias on the page is one the header
    declares with the same parameters, defaults and enumerators.
    Covers the nine family sections, which hold every entry of the page.
    An extent that a helper of the header checks is compared as the extent
    itself.
    """
    public = _without_extent_checks(_public_header())
    header = re.sub(
        r"\[\[nodiscard\]\]|_CCCL_COOP_TILE_API|\binline\b",
        "",
        public + "\n" + _macro_declarations(public),
    )
    header = _without_requires_clauses(re.sub(r"\s+", "", header))
    plain = re.sub(r"\s+", "", public)
    sections = _family_sections()
    # No entry sits outside the nine sections.
    documented = re.compile(r"^ *\.\. cpp:(?!namespace::)", re.MULTILINE)
    assert sum(
        len(documented.findall(body)) for body in sections.values()
    ) == len(documented.findall(_PAGE.read_text(encoding="utf-8")))
    for first, body in sections.items():
        entries = re.findall(r"^\.\. cpp:function:: (.*)$", body, re.MULTILINE)
        assert entries, first
        # A directive holds one signature, so none goes unchecked.
        lines = body.splitlines()
        for number, line in enumerate(lines[:-1]):
            if line.startswith(".. cpp:function::"):
                assert not lines[number + 1].strip(), line
        for entry in entries:
            shown = re.sub(r"\s+", "", entry)
            assert shown.startswith("template<"), entry
            assert shown.endswith(")noexcept"), entry
            assert "requires" not in shown and "detail::" not in shown, entry
            # A declaration follows a comment, a body or a statement, and
            # its own body or semicolon follows it.
            whole = r"(?:^|[;}/])" + re.escape(shown) + r"[{;]"
            assert re.search(whole, header), entry
        # The other entries of a section name what the header declares.
        kinds = set(re.findall(r"^ *\.\. cpp:([a-z-]+)::", body, re.MULTILINE))
        assert kinds <= {
            "function",
            "struct",
            "type",
            "enum-class",
            "enumerator",
        }, (first, kinds)
        enum = None
        others = re.findall(
            r"^ *\.\. cpp:(struct|type|enum-class|enumerator):: (.*)$",
            body,
            re.MULTILINE,
        )
        for kind, entry in others:
            if kind == "struct":
                head, _, name = entry.rpartition(" ")
                declared = re.sub(r"\s+", "", head) + f"struct{name}{{"
            elif kind == "type":
                head, _, alias = entry.partition("> ")
                declared = re.sub(r"\s+", "", f"{head}>using{alias};")
            elif kind == "enum-class":
                enum = entry.strip()
                declared = f"enumclass{enum}{{"
            else:
                # An enumerator is one of the enumeration entered before it.
                names = re.search(rf"enumclass{enum}\{{([^}}]*)\}}", plain)
                assert names and entry.strip() in names[1].split(","), entry
                continue
            assert declared in plain, entry


def test_the_patterns_find_each_way_a_function_is_declared() -> None:
    header = _public_header()
    assert "exclusive_sum" in _DECLARED.findall(header)
    assert "merge_sort_pairs" in _DECLARED.findall(header)
    assert "topk_max_keys" in _DECLARED_BY_MACRO.findall(header)
    # Helpers in the detail namespaces use the same macro and stay private.
    assert "topk_pairs_call" not in _header_functions()
    # A macro that declares overloads is expanded for each function it names.
    expanded = _macro_declarations(header)
    assert "_Name" not in expanded and "\\" not in expanded
    # The expansion declares a named function once for each declaration in
    # the body of its macro.
    overloads = {}
    for macro, parameters, body in _MACRO.findall(header):
        if parameters.split(",")[0].strip() == "_Name":
            uses = re.findall(rf"^{macro}\(({_NAME}),", header, re.MULTILINE)
            for name in uses:
                overloads[name] = len(re.findall(r"\b_Name\(", body))
    assert {"topk_max_keys", "topk_min_keys", "topk_max_pairs"} <= set(
        overloads
    )
    for name, count in overloads.items():
        assert count, name
        assert len(re.findall(rf"\b{name}\(", expanded)) == count, name
    assert (
        _without_requires_clauses("a>requires(b<c&&(d||e()))f(g)requires(h)i")
        == "a>f(g)i"
    )


def test_a_checked_extent_is_compared_as_the_extent() -> None:
    names = {
        name
        for _, name in _EXTENT_CHECK.findall(
            _HEADER.read_text(encoding="utf-8")
        )
    }
    assert {"histogram_bin_count", "decoded_tile_extent"} <= names
    shown = _without_extent_checks(
        "ct::tile<int, ct::shape<detail::histogram_bin_count<Bins>>>"
    )
    assert shown == "ct::tile<int, ct::shape<Bins>>"
    # A helper of another kind keeps its name.
    kept = "detail::cpp_dtype_token_v<unsigned char>"
    assert _without_extent_checks(kept) == kept
