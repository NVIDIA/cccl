#!/usr/bin/env python3

##===----------------------------------------------------------------------===##
##
## Part of CUDA Experimental in CUDA C++ Core Libraries,
## under the Apache License v2.0 with LLVM Exceptions.
## See https://llvm.org/LICENSE.txt for license information.
## SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
## SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
##
##===----------------------------------------------------------------------===##

"""Generates the sources of the fp libraries, lib/fp/src/<component>_lib.{cpp,cu}.

A library defines the extern "C" entry points that a component of the headers,
such as <cuda/fpmp>, calls when it is not header-only. One source per component
defines them, <component>_lib.cpp, and <component>_lib.cu includes it for the
CUDA compiler. This script writes both. They are checked in, so building a
library does not need Python.

    gen_lib_src.py            write the sources
    gen_lib_src.py --check    exit with 1 if a source differs from what would
                              be written

What is generated for a component is described by one Wrappers entry of
COMPONENTS, at the end of this file. The entry points are declared in
src/<component>_lib.h. For every declaration the source gets a definition that
calls the kernel in the headers. The preprocessor conditions around a
declaration are kept around its definition.

To add a component, add an entry to COMPONENTS; see README.md next to this
file.
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

FP_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = FP_DIR / "src"
CCCL_INCLUDE_DIR = FP_DIR.parent.parent / "libcudacxx" / "include"
SCRIPT = "lib/fp/codegen/gen_lib_src.py"


class GeneratorError(Exception):
    """The input does not describe a library that would link."""


# ------------------------------------------------------------------------------
# Component descriptions
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Wrappers:
    """A source that defines every entry point declared in <component>_lib.h."""

    # Names the header, <component>_lib.h, and the source, <component>_lib.cpp.
    component: str
    # The macros that start the declaration of an entry point.
    decorators: tuple[str, ...]
    # Regular expression of the name of an entry point.
    symbol: str
    # forward(return type, name, parameter list) -> the statement of the body:
    # the call of the kernel that implements the entry point.
    forward: Callable[[str, str, str], str]
    # What the source includes, in this order.
    includes: tuple[str, ...]
    # Regular expression of the preprocessor conditions of the header that are
    # kept around the definitions. Any other condition is dropped.
    kept_guards: str = r"(?!)"
    # Text placed before the includes.
    before_includes: str = ""
    # Text placed between the includes and the namespace.
    preamble: str = ""
    # Text placed after the namespace.
    epilogue: str = ""
    # The entry points that the headers of CCCL call. Every one of them must be
    # declared, or a program would not link against the library.
    expected: Callable[[], set[str]] | None = None


# ------------------------------------------------------------------------------
# Wrappers: from the declarations in a header to definitions
# ------------------------------------------------------------------------------

_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_IF_RE = re.compile(r"^\s*#\s*(if|ifdef|ifndef)\b")
_ELIF_RE = re.compile(r"^\s*#\s*(elif|else)\b")
_ENDIF_RE = re.compile(r"^\s*#\s*endif\b")


def _parameter_names(parameters: str) -> list[str]:
    """The names of the parameters of a C parameter list, in order."""
    names = []
    for parameter in parameters.split(","):
        identifiers = re.findall(r"[A-Za-z_]\w*", parameter)
        if identifiers:
            names.append(identifiers[-1])
    return names


def _arguments(parameters: str) -> str:
    return ", ".join(_parameter_names(parameters))


def _strip_empty_guards(lines: list[str]) -> list[str]:
    """Drops the #if ... #endif pairs that ended up with nothing in between."""
    changed = True
    while changed:
        changed = False
        kept: list[str] = []
        index = 0
        while index < len(lines):
            following = lines[index + 1] if index + 1 < len(lines) else ""
            if _IF_RE.match(lines[index]) and _ENDIF_RE.match(following):
                index += 2
                changed = True
            else:
                kept.append(lines[index])
                index += 1
        lines = kept
    return lines


def _definitions(spec: Wrappers, header: Path) -> tuple[list[str], list[str]]:
    """The lines that define the entry points declared in header, and their names."""
    decorators = "|".join(sorted(spec.decorators, key=len, reverse=True))
    decorator_re = re.compile(decorators)
    # <decorator> <return type> <name>(<parameters>) [noexcept];
    declaration_re = re.compile(
        rf"({decorators})\s+"
        r"((?:[A-Za-z_][\w:]*\s+)+?)"
        rf"({spec.symbol})\s*"
        r"\(([^)]*)\)\s*"
        r"(?:noexcept\s*)?;"
    )
    # A declaration as clang-format wraps it: everything from the decorator to
    # the semicolon. Braces and directives cannot occur inside one, so they
    # bound the match.
    wrapped_re = re.compile(rf"({decorators})([^;#{{}}]*?;)", re.S)
    guard_re = re.compile(spec.kept_guards)

    # Comments never reach the output, and without them a decorator mentioned
    # in prose is not taken for a declaration. Then every declaration goes back
    # on one line: the loop below works by lines, to follow the conditions.
    text = _COMMENT_RE.sub("", header.read_text())
    text = wrapped_re.sub(lambda m: m.group(1) + re.sub(r"\s+", " ", m.group(2)), text)

    lines: list[str] = []
    # Each name with the kept conditions it is declared under.
    names: dict[str, tuple[str, ...]] = {}
    not_understood: list[str] = []
    kept_conditions: list[bool] = []  # one per open #if: is it written out?
    open_conditions: list[str] = []  # the directives of the ones written out
    for line in text.splitlines():
        if _IF_RE.match(line):
            kept_conditions.append(bool(guard_re.search(line)))
            if kept_conditions[-1]:
                lines.append(line.strip())
                open_conditions.append(line.strip())
        elif _ELIF_RE.match(line):
            if kept_conditions and kept_conditions[-1]:
                lines.append(line.strip())
                open_conditions[-1] += f", {line.strip()}"
        elif _ENDIF_RE.match(line):
            if kept_conditions and kept_conditions.pop():
                lines.append("#endif")
                open_conditions.pop()
        elif match := declaration_re.search(line):
            decorator, return_type, name, parameters = match.groups()
            conditions = tuple(open_conditions)
            if name in names:
                # Declared twice under the same conditions: defined once. Under
                # different ones the single definition would leave the builds
                # that take the other declaration without the entry point.
                if names[name] == conditions:
                    continue
                raise GeneratorError(
                    f"{header}: {name} is declared under different conditions, "
                    "and an entry point is defined once:\n  "
                    + "\n  ".join(
                        " / ".join(c) or "(no condition)"
                        for c in (names[name], conditions)
                    )
                )
            names[name] = conditions
            return_type = return_type.strip()
            parameters = re.sub(r"\(\s+", "(", f"({parameters.strip()})")
            lines += [
                f"{decorator} {return_type} {name}{parameters} noexcept",
                "{",
                f"  {spec.forward(return_type, name, parameters)}",
                "}",
            ]
        elif decorator_re.search(line):
            not_understood.append(line.strip())

    if not_understood:
        raise GeneratorError(
            f"{header}: {len(not_understood)} declaration(s) not understood, "
            "the library would lack these entry points:\n  "
            + "\n  ".join(not_understood)
        )
    return _strip_empty_guards(lines), list(names)


_LICENSE = """\
//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//
"""


def _banner(header: Path) -> str:
    """The head of a generated source. Its format is the generator's, not clang-format's."""
    return (
        f"{_LICENSE}"
        "//\n"
        f"// Generated by {SCRIPT} from the declarations in {header.name}.\n"
        "// Do not edit: change the input or the generator, and run it again.\n"
        "//\n"
        "// clang-format off\n"
    )


def generate(spec: Wrappers) -> tuple[str, str]:
    """The text of the source of a component, and one phrase about it."""
    header = SRC_DIR / f"{spec.component}_lib.h"
    lines, names = _definitions(spec, header)

    if spec.expected is not None:
        missing = sorted(spec.expected() - set(names))
        if missing:
            raise GeneratorError(
                f"{header}: {len(missing)} entry point(s) that the headers of CCCL call "
                "are not declared, a program would not link against the library:\n  "
                + "\n  ".join(missing)
            )

    text = _banner(header)
    if spec.before_includes:
        text += "\n" + spec.before_includes
    text += "\n" + "".join(f"#include {include}\n" for include in spec.includes)
    if spec.preamble:
        text += "\n" + spec.preamble
    text += (
        "\n_CCCL_BEGIN_NAMESPACE_CUDA\n\n"
        + "\n".join(lines)
        + "\n\n_CCCL_END_NAMESPACE_CUDA\n"
    )
    if spec.epilogue:
        text += "\n" + spec.epilogue
    text += "\n// clang-format on\n"
    return text, f"{len(names)} entry points"


def generate_cuda_source(spec: Wrappers) -> tuple[str, str]:
    """The text of the source that the CUDA compiler is given, and one phrase about it."""
    source = f"{spec.component}_lib.cpp"
    text = (
        f"{_LICENSE}"
        "//\n"
        f"// Generated by {SCRIPT}.\n"
        "// Do not edit: change the generator, and run it again.\n"
        "//\n"
        "// The device archives are built from this file: a .cu source is compiled by\n"
        f"// the CUDA compiler. The definitions are those of {source}, which the\n"
        "// host library compiles as C++.\n"
        "\n"
        f'#include "{source}"\n'
    )
    return text, f"includes {source}"


# ------------------------------------------------------------------------------
# fpmp
# ------------------------------------------------------------------------------

# Functions whose low level is the default code: only their high level has a
# kernel of its own.
_FPMP_LOW_IS_DEFAULT = ("from_double", "to_double", "fmod", "remainder", "remquo")


# The macros that make <cuda/fpmp> call the entry points. The source of the
# library must not see them: with them every entry point calls itself.
_FPMP_BEFORE_INCLUDES = """\
// This source defines the entry points and is never a caller of them. A project
// that compiles its own code with CCCL_FPMP_LIB=1 can pass the macro on to the
// build of the library, where every entry point would then call itself.
#undef CCCL_FPMP_LIB
#undef CCCL_FPMP_INLINE
#undef _CCCL_FPMP_USE_LIB
"""


# The entry points are the interface of the library.
_FPMP_PREAMBLE = """\
// The entry points are the interface of the library: they keep the default
// symbol visibility where the build hides symbols (-fvisibility=hidden), so a
// shared library exports them.
#if !_CCCL_COMPILER(MSVC)
#  pragma GCC visibility push(default)
#endif
"""

_FPMP_EPILOGUE = """\
#if !_CCCL_COMPILER(MSVC)
#  pragma GCC visibility pop
#endif
"""


def _fpmp_forward(return_type: str, name: str, parameters: str) -> str:
    """__fp32mp2_<op>(...) calls __fpmp2_<op><float>(...), __fp64mp2_ the <double> one."""
    match = re.fullmatch(r"__fp(32|64)mp2_(\w+)", name)
    if match is None:
        raise GeneratorError(f"{name}: not the name of an fpmp entry point")
    width, operation = match.groups()
    if operation in ("icdf32", "icdf64"):
        # Overloaded on the integer argument, no template parameter.
        call = f"__fpmp2_icdf({_arguments(parameters)})"
    else:
        # mid is the default code of every function. low is the default code of
        # the functions in _FPMP_LOW_IS_DEFAULT.
        level, _, base = operation.partition("_")
        if level == "mid" or (level == "low" and base in _FPMP_LOW_IS_DEFAULT):
            operation = base
        scalar = "float" if width == "32" else "double"
        call = f"__fpmp2_{operation}<{scalar}>({_arguments(parameters)})"
    return f"{call};" if return_type == "void" else f"return {call};"


def _fpmp_math_entry_points() -> set[str]:
    """The entry points that <cuda/__fp/fpmp_math_impl_lib.h> declares.

    It declares them through one macro per signature, invoked once per math
    function, e.g. _CCCL_FPMP_LIB_1A(exp) or _CCCL_FPMP_LIB_UINT_FP(icdf, 32).
    Each invocation stands for the fp32mp2 and the fp64mp2 entry point.
    """
    header = CCCL_INCLUDE_DIR / "cuda" / "__fp" / "fpmp_math_impl_lib.h"
    text = _COMMENT_RE.sub("", header.read_text())
    invocation_re = re.compile(
        r"^[ \t]*_CCCL_FPMP_LIB_(\w+)\((\w+)(?:\s*,\s*(\w+))?\)\s*$", re.M
    )
    names = set()
    for signature, function, argument in invocation_re.findall(text):
        if signature == "UINT_FP":
            # icdf32, icdf64: fp32mp2 only, the width is in the name.
            names.add(f"__fp32mp2_{function}{argument}")
        else:
            names.add(f"__fp32mp2_{function}")
            names.add(f"__fp64mp2_{function}")
    return names


FPMP = Wrappers(
    component="fpmp",
    decorators=(
        "_CCCL_FPMP_BUILTIN_DECL",
        "_CCCL_FPMP_BUILTIN_DEVICE_DECL",
        "_CCCL_FPMP_FP128_BUILTIN_DECL",
    ),
    symbol=r"__fp(?:32|64)mp2_\w+",
    forward=_fpmp_forward,
    includes=("<cuda/fpmp>", "<fpmp_lib.h>"),
    # from_quad and to_quad and the fp64mp2 functions that need binary128, and
    # the atomics, which exist in device code only.
    kept_guards=r"_CCCL_FPMP_FP128_ENABLE|__CUDACC__",
    before_includes=_FPMP_BEFORE_INCLUDES,
    preamble=_FPMP_PREAMBLE,
    epilogue=_FPMP_EPILOGUE,
    expected=_fpmp_math_entry_points,
)


# One entry per library. lib/fp/CMakeLists.txt has the targets of each.
COMPONENTS: tuple[Wrappers, ...] = (FPMP,)


# ------------------------------------------------------------------------------
# Command line
# ------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generates the sources of the fp libraries, lib/fp/src/<component>_lib.{cpp,cu}."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit with 1 if a source differs from what would be written",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SRC_DIR,
        help="where the sources are written or checked (default: lib/fp/src)",
    )
    arguments = parser.parse_args()

    stale = 0
    for spec in COMPONENTS:
        try:
            outputs = (
                (f"{spec.component}_lib.cpp", *generate(spec)),
                (f"{spec.component}_lib.cu", *generate_cuda_source(spec)),
            )
        except (GeneratorError, OSError) as error:
            print(f"{SCRIPT}: error: {error}", file=sys.stderr)
            return 2
        for name, text, summary in outputs:
            path = arguments.output_dir / name
            current = path.read_text() if path.exists() else None
            if current == text:
                print(f"{path.name}: up to date ({summary})")
            elif arguments.check:
                stale += 1
                print(
                    f"{path.name}: differs from what {SCRIPT} writes", file=sys.stderr
                )
                diff = difflib.unified_diff(
                    (current or "").splitlines(),
                    text.splitlines(),
                    f"{path.name} (checked in)",
                    f"{path.name} (generated)",
                    lineterm="",
                )
                for number, line in enumerate(diff):
                    if number == 40:
                        print("...", file=sys.stderr)
                        break
                    print(line, file=sys.stderr)
            else:
                arguments.output_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                print(f"{path.name}: written ({summary})")

    if stale:
        print(f"Run {SCRIPT} and commit the result.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
