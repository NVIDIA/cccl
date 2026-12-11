# ===----------------------------------------------------------------------===##
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#
# ===----------------------------------------------------------------------===##

"""Audit runtime CI coverage for architecture-gated libcudacxx lit tests.

This module inspects ``UNSUPPORTED:`` and ``REQUIRES:`` directives across
libcudacxx lit tests and evaluates them against configured runtime GPU jobs.
It distinguishes legitimate hardware skips from false-green skips caused by
multi-architecture compile target lists (e.g., ``all-major-cccl``) masking
tests on capable GPUs, and flags tests skipped in every applicable job.
"""

from __future__ import annotations

import argparse
import enum
import json
import re
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from libcudacxx.test.arch import (
    PRE_SM_THRESHOLDS,
    ArchFeatureAnalysis,
    CudaArch,
    analyze_arch_features,
    parse_compute_archs,
)

DEFAULT_ALL_MAJOR_CCCL_ARCHS = "75-real;80-real;90-real;100-real;120-real;120-virtual"
TEST_SUFFIXES: tuple[str, ...] = (
    ".pass.cpp",
    ".fail.cpp",
    ".runfail.cpp",
    ".sh.cpp",
)

_PRE_SM_FEATURE_NAMES: frozenset[str] = frozenset(
    threshold.feature for threshold in PRE_SM_THRESHOLDS
)
_DIRECTIVE_RE = re.compile(r"^\s*(?://|#)\s*(UNSUPPORTED|REQUIRES)\s*:\s*(.*)$")
_PRE_SM_REF_RE = re.compile(r"\bpre-sm-[0-9]+[a-z]?\b")
_EXPR_TOKEN_RE = re.compile(r"\s*(\(|\)|&&|\|\||!|[^\s()!&|]+)")


class JobEligibilityStatus(str, enum.Enum):
    """Classification of a lit test against a single runtime GPU job."""

    ELIGIBLE = "eligible"
    SKIPPED_MASKED_BY_COMPILE_TARGETS = "skipped_masked_by_compile_targets"
    SKIPPED_RUNTIME_UNSUPPORTED = "skipped_runtime_unsupported"
    SKIPPED_OTHER_FEATURE = "skipped_other_feature"


@dataclass(frozen=True)
class ArchGatedTest:
    """Parsed directive metadata for an architecture-gated libcudacxx lit test."""

    relpath: str
    unsupported: tuple[str, ...]
    requires: tuple[str, ...]
    pre_sm_features: tuple[str, ...]
    is_compile_only: bool


@dataclass(frozen=True)
class RuntimeJob:
    """Normalized description of a libcudacxx runtime GPU job."""

    name: str
    compile_archs: tuple[CudaArch, ...]
    runtime_sm: int
    gpu_name: str
    features: frozenset[str]
    workflow: str = ""

    def arch_analysis(self) -> ArchFeatureAnalysis:
        return analyze_arch_features(
            self.compile_archs,
            [self.runtime_sm],
            will_execute=True,
        )


@dataclass(frozen=True)
class TestJobResult:
    """Outcome of evaluating one architecture-gated test on one runtime job."""

    job_name: str
    status: JobEligibilityStatus
    reason: str = ""


@dataclass(frozen=True)
class TestCoverageSummary:
    """Aggregated coverage summary for a single architecture-gated test."""

    test: ArchGatedTest
    results: tuple[TestJobResult, ...]

    @property
    def eligible_jobs(self) -> tuple[str, ...]:
        return tuple(
            r.job_name
            for r in self.results
            if r.status == JobEligibilityStatus.ELIGIBLE
        )

    @property
    def masked_jobs(self) -> tuple[str, ...]:
        return tuple(
            r.job_name
            for r in self.results
            if r.status == JobEligibilityStatus.SKIPPED_MASKED_BY_COMPILE_TARGETS
        )

    @property
    def runtime_unsupported_jobs(self) -> tuple[str, ...]:
        return tuple(
            r.job_name
            for r in self.results
            if r.status == JobEligibilityStatus.SKIPPED_RUNTIME_UNSUPPORTED
        )

    @property
    def other_skipped_jobs(self) -> tuple[str, ...]:
        return tuple(
            r.job_name
            for r in self.results
            if r.status == JobEligibilityStatus.SKIPPED_OTHER_FEATURE
        )

    @property
    def is_covered(self) -> bool:
        return len(self.eligible_jobs) > 0

    @property
    def is_uncovered_due_to_masking(self) -> bool:
        return not self.is_covered and len(self.masked_jobs) > 0


@dataclass(frozen=True)
class CoverageReport:
    """Aggregated runtime coverage audit across a set of runtime jobs."""

    workflow: str
    jobs: tuple[RuntimeJob, ...]
    tests: tuple[TestCoverageSummary, ...]

    @property
    def covered_tests(self) -> tuple[TestCoverageSummary, ...]:
        return tuple(t for t in self.tests if t.is_covered)

    @property
    def uncovered_tests(self) -> tuple[TestCoverageSummary, ...]:
        return tuple(t for t in self.tests if not t.is_covered)

    @property
    def uncovered_due_to_masking(self) -> tuple[TestCoverageSummary, ...]:
        return tuple(t for t in self.tests if t.is_uncovered_due_to_masking)

    @property
    def uncovered_no_capable_gpu(self) -> tuple[TestCoverageSummary, ...]:
        return tuple(
            t
            for t in self.tests
            if not t.is_covered and not t.is_uncovered_due_to_masking
        )

    @property
    def masked_tests(self) -> tuple[TestCoverageSummary, ...]:
        return tuple(t for t in self.tests if t.masked_jobs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow": self.workflow,
            "job_count": len(self.jobs),
            "jobs": [
                {
                    "name": job.name,
                    "gpu": job.gpu_name,
                    "runtime_sm": job.runtime_sm,
                    "compile_archs": [a.canonical for a in job.compile_archs],
                    "masked_pre_sm": sorted(job.arch_analysis().masked_pre_sm),
                }
                for job in self.jobs
            ],
            "summary": {
                "total_arch_gated_tests": len(self.tests),
                "covered_tests": len(self.covered_tests),
                "uncovered_tests": len(self.uncovered_tests),
                "uncovered_due_to_masking": len(self.uncovered_due_to_masking),
                "uncovered_no_capable_gpu": len(self.uncovered_no_capable_gpu),
                "tests_with_masked_jobs": len(self.masked_tests),
            },
            "uncovered": [
                {
                    "test": summary.test.relpath,
                    "pre_sm_features": list(summary.test.pre_sm_features),
                    "masked_jobs": list(summary.masked_jobs),
                    "runtime_unsupported_jobs": list(summary.runtime_unsupported_jobs),
                    "other_skipped_jobs": list(summary.other_skipped_jobs),
                }
                for summary in self.uncovered_tests
            ],
            "tests": [
                {
                    "test": summary.test.relpath,
                    "pre_sm_features": list(summary.test.pre_sm_features),
                    "covered": summary.is_covered,
                    "eligible_jobs": list(summary.eligible_jobs),
                    "masked_jobs": list(summary.masked_jobs),
                    "runtime_unsupported_jobs": list(summary.runtime_unsupported_jobs),
                    "other_skipped_jobs": list(summary.other_skipped_jobs),
                }
                for summary in self.tests
            ],
        }


def _tokenize_lit_expr(expr: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        match = _EXPR_TOKEN_RE.match(expr, pos)
        if not match:
            raise ValueError(f"Unable to tokenize lit expression: {expr!r}")
        tokens.append(match.group(1))
        pos = match.end()
    return tokens


def evaluate_lit_expression(expr: str, features: AbstractSet[str]) -> bool:
    """Evaluate a lit boolean feature expression against ``features``.

    Supports ``!``, ``&&``, ``||``, parentheses, and feature identifiers
    matching LLVM lit's ``BooleanExpression`` precedence.
    """
    tokens = _tokenize_lit_expr(expr)
    if not tokens:
        return False

    index = 0

    def peek() -> str | None:
        return tokens[index] if index < len(tokens) else None

    def consume(expected: str | None = None) -> str:
        nonlocal index
        if index >= len(tokens):
            raise ValueError(f"Unexpected end of lit expression: {expr!r}")
        tok = tokens[index]
        if expected is not None and tok != expected:
            raise ValueError(
                f"Expected {expected!r} in lit expression {expr!r}, found {tok!r}"
            )
        index += 1
        return tok

    def parse_or() -> bool:
        val = parse_and()
        while peek() == "||":
            consume("||")
            rhs = parse_and()
            val = val or rhs
        return val

    def parse_and() -> bool:
        val = parse_not()
        while peek() == "&&":
            consume("&&")
            rhs = parse_not()
            val = val and rhs
        return val

    def parse_not() -> bool:
        if peek() == "!":
            consume("!")
            return not parse_not()
        return parse_primary()

    def parse_primary() -> bool:
        tok = peek()
        if tok == "(":
            consume("(")
            val = parse_or()
            consume(")")
            return val
        if tok is None or tok in (")", "&&", "||"):
            raise ValueError(f"Unexpected token {tok!r} in lit expression: {expr!r}")
        consume()
        return tok in features

    result = parse_or()
    if index != len(tokens):
        raise ValueError(
            f"Trailing tokens {tokens[index:]!r} in lit expression: {expr!r}"
        )
    return result


def is_compile_only_test(relpath: str) -> bool:
    """Return True for compile-only lit tests (matching ``LibcxxTestFormat``)."""
    normalized = relpath.replace("\\", "/")
    if normalized.endswith((".fail.cpp", ".fail.mm")):
        return True
    parts = normalized.split("/")
    return (
        len(parts) >= 2
        and parts[0] == "cuda"
        and parts[1] == "ptx"
        and normalized.endswith(".compile.pass.cpp")
    )


def parse_test_directives(source_text: str, relpath: str) -> ArchGatedTest | None:
    """Parse ``UNSUPPORTED:`` and ``REQUIRES:`` clauses from a lit test file.

    Returns an ``ArchGatedTest`` if the test references any ``pre-sm-*``
    feature in its directives, or ``None`` otherwise.
    """
    unsupported: list[str] = []
    requires: list[str] = []
    pre_sm_refs: set[str] = set()

    for line in source_text.splitlines():
        match = _DIRECTIVE_RE.match(line)
        if not match:
            continue
        keyword, payload = match.groups()
        clauses = [clause.strip() for clause in payload.split(",") if clause.strip()]
        if keyword == "UNSUPPORTED":
            unsupported.extend(clauses)
        else:
            requires.extend(clauses)
        for clause in clauses:
            for ref in _PRE_SM_REF_RE.findall(clause):
                pre_sm_refs.add(ref)

    if not pre_sm_refs:
        return None

    return ArchGatedTest(
        relpath=relpath.replace("\\", "/"),
        unsupported=tuple(unsupported),
        requires=tuple(requires),
        pre_sm_features=tuple(sorted(pre_sm_refs)),
        is_compile_only=is_compile_only_test(relpath),
    )


def scan_arch_gated_tests(
    test_root: Path,
    *,
    runtime_only: bool = True,
) -> list[ArchGatedTest]:
    """Scan ``test_root`` for architecture-gated libcudacxx lit tests."""
    gated_tests: list[ArchGatedTest] = []
    for path in sorted(test_root.rglob("*")):
        if not path.is_file():
            continue
        if not path.name.endswith(TEST_SUFFIXES):
            continue
        relpath = path.relative_to(test_root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        parsed = parse_test_directives(text, relpath)
        if parsed is None:
            continue
        if runtime_only and parsed.is_compile_only:
            continue
        gated_tests.append(parsed)
    return gated_tests


def _directives_allow_execution(
    test: ArchGatedTest, features: AbstractSet[str]
) -> tuple[bool, str]:
    for clause in test.unsupported:
        if evaluate_lit_expression(clause, features):
            return False, f"UNSUPPORTED: {clause}"
    for clause in test.requires:
        if not evaluate_lit_expression(clause, features):
            return False, f"missing REQUIRES: {clause}"
    return True, ""


def evaluate_test_on_job(test: ArchGatedTest, job: RuntimeJob) -> TestJobResult:
    """Evaluate whether ``test`` executes on ``job`` and attribute any skip."""
    analysis = job.arch_analysis()
    base_features = set(job.features) - _PRE_SM_FEATURE_NAMES

    effective_features = (
        base_features | analysis.effective_pre_sm | analysis.runtime_features
    )
    allowed, effective_reason = _directives_allow_execution(test, effective_features)
    if allowed:
        if analysis.has_compatible_target is False:
            return TestJobResult(
                job_name=job.name,
                status=JobEligibilityStatus.SKIPPED_RUNTIME_UNSUPPORTED,
                reason=(
                    f"no compiled target in {analysis.compile_arch_labels} "
                    f"can run on runtime sm_{job.runtime_sm}"
                ),
            )
        return TestJobResult(job_name=job.name, status=JobEligibilityStatus.ELIGIBLE)

    # Counterfactual check with only runtime SM features (without compile-target masking).
    runtime_only_features = (
        base_features | analysis.runtime_pre_sm | analysis.runtime_features
    )
    runtime_allowed, runtime_reason = _directives_allow_execution(
        test, runtime_only_features
    )
    if runtime_allowed:
        if analysis.has_compatible_target is False:
            return TestJobResult(
                job_name=job.name,
                status=JobEligibilityStatus.SKIPPED_RUNTIME_UNSUPPORTED,
                reason=(
                    f"no compiled target in {analysis.compile_arch_labels} "
                    f"can run on runtime sm_{job.runtime_sm}"
                ),
            )
        return TestJobResult(
            job_name=job.name,
            status=JobEligibilityStatus.SKIPPED_MASKED_BY_COMPILE_TARGETS,
            reason=(
                f"{effective_reason} triggered by compile targets "
                f"{analysis.compile_arch_labels} on runtime sm_{job.runtime_sm}"
            ),
        )

    # Counterfactual check with NO pre-sm-* features at all distinguishes
    # genuine runtime hardware skips from unrelated platform/mode skips.
    no_sm_features = base_features | analysis.runtime_features
    no_sm_allowed, _ = _directives_allow_execution(test, no_sm_features)
    if no_sm_allowed:
        return TestJobResult(
            job_name=job.name,
            status=JobEligibilityStatus.SKIPPED_RUNTIME_UNSUPPORTED,
            reason=f"{runtime_reason} on runtime sm_{job.runtime_sm}",
        )

    return TestJobResult(
        job_name=job.name,
        status=JobEligibilityStatus.SKIPPED_OTHER_FEATURE,
        reason=runtime_reason,
    )


def audit_runtime_coverage(
    tests: Sequence[ArchGatedTest],
    jobs: Sequence[RuntimeJob],
    *,
    workflow: str = "",
) -> CoverageReport:
    """Evaluate all architecture-gated tests across all runtime jobs."""
    summaries = tuple(
        TestCoverageSummary(
            test=test,
            results=tuple(evaluate_test_on_job(test, job) for job in jobs),
        )
        for test in tests
    )
    return CoverageReport(
        workflow=workflow,
        jobs=tuple(jobs),
        tests=summaries,
    )


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_flow_mapping(text: str) -> dict[str, Any]:
    """Parse a single-line YAML flow mapping without requiring PyYAML."""
    src = text.strip()
    pos = 0
    length = len(src)

    def skip_ws() -> None:
        nonlocal pos
        while pos < length and src[pos].isspace():
            pos += 1

    def parse_quoted(quote: str) -> str:
        nonlocal pos
        pos += 1
        chars: list[str] = []
        while pos < length:
            ch = src[pos]
            if ch == quote:
                if quote == "'" and pos + 1 < length and src[pos + 1] == "'":
                    chars.append("'")
                    pos += 2
                    continue
                pos += 1
                return "".join(chars)
            if quote == '"' and ch == "\\" and pos + 1 < length:
                pos += 1
                chars.append(src[pos])
                pos += 1
                continue
            chars.append(ch)
            pos += 1
        raise ValueError(f"Unterminated string in flow mapping: {text!r}")

    def parse_scalar(*, stop_chars: str) -> Any:
        nonlocal pos
        skip_ws()
        if pos < length and src[pos] in ("'", '"'):
            return parse_quoted(src[pos])
        start = pos
        while pos < length and src[pos] not in stop_chars:
            pos += 1
        raw = src[start:pos].strip()
        if raw == "true":
            return True
        if raw == "false":
            return False
        if raw in ("null", "~", ""):
            return None
        if re.fullmatch(r"-?\d+", raw):
            return int(raw)
        return raw

    def parse_value(*, stop_chars: str) -> Any:
        skip_ws()
        if pos >= length:
            return None
        ch = src[pos]
        if ch == "{":
            return parse_dict()
        if ch == "[":
            return parse_list()
        return parse_scalar(stop_chars=stop_chars)

    def parse_list() -> list[Any]:
        nonlocal pos
        pos += 1  # consume '['
        items: list[Any] = []
        while True:
            skip_ws()
            if pos >= length:
                raise ValueError(f"Unterminated list in flow mapping: {text!r}")
            if src[pos] == "]":
                pos += 1
                return items
            items.append(parse_value(stop_chars=",]"))
            skip_ws()
            if pos < length and src[pos] == ",":
                pos += 1

    def parse_dict() -> dict[str, Any]:
        nonlocal pos
        if pos >= length or src[pos] != "{":
            raise ValueError(f"Expected '{{' in flow mapping: {text!r}")
        pos += 1
        mapping: dict[str, Any] = {}
        while True:
            skip_ws()
            if pos >= length:
                raise ValueError(f"Unterminated dict in flow mapping: {text!r}")
            if src[pos] == "}":
                pos += 1
                return mapping
            key = parse_scalar(stop_chars=":}")
            skip_ws()
            if pos >= length or src[pos] != ":":
                raise ValueError(f"Expected ':' after key {key!r} in {text!r}")
            pos += 1
            value = parse_value(stop_chars=",}")
            mapping[str(key)] = value
            skip_ws()
            if pos < length and src[pos] == ",":
                pos += 1

    parsed = parse_dict()
    skip_ws()
    if pos != length:
        raise ValueError(f"Trailing content in flow mapping: {text!r}")
    return parsed


def _load_matrix_data(matrix_path: Path) -> dict[str, Any]:
    """Load ``ci/matrix.yaml`` using PyYAML if installed, else a stdlib parser."""
    content = matrix_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        return _load_matrix_data_stdlib(content)
    data = yaml.safe_load(content)
    if not isinstance(data, dict):
        raise ValueError(f"Unexpected YAML root in {matrix_path}")
    return data


def _load_matrix_data_stdlib(content: str) -> dict[str, Any]:
    """Fallback stdlib parser extracting ``gpus``, ``ctk_versions``, and ``workflows`` from ``ci/matrix.yaml``."""
    gpus: dict[str, dict[str, Any]] = {}
    ctk_versions: dict[str, dict[str, Any]] = {}
    workflows: dict[str, list[dict[str, Any]]] = {}

    top_section: str | None = None
    sub_section: str | None = None

    for raw_line in content.splitlines():
        line = _strip_yaml_comment(raw_line).rstrip()
        if not line.strip():
            continue

        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if indent == 0 and stripped.endswith(":"):
            top_section = stripped[:-1]
            sub_section = None
            continue

        if top_section == "gpus" and indent == 2 and ":" in stripped:
            key, _, rest = stripped.partition(":")
            rest = rest.strip()
            if rest.startswith("{"):
                gpus[key.strip()] = _parse_flow_mapping(rest)
        elif top_section == "ctk_versions" and indent == 2 and ":" in stripped:
            key, _, rest = stripped.partition(":")
            clean_key = key.strip().strip("'\"")
            rest = rest.strip()
            if rest.startswith("{"):
                ctk_versions[clean_key] = _parse_flow_mapping(rest)
            else:
                ctk_versions[clean_key] = {}
        elif top_section == "workflows":
            if indent == 2 and stripped.endswith(":"):
                sub_section = stripped[:-1]
                workflows.setdefault(sub_section, [])
            elif sub_section is not None and indent == 4 and stripped.startswith("- {"):
                workflows[sub_section].append(_parse_flow_mapping(stripped[2:].strip()))

    return {
        "gpus": gpus,
        "ctk_versions": ctk_versions,
        "workflows": workflows,
    }


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _resolve_ctk_version(ctk_tag: str, ctk_versions: dict[str, Any]) -> str:
    if ctk_tag in ctk_versions:
        return ctk_tag
    for version, info in ctk_versions.items():
        if not isinstance(info, dict):
            continue
        aliases = _as_list(info.get("alias"))
        if ctk_tag in aliases:
            return str(version)
    return ctk_tag


def _resolve_stds(std_spec: Any) -> list[int]:
    if std_spec in (None, "max"):
        return [23]
    if std_spec == "min":
        return [17]
    if std_spec == "minmax":
        return [17, 23]
    if std_spec == "all":
        return [17, 20, 23]
    return [int(s) for s in _as_list(std_spec)]


def _build_job_features(
    *,
    job_type: str,
    cpu: str,
    cxx: str,
    ctk_version: str,
    std: int,
    args: str,
    cmake_options: str,
) -> frozenset[str]:
    features: set[str] = {"linux", f"c++{std}"}
    if cpu == "arm64":
        features.add("aarch64-unknown-linux-gnu")
    else:
        features.add("x86_64-unknown-linux-gnu")

    if job_type == "nvrtc":
        features.add("nvrtc")
        features.add("libcpp-no-exceptions")
    else:
        features.add("nvcc")
        ctk_match = re.match(r"^(\d+)(?:\.(\d+))?", ctk_version)
        if ctk_match:
            major, minor = ctk_match.groups()
            features.add(f"nvcc-{major}")
            if minor is not None:
                features.add(f"nvcc-{major}.{minor}")

    if cxx.startswith("gcc"):
        features.add("gcc")
    elif cxx.startswith("clang"):
        features.add("clang")
    elif cxx.startswith("msvc"):
        features.add("msvc")
        features.add("windows")
        features.discard("linux")

    if "-enable-tile" in args:
        features.add("enable-tile")
    if "CCCL_ENABLE_FASTMATH=ON" in cmake_options:
        features.add("fast-math")

    return frozenset(features)


def load_runtime_jobs_from_matrix(
    matrix_path: Path,
    *,
    workflow: str = "pull_request",
    default_compile_archs: str = DEFAULT_ALL_MAJOR_CCCL_ARCHS,
) -> list[RuntimeJob]:
    """Extract libcudacxx runtime GPU jobs for ``workflow`` from ``ci/matrix.yaml``."""
    data = _load_matrix_data(matrix_path)
    gpus = data.get("gpus", {})
    ctk_versions = data.get("ctk_versions", {})
    workflows = data.get("workflows", {})
    entries = workflows.get(workflow, [])

    # Determine the latest CTK version for entries that omit `ctk`.
    default_ctk = _resolve_ctk_version("13.X", ctk_versions)
    runtime_jobs: list[RuntimeJob] = []

    for entry in entries:
        projects = _as_list(entry.get("project", ["libcudacxx", "cub", "thrust"]))
        if "libcudacxx" not in projects:
            continue

        job_types = [
            jt for jt in _as_list(entry.get("jobs")) if jt in ("test", "nvrtc")
        ]
        if not job_types:
            continue

        ctk_list = _as_list(entry.get("ctk", default_ctk))
        cxx_list = _as_list(entry.get("cxx", "gcc"))
        cpu_list = _as_list(entry.get("cpu", "amd64"))
        gpu_list = _as_list(entry.get("gpu", "t4"))
        std_list = _resolve_stds(entry.get("std", "max"))
        sm_list = _as_list(entry.get("sm")) if "sm" in entry else [None]
        args = str(entry.get("args", ""))
        cmake_options = str(entry.get("cmake_options", ""))

        for job_type in job_types:
            for ctk_tag in ctk_list:
                resolved_ctk = _resolve_ctk_version(str(ctk_tag), ctk_versions)
                for cxx in cxx_list:
                    cxx_str = str(cxx)
                    # Windows GPU runners are excluded in workflows.exclude.
                    if cxx_str.startswith("msvc"):
                        continue
                    for cpu in cpu_list:
                        for gpu_key in gpu_list:
                            gpu_info = gpus.get(str(gpu_key))
                            if gpu_info is None:
                                raise KeyError(
                                    f"Unknown GPU {gpu_key!r} in {matrix_path}"
                                )
                            runtime_sm = int(gpu_info["sm"])
                            gpu_name = str(gpu_info.get("name", gpu_key))
                            for std in std_list:
                                for sm_spec in sm_list:
                                    if sm_spec == "gpu":
                                        raw_compile = str(runtime_sm)
                                        sm_label = f"sm{{{runtime_sm}}}"
                                    elif sm_spec is None:
                                        raw_compile = default_compile_archs
                                        sm_label = "sm{all-major-cccl}"
                                    else:
                                        raw_compile = str(sm_spec)
                                        sm_label = f"sm{{{raw_compile}}}"

                                    compile_archs = tuple(
                                        parse_compute_archs(raw_compile)
                                    )
                                    features = _build_job_features(
                                        job_type=job_type,
                                        cpu=str(cpu),
                                        cxx=cxx_str,
                                        ctk_version=resolved_ctk,
                                        std=std,
                                        args=args,
                                        cmake_options=cmake_options,
                                    )
                                    extras = []
                                    if args:
                                        extras.append(args)
                                    if cmake_options:
                                        extras.append(cmake_options)
                                    extra_str = f" {' '.join(extras)}" if extras else ""
                                    name = (
                                        f"[{workflow}] CTK{resolved_ctk} {cxx_str} "
                                        f"C++{std} {job_type}({cpu}, {gpu_name}) "
                                        f"{sm_label}{extra_str}"
                                    )
                                    runtime_jobs.append(
                                        RuntimeJob(
                                            name=name,
                                            compile_archs=compile_archs,
                                            runtime_sm=runtime_sm,
                                            gpu_name=gpu_name,
                                            features=features,
                                            workflow=workflow,
                                        )
                                    )

    return runtime_jobs


def format_coverage_report(report: CoverageReport) -> str:
    """Format a human-readable summary of architecture-gated runtime coverage."""
    lines: list[str] = []
    header = f"libcudacxx runtime architecture coverage ({report.workflow or 'custom'})"
    lines.append(header)
    lines.append("=" * len(header))
    lines.append(f"Runtime GPU jobs analyzed: {len(report.jobs)}")
    for job in report.jobs:
        analysis = job.arch_analysis()
        masked_str = (
            f" [MASKED: {', '.join(sorted(analysis.masked_pre_sm))}]"
            if analysis.masked_pre_sm
            else ""
        )
        lines.append(
            f"  - {job.name} (runtime sm_{job.runtime_sm}, "
            f"compile={analysis.compile_arch_labels}){masked_str}"
        )

    lines.append("")
    lines.append(
        f"Architecture-gated runtime tests: {len(report.tests)} "
        f"(covered={len(report.covered_tests)}, "
        f"uncovered={len(report.uncovered_tests)}, "
        f"uncovered_due_to_masking={len(report.uncovered_due_to_masking)}, "
        f"tests_with_masked_jobs={len(report.masked_tests)})"
    )

    if report.uncovered_due_to_masking:
        lines.append("")
        lines.append("UNCOVERED DUE TO COMPILE-TARGET MASKING:")
        for summary in report.uncovered_due_to_masking:
            lines.append(
                f"  - {summary.test.relpath} ({', '.join(summary.test.pre_sm_features)}) "
                f"masked on {len(summary.masked_jobs)} capable job(s)"
            )

    if report.uncovered_no_capable_gpu:
        lines.append("")
        lines.append("UNCOVERED (NO CAPABLE GPU JOB IN WORKFLOW):")
        for summary in report.uncovered_no_capable_gpu:
            lines.append(
                f"  - {summary.test.relpath} ({', '.join(summary.test.pre_sm_features)})"
            )

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit runtime CI coverage for architecture-gated libcudacxx lit tests."
    )
    repo_root = Path(__file__).resolve().parents[5]
    parser.add_argument(
        "--test-root",
        type=Path,
        default=repo_root / "libcudacxx" / "test" / "libcudacxx",
        help="Path to libcudacxx/test/libcudacxx",
    )
    parser.add_argument(
        "--matrix",
        type=Path,
        default=repo_root / "ci" / "matrix.yaml",
        help="Path to ci/matrix.yaml",
    )
    parser.add_argument(
        "--workflow",
        default="pull_request",
        help="Workflow name in ci/matrix.yaml (e.g., pull_request, nightly, weekly)",
    )
    parser.add_argument(
        "--default-compile-archs",
        default=DEFAULT_ALL_MAJOR_CCCL_ARCHS,
        help="Fallback compile architecture list for jobs inheriting all-major-cccl",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of text summary",
    )
    parser.add_argument(
        "--fail-on-uncovered",
        action="store_true",
        help="Exit non-zero if any architecture-gated runtime test has zero eligible jobs",
    )
    parser.add_argument(
        "--fail-on-masked",
        action="store_true",
        help="Exit non-zero if any test is masked by older compile targets on a capable GPU",
    )
    args = parser.parse_args(argv)

    tests = scan_arch_gated_tests(args.test_root, runtime_only=True)
    jobs = load_runtime_jobs_from_matrix(
        args.matrix,
        workflow=args.workflow,
        default_compile_archs=args.default_compile_archs,
    )
    report = audit_runtime_coverage(tests, jobs, workflow=args.workflow)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_coverage_report(report))

    if args.fail_on_uncovered and report.uncovered_tests:
        return 1
    if args.fail_on_masked and report.masked_tests:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
