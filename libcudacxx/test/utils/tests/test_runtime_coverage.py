# ===----------------------------------------------------------------------===##
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#
# ===----------------------------------------------------------------------===##

"""CPU-executable regression tests for libcudacxx runtime architecture coverage auditing."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

UTILS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(UTILS_ROOT) not in sys.path:
    sys.path.insert(0, str(UTILS_ROOT))

from libcudacxx.test.arch import parse_compute_archs  # noqa: E402
from libcudacxx.test.runtime_coverage import (  # noqa: E402
    DEFAULT_ALL_MAJOR_CCCL_ARCHS,
    ArchGatedTest,
    JobEligibilityStatus,
    RuntimeJob,
    audit_runtime_coverage,
    evaluate_lit_expression,
    evaluate_test_on_job,
    format_coverage_report,
    is_compile_only_test,
    load_runtime_jobs_from_matrix,
    parse_test_directives,
    scan_arch_gated_tests,
)
from libcudacxx.test.runtime_coverage import main as coverage_main  # noqa: E402


def _job(
    name: str,
    *,
    compile_archs: str,
    runtime_sm: int,
    gpu_name: str = "GPU",
    features: set[str] | None = None,
) -> RuntimeJob:
    base = {
        "linux",
        "nvcc",
        "nvcc-13",
        "nvcc-13.5",
        "c++23",
        "x86_64-unknown-linux-gnu",
    }
    if features is not None:
        base = set(features)
    return RuntimeJob(
        name=name,
        compile_archs=tuple(parse_compute_archs(compile_archs)),
        runtime_sm=runtime_sm,
        gpu_name=gpu_name,
        features=frozenset(base),
        workflow="synthetic",
    )


class TestLitExpressionEvaluator(unittest.TestCase):
    def test_boolean_operators_and_precedence(self) -> None:
        feats = {"linux", "nvcc", "pre-sm-90", "c++20", "aarch64-unknown-linux-gnu"}
        self.assertTrue(evaluate_lit_expression("pre-sm-90", feats))
        self.assertFalse(evaluate_lit_expression("windows", feats))
        self.assertTrue(evaluate_lit_expression("!windows", feats))
        self.assertFalse(evaluate_lit_expression("windows && pre-sm-90", feats))
        self.assertTrue(evaluate_lit_expression("linux && pre-sm-90", feats))
        self.assertFalse(evaluate_lit_expression("clang && !nvcc", feats))
        self.assertTrue(evaluate_lit_expression("!clang && nvcc", feats))
        self.assertTrue(
            evaluate_lit_expression(
                "windows && pre-sm-70 || !windows && pre-sm-90", feats
            )
        )
        self.assertFalse(
            evaluate_lit_expression("!(linux && (pre-sm-90 || c++17))", feats)
        )
        self.assertTrue(
            evaluate_lit_expression("aarch64-unknown-linux-gnu && c++20", feats)
        )

    def test_malformed_expressions_raise_value_error(self) -> None:
        for bad in ("(pre-sm-90", "pre-sm-90 &&", "|| pre-sm-90", "pre-sm-90 )"):
            with self.subTest(expr=bad), self.assertRaises(ValueError):
                evaluate_lit_expression(bad, {"pre-sm-90"})


class TestDirectiveScanner(unittest.TestCase):
    def test_parse_directives_extracts_clauses_and_pre_sm_refs(self) -> None:
        src = (
            "// UNSUPPORTED: libcpp-has-no-threads, pre-sm-90\n"
            "// UNSUPPORTED: windows && pre-sm-70\n"
            "// REQUIRES: c++20\n"
            "int main() { return 0; }\n"
        )
        parsed = parse_test_directives(src, "cuda/barrier/demo.pass.cpp")
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(
            parsed.unsupported,
            ("libcpp-has-no-threads", "pre-sm-90", "windows && pre-sm-70"),
        )
        self.assertEqual(parsed.requires, ("c++20",))
        self.assertEqual(parsed.pre_sm_features, ("pre-sm-70", "pre-sm-90"))
        self.assertFalse(parsed.is_compile_only)

    def test_non_arch_gated_test_returns_none(self) -> None:
        src = "// UNSUPPORTED: nvrtc\nint main() { return 0; }\n"
        self.assertIsNone(parse_test_directives(src, "std/foo.pass.cpp"))

    def test_compile_only_classification_matches_lit_format(self) -> None:
        self.assertTrue(is_compile_only_test("cuda/barrier/scope.fail.cpp"))
        self.assertTrue(is_compile_only_test("cuda/ptx/foo.compile.pass.cpp"))
        self.assertFalse(is_compile_only_test("cuda/barrier/cp_async_bulk.pass.cpp"))
        self.assertFalse(is_compile_only_test("cuda/barrier/arrive_tx.runfail.cpp"))

    def test_scan_arch_gated_tests_filters_compile_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "cuda" / "barrier").mkdir(parents=True)
            (root / "cuda" / "ptx").mkdir(parents=True)
            (root / "cuda" / "barrier" / "run.pass.cpp").write_text(
                "// UNSUPPORTED: pre-sm-90\n", encoding="utf-8"
            )
            (root / "cuda" / "barrier" / "neg.fail.cpp").write_text(
                "// UNSUPPORTED: pre-sm-90\n", encoding="utf-8"
            )
            (root / "cuda" / "ptx" / "check.compile.pass.cpp").write_text(
                "// UNSUPPORTED: pre-sm-90\n", encoding="utf-8"
            )
            (root / "cuda" / "barrier" / "plain.pass.cpp").write_text(
                "int main() {}\n", encoding="utf-8"
            )

            runtime_tests = scan_arch_gated_tests(root, runtime_only=True)
            self.assertEqual(
                [t.relpath for t in runtime_tests], ["cuda/barrier/run.pass.cpp"]
            )

            all_tests = scan_arch_gated_tests(root, runtime_only=False)
            self.assertEqual(
                [t.relpath for t in all_tests],
                [
                    "cuda/barrier/neg.fail.cpp",
                    "cuda/barrier/run.pass.cpp",
                    "cuda/ptx/check.compile.pass.cpp",
                ],
            )


class TestCoverageAttribution(unittest.TestCase):
    def test_masking_vs_legitimate_runtime_skip_vs_other_feature(self) -> None:
        test_sm90 = ArchGatedTest(
            relpath="cuda/barrier/cp_async_bulk.pass.cpp",
            unsupported=("pre-sm-90", "nvrtc"),
            requires=(),
            pre_sm_features=("pre-sm-90",),
            is_compile_only=False,
        )

        # H100 with all-major-cccl -> masked by older compile target (sm_75).
        h100_all = _job(
            "h100-all",
            compile_archs=DEFAULT_ALL_MAJOR_CCCL_ARCHS,
            runtime_sm=90,
            gpu_name="H100",
        )
        res_masked = evaluate_test_on_job(test_sm90, h100_all)
        self.assertEqual(
            res_masked.status,
            JobEligibilityStatus.SKIPPED_MASKED_BY_COMPILE_TARGETS,
        )

        # H100 with sm=90 -> eligible!
        h100_sm90 = _job(
            "h100-sm90", compile_archs="90", runtime_sm=90, gpu_name="H100"
        )
        res_ok = evaluate_test_on_job(test_sm90, h100_sm90)
        self.assertEqual(res_ok.status, JobEligibilityStatus.ELIGIBLE)

        # T4 with all-major-cccl -> legitimate runtime hardware skip.
        t4_all = _job(
            "t4-all",
            compile_archs=DEFAULT_ALL_MAJOR_CCCL_ARCHS,
            runtime_sm=75,
            gpu_name="T4",
        )
        res_t4 = evaluate_test_on_job(test_sm90, t4_all)
        self.assertEqual(
            res_t4.status,
            JobEligibilityStatus.SKIPPED_RUNTIME_UNSUPPORTED,
        )

        # H100 NVRTC job with all-major-cccl -> skipped by nvrtc, NOT compile masking.
        h100_nvrtc = _job(
            "h100-nvrtc",
            compile_archs=DEFAULT_ALL_MAJOR_CCCL_ARCHS,
            runtime_sm=90,
            gpu_name="H100",
            features={"linux", "nvrtc", "c++23", "x86_64-unknown-linux-gnu"},
        )
        res_nvrtc = evaluate_test_on_job(test_sm90, h100_nvrtc)
        self.assertEqual(
            res_nvrtc.status,
            JobEligibilityStatus.SKIPPED_OTHER_FEATURE,
        )

    def test_compound_windows_and_pre_sm_70_is_eligible_on_linux_t4(self) -> None:
        test_win = ArchGatedTest(
            relpath="cuda/atomics/atomic.local.pass.cpp",
            unsupported=("windows && pre-sm-70",),
            requires=(),
            pre_sm_features=("pre-sm-70",),
            is_compile_only=False,
        )
        t4_job = _job("t4", compile_archs="75", runtime_sm=75, gpu_name="T4")
        self.assertEqual(
            evaluate_test_on_job(test_win, t4_job).status,
            JobEligibilityStatus.ELIGIBLE,
        )

    def test_requires_negated_pre_sm_works(self) -> None:
        test_req = ArchGatedTest(
            relpath="cuda/barrier/requires_sm90.pass.cpp",
            unsupported=(),
            requires=("!pre-sm-90",),
            pre_sm_features=("pre-sm-90",),
            is_compile_only=False,
        )
        h100_all = _job(
            "h100-all", compile_archs=DEFAULT_ALL_MAJOR_CCCL_ARCHS, runtime_sm=90
        )
        h100_90 = _job("h100-90", compile_archs="90", runtime_sm=90)
        self.assertEqual(
            evaluate_test_on_job(test_req, h100_all).status,
            JobEligibilityStatus.SKIPPED_MASKED_BY_COMPILE_TARGETS,
        )
        self.assertEqual(
            evaluate_test_on_job(test_req, h100_90).status,
            JobEligibilityStatus.ELIGIBLE,
        )

    def test_incompatible_sass_target_not_marked_eligible(self) -> None:
        test_sm80 = ArchGatedTest(
            relpath="cuda/barrier/native_handle.pass.cpp",
            unsupported=("pre-sm-80",),
            requires=(),
            pre_sm_features=("pre-sm-80",),
            is_compile_only=False,
        )
        # 80-real SASS cannot execute on H100 (sm_90).
        bad_job = _job("h100-sm80-real", compile_archs="80-real", runtime_sm=90)
        self.assertEqual(
            evaluate_test_on_job(test_sm80, bad_job).status,
            JobEligibilityStatus.SKIPPED_RUNTIME_UNSUPPORTED,
        )


class TestWorkflowCoverageAudit(unittest.TestCase):
    def test_flags_tests_skipped_in_every_applicable_configuration(self) -> None:
        sm80_test = ArchGatedTest(
            relpath="cuda/annotated_ptr/createpolicy.pass.cpp",
            unsupported=("pre-sm-80",),
            requires=(),
            pre_sm_features=("pre-sm-80",),
            is_compile_only=False,
        )
        sm90_x86_only = ArchGatedTest(
            relpath="std/atomics/16b_integral_ref.pass.cpp",
            unsupported=("pre-sm-90", "aarch64-unknown-linux-gnu"),
            requires=(),
            pre_sm_features=("pre-sm-90",),
            is_compile_only=False,
        )
        sm90_portable = ArchGatedTest(
            relpath="cuda/barrier/cp_async_bulk.pass.cpp",
            unsupported=("pre-sm-90",),
            requires=(),
            pre_sm_features=("pre-sm-90",),
            is_compile_only=False,
        )

        # Scenario A: Weekly-style matrix (H100 only builds all-major-cccl) -> all 3 uncovered due to masking!
        weekly_jobs = [
            _job(
                "t4-all",
                compile_archs=DEFAULT_ALL_MAJOR_CCCL_ARCHS,
                runtime_sm=75,
                gpu_name="T4",
            ),
            _job(
                "h100-all",
                compile_archs=DEFAULT_ALL_MAJOR_CCCL_ARCHS,
                runtime_sm=90,
                gpu_name="H100",
            ),
        ]
        weekly_report = audit_runtime_coverage(
            [sm80_test, sm90_x86_only, sm90_portable],
            weekly_jobs,
            workflow="weekly-sim",
        )
        self.assertEqual(len(weekly_report.covered_tests), 0)
        self.assertEqual(len(weekly_report.uncovered_due_to_masking), 3)
        self.assertEqual(len(weekly_report.uncovered_no_capable_gpu), 0)

        # Scenario B: Nightly-style matrix (amd64 H100 uses all-major-cccl, arm64 GB300 uses sm=103)
        # -> portable tests are covered by GB300, but x86-only sm90 test has ZERO coverage!
        gb300_arm64 = _job(
            "gb300-arm64",
            compile_archs="103",
            runtime_sm=103,
            gpu_name="GB300",
            features={
                "linux",
                "nvcc",
                "nvcc-13",
                "nvcc-13.5",
                "c++23",
                "aarch64-unknown-linux-gnu",
            },
        )
        nightly_report = audit_runtime_coverage(
            [sm80_test, sm90_x86_only, sm90_portable],
            [*weekly_jobs, gb300_arm64],
            workflow="nightly-sim",
        )
        self.assertEqual(
            [t.test.relpath for t in nightly_report.covered_tests],
            [sm80_test.relpath, sm90_portable.relpath],
        )
        self.assertEqual(
            [t.test.relpath for t in nightly_report.uncovered_due_to_masking],
            [sm90_x86_only.relpath],
        )

        # Scenario C: Target-matched H100 job added -> all 3 covered!
        h100_matched = _job(
            "h100-sm90", compile_archs="90", runtime_sm=90, gpu_name="H100"
        )
        pr_report = audit_runtime_coverage(
            [sm80_test, sm90_x86_only, sm90_portable],
            [*weekly_jobs, h100_matched],
            workflow="pr-sim",
        )
        self.assertEqual(len(pr_report.covered_tests), 3)
        self.assertEqual(len(pr_report.uncovered_tests), 0)
        # Masking on h100-all is still visible!
        self.assertEqual(len(pr_report.masked_tests), 3)
        for summary in pr_report.tests:
            self.assertEqual(summary.eligible_jobs, ("h100-sm90",))
            self.assertEqual(summary.masked_jobs, ("h100-all",))
            self.assertEqual(summary.runtime_unsupported_jobs, ("t4-all",))

        # Scenario D: T4-only workflow -> uncovered_no_capable_gpu (not masking).
        lite_report = audit_runtime_coverage(
            [sm90_portable],
            [weekly_jobs[0]],
            workflow="lite-sim",
        )
        self.assertEqual(len(lite_report.uncovered_due_to_masking), 0)
        self.assertEqual(len(lite_report.uncovered_no_capable_gpu), 1)

    def test_report_formatting_and_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tests_dir = root / "tests"
            tests_dir.mkdir()
            (tests_dir / "sm90.pass.cpp").write_text(
                "// UNSUPPORTED: pre-sm-90\nint main() { return 0; }\n",
                encoding="utf-8",
            )
            matrix_path = root / "matrix.yaml"
            matrix_path.write_text(
                "ctk_versions:\n"
                "  '13.5': { alias: ['13.X'] }\n"
                "gpus:\n"
                "  t4: { name: 'T4', sm: 75 }\n"
                "  h100: { name: 'H100', sm: 90 }\n"
                "workflows:\n"
                "  masked_wf:\n"
                "    - {jobs: ['test'], project: 'libcudacxx', std: 'max', gpu: 'h100'}\n"
                "  covered_wf:\n"
                "    - {jobs: ['test'], project: 'libcudacxx', std: 'max', gpu: 't4'}\n"
                "    - {jobs: ['test'], project: 'libcudacxx', std: 'max', gpu: 'h100', sm: 'gpu'}\n",
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_masked = coverage_main(
                    [
                        "--test-root",
                        str(tests_dir),
                        "--matrix",
                        str(matrix_path),
                        "--workflow",
                        "masked_wf",
                        "--fail-on-uncovered",
                    ]
                )
            self.assertEqual(rc_masked, 1)
            self.assertIn("UNCOVERED DUE TO COMPILE-TARGET MASKING", buf.getvalue())

            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc_covered = coverage_main(
                    [
                        "--test-root",
                        str(tests_dir),
                        "--matrix",
                        str(matrix_path),
                        "--workflow",
                        "covered_wf",
                        "--json",
                        "--fail-on-uncovered",
                        "--fail-on-masked",
                    ]
                )
            self.assertEqual(rc_covered, 0)
            payload = json.loads(buf_json.getvalue())
            self.assertEqual(payload["summary"]["covered_tests"], 1)
            self.assertEqual(payload["summary"]["uncovered_tests"], 0)
            self.assertEqual(payload["summary"]["tests_with_masked_jobs"], 0)

            report = audit_runtime_coverage(
                scan_arch_gated_tests(tests_dir),
                load_runtime_jobs_from_matrix(matrix_path, workflow="covered_wf"),
                workflow="covered_wf",
            )
            text = format_coverage_report(report)
            self.assertIn("covered=1, uncovered=0", text)


class TestMatrixYamlIntegration(unittest.TestCase):
    def test_real_repository_matrix_and_tests_audit_cleanly(self) -> None:
        matrix_path = REPO_ROOT / "ci" / "matrix.yaml"
        test_root = REPO_ROOT / "libcudacxx" / "test" / "libcudacxx"
        if not matrix_path.is_file() or not test_root.is_dir():
            self.skipTest("Repository matrix.yaml or libcudacxx test tree unavailable")

        tests = scan_arch_gated_tests(test_root, runtime_only=True)
        self.assertGreater(len(tests), 0)
        all_refs = {ref for t in tests for ref in t.pre_sm_features}
        self.assertIn("pre-sm-80", all_refs)
        self.assertIn("pre-sm-90", all_refs)

        for workflow in ("pull_request", "pull_request_lite", "nightly", "weekly"):
            with self.subTest(workflow=workflow):
                jobs = load_runtime_jobs_from_matrix(matrix_path, workflow=workflow)
                self.assertGreater(len(jobs), 0)
                report = audit_runtime_coverage(tests, jobs, workflow=workflow)
                data = report.to_dict()
                self.assertEqual(data["workflow"], workflow)
                self.assertEqual(data["summary"]["total_arch_gated_tests"], len(tests))


if __name__ == "__main__":
    unittest.main()
