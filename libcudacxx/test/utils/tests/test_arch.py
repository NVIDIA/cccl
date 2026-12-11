# ===----------------------------------------------------------------------===##
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#
# ===----------------------------------------------------------------------===##

"""CPU-executable regression tests for SM architecture analysis and lit config."""

from __future__ import annotations

import ctypes
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

UTILS_ROOT = Path(__file__).resolve().parents[1]
if str(UTILS_ROOT) not in sys.path:
    sys.path.insert(0, str(UTILS_ROOT))

from libcudacxx.test.arch import (  # noqa: E402
    PRE_SM_THRESHOLDS,
    CudaArch,
    analyze_arch_features,
    compute_compile_pre_sm_features,
    compute_runtime_pre_sm_features,
    detect_runtime_compute_capabilities,
    format_arch_flags,
    parse_compute_archs,
    parse_cuda_arch,
    parse_runtime_compute_archs,
    runtime_arch_is_compatible,
)
from libcudacxx.test.executor import LocalExecutor, NoopExecutor  # noqa: E402

from libcudacxx.test import config as lit_config_mod  # noqa: E402

ALL_MAJOR_CCCL = "75-real;80-real;90-real;100-real;120-real;120-virtual"


class FakeCudaDriver:
    """In-memory mock of the CUDA Driver API for CPU-only testing."""

    def __init__(
        self,
        devices: list[tuple[int, int]] | None = None,
        *,
        init_rc: int = 0,
        count_rc: int = 0,
        get_rc: int = 0,
        cc_rc: int = 0,
    ) -> None:
        self.devices = list(devices or [])
        self.init_rc = init_rc
        self.count_rc = count_rc
        self.get_rc = get_rc
        self.cc_rc = cc_rc
        self.init_calls = 0

    def cuInit(self, _flags: int) -> int:
        self.init_calls += 1
        return self.init_rc

    def cuGetErrorString(self, code: int, out_ptr) -> int:
        out_ptr._obj.value = f"mock cuda error {code}".encode()
        return 0

    def cuDeviceGetCount(self, count_ptr) -> int:
        if self.count_rc != 0:
            return self.count_rc
        count_ptr._obj.value = len(self.devices)
        return 0

    def cuDeviceGet(self, dev_ptr, ordinal: int) -> int:
        if self.get_rc != 0:
            return self.get_rc
        dev_ptr._obj.value = ordinal
        return 0

    def cuDeviceComputeCapability(
        self, major_ptr, minor_ptr, device: ctypes.c_int
    ) -> int:
        if self.cc_rc != 0:
            return self.cc_rc
        major, minor = self.devices[device.value]
        major_ptr._obj.value = major
        minor_ptr._obj.value = minor
        return 0


class FakeLitConfig:
    def __init__(self, params: dict | None = None, *, no_execute: bool = False) -> None:
        self.params = dict(params or {})
        self.noExecute = no_execute
        self.notes: list[str] = []
        self.warnings: list[str] = []
        self.fatals: list[str] = []

    def note(self, msg: str) -> None:
        self.notes.append(msg)

    def warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def fatal(self, msg: str) -> None:
        self.fatals.append(msg)
        raise RuntimeError(msg)


class FakeCompiler:
    def __init__(self, compiler_type: str = "nvcc") -> None:
        self.type = compiler_type
        self.flags: list[str] = []
        self.compile_flags: list[str] = []
        self.link_flags: list[str] = []


def _make_configuration(
    *,
    compute_archs: str | None,
    compiler_type: str = "nvcc",
    params: dict | None = None,
    test_executable_mode: str = "normal",
    executor=None,
    no_execute: bool = False,
) -> tuple[lit_config_mod.Configuration, FakeLitConfig]:
    lit_cfg = FakeLitConfig(params=params, no_execute=no_execute)
    site_cfg = types.SimpleNamespace(
        available_features=set(),
        compute_archs=compute_archs,
    )
    cfg = lit_config_mod.Configuration(lit_cfg, site_cfg)
    cfg.cxx = FakeCompiler(compiler_type)
    cfg.test_executable_mode = test_executable_mode
    cfg.executor = LocalExecutor() if executor is None else executor
    return cfg, lit_cfg


class TestCudaArchParsing(unittest.TestCase):
    def test_parse_single_architectures(self) -> None:
        self.assertEqual(parse_cuda_arch("75"), CudaArch(75, "", "both"))
        self.assertEqual(parse_cuda_arch("80-real"), CudaArch(80, "", "real"))
        self.assertEqual(parse_cuda_arch("120-virtual"), CudaArch(120, "", "virtual"))
        self.assertEqual(parse_cuda_arch("90a"), CudaArch(90, "a", "both"))
        self.assertEqual(parse_cuda_arch("90a-real"), CudaArch(90, "a", "real"))
        self.assertEqual(parse_cuda_arch("100f"), CudaArch(100, "f", "both"))
        self.assertEqual(parse_cuda_arch("120f-virtual"), CudaArch(120, "f", "virtual"))

    def test_parse_compute_archs_delimiters_and_deduplication(self) -> None:
        archs = parse_compute_archs("90-real; 75-real, 80-real 90-real; ")
        self.assertEqual(
            [a.canonical for a in archs],
            ["75-real", "80-real", "90-real"],
        )

    def test_parse_compute_archs_empty_and_none(self) -> None:
        self.assertEqual(parse_compute_archs(None), [])
        self.assertEqual(parse_compute_archs(""), [])
        self.assertEqual(parse_compute_archs(" ; , "), [])

    def test_parse_invalid_tokens_raise_value_error(self) -> None:
        for bad in ("", "native", "sm_80", "90-bogus", "90ab", "compute_90"):
            with self.subTest(token=bad), self.assertRaises(ValueError):
                parse_cuda_arch(bad)

    def test_parse_runtime_compute_archs(self) -> None:
        self.assertEqual(parse_runtime_compute_archs("90"), [90])
        self.assertEqual(parse_runtime_compute_archs("90, 75; 90"), [75, 90])
        self.assertEqual(parse_runtime_compute_archs([103, 90]), [90, 103])
        self.assertEqual(parse_runtime_compute_archs("90a"), [90])
        self.assertEqual(parse_runtime_compute_archs(None), [])


class TestCompilerFlagFormatting(unittest.TestCase):
    def test_nvcc_flags(self) -> None:
        archs = parse_compute_archs("75-real;90a;120-virtual")
        self.assertEqual(
            format_arch_flags(archs, "nvcc"),
            [
                "-gencode=arch=compute_120,code=compute_120",
                "-gencode=arch=compute_120,code=sm_120",
                "-gencode=arch=compute_75,code=sm_75",
                "-gencode=arch=compute_90a,code=sm_90a",
            ],
        )

    def test_clang_flags(self) -> None:
        archs = parse_compute_archs("80-real;120-virtual")
        self.assertEqual(
            format_arch_flags(archs, "clang"),
            [
                "--cuda-gpu-arch=compute_120",
                "--cuda-gpu-arch=sm_120",
                "--cuda-gpu-arch=sm_80",
            ],
        )


class TestRuntimeCompatibility(unittest.TestCase):
    def test_real_sass_same_major_compatibility(self) -> None:
        sm80_real = parse_cuda_arch("80-real")
        self.assertFalse(sm80_real.can_run_on(75))
        self.assertTrue(sm80_real.can_run_on(80))
        self.assertTrue(sm80_real.can_run_on(86))
        self.assertTrue(sm80_real.can_run_on(89))
        self.assertFalse(sm80_real.can_run_on(90))
        self.assertFalse(sm80_real.can_run_on(100))

    def test_virtual_ptx_forward_compatibility(self) -> None:
        sm80_virt = parse_cuda_arch("80-virtual")
        self.assertFalse(sm80_virt.can_run_on(75))
        self.assertTrue(sm80_virt.can_run_on(80))
        self.assertTrue(sm80_virt.can_run_on(86))
        self.assertTrue(sm80_virt.can_run_on(90))
        self.assertTrue(sm80_virt.can_run_on(103))
        self.assertTrue(sm80_virt.can_run_on(120))

    def test_arch_specific_a_suffix_requires_exact_sm(self) -> None:
        sm90a = parse_cuda_arch("90a")
        self.assertFalse(sm90a.can_run_on(89))
        self.assertTrue(sm90a.can_run_on(90))
        self.assertFalse(sm90a.can_run_on(100))

    def test_family_specific_f_suffix_matches_major_family(self) -> None:
        sm100f = parse_cuda_arch("100f")
        self.assertFalse(sm100f.can_run_on(90))
        self.assertTrue(sm100f.can_run_on(100))
        self.assertTrue(sm100f.can_run_on(103))
        self.assertFalse(sm100f.can_run_on(120))

    def test_runtime_arch_is_compatible_helper(self) -> None:
        all_major = parse_compute_archs(ALL_MAJOR_CCCL)
        for sm in (75, 80, 86, 89, 90, 100, 103, 120):
            with self.subTest(runtime_sm=sm):
                self.assertTrue(runtime_arch_is_compatible(all_major, [sm]))

        only_sm90_real = parse_compute_archs("90-real")
        self.assertTrue(runtime_arch_is_compatible(only_sm90_real, [90]))
        self.assertFalse(runtime_arch_is_compatible(only_sm90_real, [75]))
        self.assertFalse(runtime_arch_is_compatible(only_sm90_real, [100]))


class TestCompileVsRuntimeAnalysis(unittest.TestCase):
    def test_all_major_on_t4_is_legitimate_skip_without_masking(self) -> None:
        analysis = analyze_arch_features(
            parse_compute_archs(ALL_MAJOR_CCCL),
            runtime_archs=[75],
            will_execute=True,
        )
        self.assertEqual(
            analysis.effective_pre_sm,
            frozenset({"pre-sm-80", "pre-sm-90", "pre-sm-90a"}),
        )
        self.assertEqual(analysis.masked_pre_sm, frozenset())
        self.assertEqual(analysis.runtime_only_pre_sm, frozenset())
        self.assertTrue(analysis.has_compatible_target)
        self.assertIn("runtime-sm-75", analysis.runtime_features)
        self.assertIn("runtime-pre-sm-80", analysis.runtime_features)
        self.assertIn("runtime-pre-sm-90", analysis.runtime_features)

    def test_all_major_on_h100_flags_masked_pre_sm_80_and_90(self) -> None:
        analysis = analyze_arch_features(
            parse_compute_archs(ALL_MAJOR_CCCL),
            runtime_archs=[90],
            will_execute=True,
        )
        # Compile safety still retains pre-sm-80/90 so sm_75 compilation is not broken.
        self.assertEqual(
            analysis.effective_pre_sm,
            frozenset({"pre-sm-80", "pre-sm-90", "pre-sm-90a"}),
        )
        # Runtime GPU (SM 90) supports SM 80 and SM 90, so both are masked.
        # pre-sm-90a is NOT masked because no compiled 90a target exists for H100.
        self.assertEqual(
            analysis.masked_pre_sm,
            frozenset({"pre-sm-80", "pre-sm-90"}),
        )
        self.assertEqual(analysis.runtime_pre_sm, frozenset())
        self.assertEqual(analysis.runtime_features, frozenset({"runtime-sm-90"}))
        self.assertTrue(analysis.has_compatible_target)

    def test_all_major_on_rtxa6000_masks_only_pre_sm_80(self) -> None:
        analysis = analyze_arch_features(
            parse_compute_archs(ALL_MAJOR_CCCL),
            runtime_archs=[86],
            will_execute=True,
        )
        self.assertEqual(analysis.masked_pre_sm, frozenset({"pre-sm-80"}))
        self.assertEqual(
            analysis.runtime_pre_sm,
            frozenset({"pre-sm-90", "pre-sm-90a"}),
        )
        self.assertTrue(analysis.has_compatible_target)

    def test_target_matched_h100_has_no_masking(self) -> None:
        analysis = analyze_arch_features(
            parse_compute_archs("90"),
            runtime_archs=[90],
            will_execute=True,
        )
        self.assertEqual(analysis.effective_pre_sm, frozenset({"pre-sm-90a"}))
        self.assertEqual(analysis.masked_pre_sm, frozenset())
        self.assertTrue(analysis.has_compatible_target)

    def test_target_matched_h100_90a_runs_all_thresholds(self) -> None:
        analysis = analyze_arch_features(
            parse_compute_archs("90a"),
            runtime_archs=[90],
            will_execute=True,
        )
        self.assertEqual(analysis.effective_pre_sm, frozenset())
        self.assertEqual(analysis.masked_pre_sm, frozenset())
        self.assertTrue(analysis.has_compatible_target)

    def test_mixed_75_and_90a_on_h100_masks_pre_sm_90a(self) -> None:
        analysis = analyze_arch_features(
            parse_compute_archs("75;90a"),
            runtime_archs=[90],
            will_execute=True,
        )
        self.assertEqual(
            analysis.masked_pre_sm,
            frozenset({"pre-sm-80", "pre-sm-90", "pre-sm-90a"}),
        )

    def test_runtime_gpu_older_than_compile_targets_adds_runtime_pre_sm(self) -> None:
        analysis = analyze_arch_features(
            parse_compute_archs("80;90"),
            runtime_archs=[75],
            will_execute=True,
        )
        self.assertEqual(
            analysis.compile_pre_sm,
            frozenset({"pre-sm-90", "pre-sm-90a"}),
        )
        self.assertEqual(
            analysis.runtime_only_pre_sm,
            frozenset({"pre-sm-80"}),
        )
        self.assertEqual(
            analysis.effective_pre_sm,
            frozenset({"pre-sm-80", "pre-sm-90", "pre-sm-90a"}),
        )
        self.assertEqual(analysis.masked_pre_sm, frozenset())
        self.assertFalse(analysis.has_compatible_target)

    def test_compile_only_mode_ignores_runtime_gating(self) -> None:
        analysis = analyze_arch_features(
            parse_compute_archs("80;90"),
            runtime_archs=[75],
            will_execute=False,
        )
        self.assertEqual(analysis.effective_pre_sm, analysis.compile_pre_sm)
        self.assertEqual(analysis.runtime_only_pre_sm, frozenset())

    def test_heterogeneous_multi_gpu_uses_lowest_runtime_sm(self) -> None:
        analysis_t4_h100 = analyze_arch_features(
            parse_compute_archs(ALL_MAJOR_CCCL),
            runtime_archs=[75, 90],
            will_execute=True,
        )
        self.assertEqual(analysis_t4_h100.min_runtime_sm, 75)
        self.assertEqual(analysis_t4_h100.masked_pre_sm, frozenset())

        analysis_a100_h100 = analyze_arch_features(
            parse_compute_archs(ALL_MAJOR_CCCL),
            runtime_archs=[80, 90],
            will_execute=True,
        )
        self.assertEqual(analysis_a100_h100.min_runtime_sm, 80)
        self.assertEqual(analysis_a100_h100.masked_pre_sm, frozenset({"pre-sm-80"}))

    def test_host_only_build_enables_all_pre_sm_features(self) -> None:
        all_pre_sm = frozenset(t.feature for t in PRE_SM_THRESHOLDS)
        self.assertEqual(compute_compile_pre_sm_features([]), all_pre_sm)
        self.assertEqual(compute_runtime_pre_sm_features([]), frozenset())
        analysis = analyze_arch_features([], runtime_archs=None, will_execute=True)
        self.assertEqual(analysis.effective_pre_sm, all_pre_sm)
        self.assertEqual(analysis.masked_pre_sm, frozenset())
        self.assertIsNone(analysis.has_compatible_target)


class TestDriverCapabilityDetection(unittest.TestCase):
    def test_single_and_multi_gpu_detection(self) -> None:
        notes: list[str] = []
        driver = FakeCudaDriver([(9, 0), (7, 5), (9, 0)])
        detected = detect_runtime_compute_capabilities(
            note_fn=notes.append,
            loader=lambda _name: driver,
        )
        self.assertEqual(detected, [75, 90])
        self.assertEqual(driver.init_calls, 1)
        self.assertTrue(any("Found 3 device(s)." in n for n in notes))

    def test_missing_driver_returns_none(self) -> None:
        notes: list[str] = []

        def missing(_name: str):
            raise OSError("not found")

        detected = detect_runtime_compute_capabilities(
            note_fn=notes.append,
            loader=missing,
        )
        self.assertIsNone(detected)
        self.assertTrue(any("not found" in n for n in notes))

    def test_driver_error_codes_and_zero_devices_return_none(self) -> None:
        for kwargs in (
            {"init_rc": 100},
            {"count_rc": 101},
            {"devices": []},
            {"devices": [(9, 0)], "get_rc": 102},
            {"devices": [(9, 0)], "cc_rc": 103},
        ):
            with self.subTest(kwargs=kwargs):
                driver = FakeCudaDriver(**kwargs)
                detected = detect_runtime_compute_capabilities(
                    loader=lambda _name, d=driver: d
                )
                self.assertIsNone(detected)


class TestConfigurationIntegration(unittest.TestCase):
    def test_replay_on_h100_with_all_major_warns_about_masked_features(self) -> None:
        cfg, lit_cfg = _make_configuration(
            compute_archs=ALL_MAJOR_CCCL,
            params={"runtime_compute_archs": "90"},
            test_executable_mode="replay",
        )
        cfg.configure_cuda_architectures()

        self.assertIn("pre-sm-80", cfg.config.available_features)
        self.assertIn("pre-sm-90", cfg.config.available_features)
        self.assertIn("runtime-sm-90", cfg.config.available_features)
        self.assertEqual(
            cfg.arch_analysis.masked_pre_sm,
            frozenset({"pre-sm-80", "pre-sm-90"}),
        )
        self.assertEqual(len(lit_cfg.warnings), 1)
        self.assertIn("pre-sm-80", lit_cfg.warnings[0])
        self.assertIn("pre-sm-90", lit_cfg.warnings[0])
        self.assertIn("-arch 90", lit_cfg.warnings[0])

    def test_replay_on_t4_with_all_major_has_no_masking_warning(self) -> None:
        cfg, lit_cfg = _make_configuration(
            compute_archs=ALL_MAJOR_CCCL,
            params={"runtime_compute_archs": "75"},
            test_executable_mode="replay",
        )
        cfg.configure_cuda_architectures()

        self.assertEqual(lit_cfg.warnings, [])
        self.assertIn("runtime-sm-75", cfg.config.available_features)
        self.assertIn("runtime-pre-sm-80", cfg.config.available_features)
        self.assertIn("runtime-pre-sm-90", cfg.config.available_features)

    def test_replay_on_h100_with_sm90_runs_sm80_and_sm90_without_warning(self) -> None:
        cfg, lit_cfg = _make_configuration(
            compute_archs="90",
            params={"runtime_compute_archs": "90"},
            test_executable_mode="replay",
        )
        cfg.configure_cuda_architectures()

        self.assertNotIn("pre-sm-80", cfg.config.available_features)
        self.assertNotIn("pre-sm-90", cfg.config.available_features)
        self.assertIn("runtime-sm-90", cfg.config.available_features)
        self.assertEqual(lit_cfg.warnings, [])

    def test_build_mode_and_noop_executor_do_not_probe_gpu(self) -> None:
        for mode, executor, no_exec in (
            ("build", LocalExecutor(), False),
            ("normal", NoopExecutor(), False),
            ("normal", LocalExecutor(), True),
        ):
            with self.subTest(
                mode=mode, executor=type(executor).__name__, no_exec=no_exec
            ):
                cfg, lit_cfg = _make_configuration(
                    compute_archs=ALL_MAJOR_CCCL,
                    test_executable_mode=mode,
                    executor=executor,
                    no_execute=no_exec,
                )
                with mock.patch.object(
                    lit_config_mod,
                    "detect_runtime_compute_capabilities",
                    side_effect=AssertionError("should not probe GPU"),
                ):
                    cfg.configure_cuda_architectures()
                self.assertEqual(lit_cfg.warnings, [])
                self.assertIn("pre-sm-90", cfg.config.available_features)

    def test_older_runtime_gpu_adds_pre_sm_feature_and_warns_incompatibility(
        self,
    ) -> None:
        cfg, lit_cfg = _make_configuration(
            compute_archs="80;90",
            params={"runtime_compute_archs": "75"},
            test_executable_mode="normal",
        )
        cfg.configure_cuda_architectures()

        self.assertIn("pre-sm-80", cfg.config.available_features)
        self.assertIn("pre-sm-90", cfg.config.available_features)
        self.assertEqual(
            cfg.arch_analysis.runtime_only_pre_sm, frozenset({"pre-sm-80"})
        )
        self.assertTrue(
            any("None of the compile targets" in w for w in lit_cfg.warnings)
        )

    def test_strict_runtime_arch_coverage_escalates_masking_to_fatal(self) -> None:
        cfg, lit_cfg = _make_configuration(
            compute_archs=ALL_MAJOR_CCCL,
            params={
                "runtime_compute_archs": "90",
                "strict_runtime_arch_coverage": "true",
            },
            test_executable_mode="replay",
        )
        with self.assertRaises(RuntimeError):
            cfg.configure_cuda_architectures()
        self.assertEqual(len(lit_cfg.fatals), 1)
        self.assertIn("masking tests gated on", lit_cfg.fatals[0])

    def test_env_var_overrides_runtime_compute_archs_param(self) -> None:
        cfg, lit_cfg = _make_configuration(
            compute_archs=ALL_MAJOR_CCCL,
            params={"runtime_compute_archs": "75"},
            test_executable_mode="replay",
        )
        with mock.patch.dict(os.environ, {"LIBCUDACXX_RUNTIME_COMPUTE_ARCHS": "90"}):
            cfg.configure_cuda_architectures()
        self.assertEqual(cfg.arch_analysis.runtime_archs, (90,))
        self.assertTrue(any("overriding explicit" in w for w in lit_cfg.warnings))

    def test_native_compute_archs_probes_once_and_fails_cleanly_without_gpu(
        self,
    ) -> None:
        cfg_ok, lit_cfg_ok = _make_configuration(compute_archs="native")
        with mock.patch.object(
            lit_config_mod,
            "detect_runtime_compute_capabilities",
            return_value=[90],
        ) as detect_mock:
            cfg_ok.configure_cuda_architectures()
        self.assertEqual(detect_mock.call_count, 1)
        self.assertEqual(
            cfg_ok.cxx.compile_flags,
            ["-gencode=arch=compute_90,code=sm_90"],
        )
        self.assertNotIn("pre-sm-90", cfg_ok.config.available_features)
        self.assertEqual(lit_cfg_ok.warnings, [])

        cfg_fail, lit_cfg_fail = _make_configuration(compute_archs="native")
        with (
            mock.patch.object(
                lit_config_mod,
                "detect_runtime_compute_capabilities",
                return_value=None,
            ),
            self.assertRaises(RuntimeError),
        ):
            cfg_fail.configure_cuda_architectures()
        self.assertTrue(any("no CUDA device" in f for f in lit_cfg_fail.fatals))

    def test_host_only_compiler_skips_gpu_probe(self) -> None:
        cfg, lit_cfg = _make_configuration(
            compute_archs=None,
            compiler_type="gcc",
        )
        with mock.patch.object(
            lit_config_mod,
            "detect_runtime_compute_capabilities",
            side_effect=AssertionError("host compiler must not probe GPU"),
        ):
            cfg.configure_cuda_architectures()
        self.assertEqual(lit_cfg.warnings, [])
        self.assertIn("pre-sm-60", cfg.config.available_features)
        self.assertIn("pre-sm-90", cfg.config.available_features)


if __name__ == "__main__":
    unittest.main()
