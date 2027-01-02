# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check runtime readiness, target selection and cache fingerprinting on CPU."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest

import cuda.coop.cutlass as coop
from cuda.coop.cutlass import _environment
from cuda.coop.cutlass._headers import (
    CoopIncludePaths,
    HeaderResolutionError,
    _identity,
)
from cuda.coop.cutlass._headers._toolkit import ToolkitCompilerLibraries

pytestmark = [pytest.mark.unit, pytest.mark.backend_cutlass]

_ALL_NVRTC_ARCHS = (75, 80, 86, 87, 88, 89, 90, 100, 103, 107, 110, 120, 121)


class _FakeDriver:
    """Simulate CUDA Driver API queries without touching a GPU or libcuda."""

    class CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_NO_DEVICE = 100

    class CUdevice_attribute:
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76

    def __init__(
        self,
        devices: tuple[tuple[int, int], ...] = ((12, 0),),
        *,
        active_device: int | None = None,
        init_error: int = 0,
    ) -> None:
        self.devices = devices
        self.active_device = active_device
        self.init_error = init_error
        self.init_calls = 0
        self.version = 13000
        self.version_calls = 0
        self.ctx_created = False
        self.attribute_calls = 0

    def cuInit(self, flags: int) -> tuple[int]:
        del flags
        self.init_calls += 1
        return (self.init_error,)

    def cuGetErrorName(self, code: int) -> tuple[int, bytes]:
        names = {100: b"CUDA_ERROR_NO_DEVICE"}
        return (0, names.get(code, f"ERR_{code}".encode("ascii")))

    def cuDriverGetVersion(self) -> tuple[int, int]:
        self.version_calls += 1
        return (0, self.version)

    def cuDeviceGetCount(self) -> tuple[int, int]:
        return (0, len(self.devices))

    def cuCtxGetCurrent(self) -> tuple[int, int]:
        return (0, 0 if self.active_device is None else 0x1234)

    def cuCtxGetDevice(self) -> tuple[int, int]:
        assert self.active_device is not None
        return (0, self.active_device)

    def cuDeviceGet(self, ordinal: int) -> tuple[int, int]:
        return (0, ordinal)

    def cuDeviceGetAttribute(self, attr: int, dev: int) -> tuple[int, int]:
        self.attribute_calls += 1
        major, minor = self.devices[dev]
        attrs = self.CUdevice_attribute
        if attr == attrs.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:
            return (0, major)
        return (0, minor)


@pytest.fixture
def env_stub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Stub driver, headers and compiler libraries for isolated host checks."""

    _environment._clear_environment_caches()
    monkeypatch.delenv("CUTE_DSL_ARCH", raising=False)
    for name in (
        "CUDA_COOP_CUTLASS_CCCL_ROOT",
        "CUDA_PATH",
        "CUDA_HOME",
        "CUDA_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)

    cccl_dir = tmp_path / "cccl"
    cuda_dir = tmp_path / "cuda" / "include"
    cccl_dir.mkdir()
    cuda_dir.mkdir(parents=True)
    (cuda_dir / "cuda_runtime.h").write_text("// stub\n", encoding="utf-8")

    driver = _FakeDriver()
    dsl = SimpleNamespace(
        envar=SimpleNamespace(_arch=None),
        compile_options=SimpleNamespace(options={}),
    )
    dsl_cls = type("StubCuTeDSL", (), {})
    runtime = SimpleNamespace(
        dsl_type=dsl_cls,
        compiler=SimpleNamespace(GPUArch=object()),
    )

    state = SimpleNamespace(
        driver=driver,
        dsl=dsl,
        runtime=runtime,
        dsl_version="4.9.0",
        dsl_cuda_version=(13, 4),
        nvrtc_version=(13, 4),
        supported_archs=_ALL_NVRTC_ARCHS,
        toolchain_calls=0,
        paths=CoopIncludePaths(
            cccl=(cccl_dir,),
            cuda=(cuda_dir,),
            origin="stub wheel header bundle",
        ),
        libraries=ToolkitCompilerLibraries(
            toolkit_root=str(tmp_path / "cuda"),
            nvrtc_path=str(tmp_path / "cuda" / "lib" / "libnvrtc.so.13"),
            nvrtc_builtins_path=str(
                tmp_path / "cuda" / "lib" / "libnvrtc-builtins.so.13.4"
            ),
            nvjitlink_path=str(
                tmp_path / "cuda" / "lib" / "libnvJitLink.so.13"
            ),
            toolkit_version=(13, 4),
            nvrtc_version=(13, 4),
            nvjitlink_version=(13, 5),
        ),
    )

    monkeypatch.setattr(_environment, "_load_cuda_driver", lambda: state.driver)
    monkeypatch.setattr(
        _environment._runtime,
        "validate_cutlass_runtime",
        lambda: state.runtime,
    )
    monkeypatch.setattr(
        _environment,
        "_existing_cute_dsl",
        lambda dsl_type: state.dsl,
    )
    monkeypatch.setattr(
        _environment,
        "_query_dsl_versions",
        lambda: (state.dsl_version, state.dsl_cuda_version),
    )

    def resolve_toolchain(dsl_cuda_version, *, required_headers):
        state.toolchain_calls += 1
        if state.nvrtc_version[0] != 13 or state.nvrtc_version[1] < 1:
            raise RuntimeError(
                "cuda.coop.cutlass requires CUDA 13.1 or newer NVRTC, found "
                f"{state.nvrtc_version[0]}.{state.nvrtc_version[1]}"
            )
        if (
            dsl_cuda_version[0] != state.nvrtc_version[0]
            or dsl_cuda_version[1] < state.nvrtc_version[1]
        ):
            raise RuntimeError(
                f"NVRTC {state.nvrtc_version[0]}.{state.nvrtc_version[1]} is "
                "newer than the CuTe DSL device linker "
                f"{dsl_cuda_version[0]}.{dsl_cuda_version[1]}"
            )
        return (
            state.paths,
            state.libraries,
            state.nvrtc_version,
            state.supported_archs,
        )

    monkeypatch.setattr(
        _environment, "_resolve_toolchain_libraries", resolve_toolchain
    )
    yield state
    _environment._clear_environment_caches()


@pytest.mark.parametrize("bad_device", [True, False, "0", "cuda:0", 1.5, ()])
@pytest.mark.parametrize(
    "helper",
    [coop.is_available, coop.availability_reason, coop.resolve_target_arch],
)
def test_helpers_reject_non_integer_device(bad_device, helper):
    with pytest.raises(TypeError, match="device must be an int or None"):
        helper(bad_device)


@pytest.mark.parametrize("bad_device", [-1, -4])
@pytest.mark.parametrize(
    "helper",
    [coop.is_available, coop.availability_reason, coop.resolve_target_arch],
)
def test_helpers_reject_negative_device(bad_device, helper):
    with pytest.raises(ValueError, match="device must be non-negative"):
        helper(bad_device)


def test_probe_is_memoized_per_device_and_follows_active_context(env_stub):
    env_stub.driver = _FakeDriver(devices=((12, 0), (7, 5)))

    assert coop.is_available() is True
    assert coop.availability_reason() is None
    assert coop.resolve_target_arch() == "sm_120a"
    first_attr_calls = env_stub.driver.attribute_calls
    first_toolchain_calls = env_stub.toolchain_calls

    assert coop.is_available() is True
    assert coop.is_available(0) is True
    assert env_stub.driver.attribute_calls == first_attr_calls
    assert env_stub.toolchain_calls == first_toolchain_calls
    assert env_stub.driver.ctx_created is False
    assert env_stub.driver.version_calls == 1

    # Switching the active CUDA context makes device=None inspect device 1.
    env_stub.driver.active_device = 1
    assert coop.is_available() is False
    reason = coop.availability_reason()
    assert reason is not None
    assert "SM 7.5" in reason
    assert "8.0" in reason
    # Pre-SM80 rejection skips loading the NVRTC/nvJitLink toolchain again.
    assert env_stub.toolchain_calls == first_toolchain_calls

    with pytest.raises(RuntimeError, match="SM 7.5"):
        coop.resolve_target_arch(1)
    assert coop.is_available(2) is False
    assert "out of range" in (coop.availability_reason(2) or "")


@pytest.mark.parametrize(
    "name",
    ["CUDA_COOP_CUTLASS_CCCL_ROOT", "CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"],
)
def test_relative_root_follows_working_directory(
    env_stub, monkeypatch, tmp_path, name
):
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv(name, ".")
    monkeypatch.chdir(tmp_path)
    assert coop.is_available(0)
    assert coop.resolve_target_arch(0) == "sm_120a"
    assert env_stub.toolchain_calls == 2

    monkeypatch.chdir(other)
    assert coop.is_available(0)
    assert coop.resolve_target_arch(0) == "sm_120a"
    assert env_stub.toolchain_calls == 4

    # Spelling the same configured root absolutely keeps the cached result.
    monkeypatch.setenv(name, str(other))
    monkeypatch.chdir(tmp_path)
    assert coop.is_available(0)
    assert coop.resolve_target_arch(0) == "sm_120a"
    assert env_stub.toolchain_calls == 4


def test_unused_toolkit_root_does_not_block_probe(env_stub, monkeypatch):
    # Pathfinder can find CUDA headers without consulting this fallback.
    monkeypatch.setenv("CUDA_ROOT", "~cuda-coop-missing-user/toolkit")
    assert coop.is_available(0)
    assert coop.resolve_target_arch(0) == "sm_120a"


@pytest.mark.parametrize("missing", ["nv/target", "cuda_runtime_api.h"])
def test_header_resolution_failure_retries_after_repair(
    env_stub, monkeypatch, missing
):
    root = env_stub.paths.cccl[0]
    monkeypatch.setenv("CUDA_COOP_CUTLASS_CCCL_ROOT", str(root))
    header = (
        root if missing == "nv/target" else env_stub.paths.cuda[0]
    ) / missing
    resolve = _environment._resolve_toolchain_libraries

    def check_headers(dsl_cuda_version, *, required_headers):
        if not header.is_file():
            if missing == "nv/target":
                raise HeaderResolutionError("missing nv/target")
            # Exercise the real toolkit preflight before any library load.
            _environment.preload_toolkit_compiler_libraries(env_stub.paths.cuda)
        return resolve(dsl_cuda_version, required_headers=required_headers)

    monkeypatch.setattr(
        _environment, "_resolve_toolchain_libraries", check_headers
    )
    assert not coop.is_available()
    assert missing in coop.availability_reason(0)
    with pytest.raises(RuntimeError, match=re.escape(missing)):
        coop.resolve_target_arch(0)
    assert env_stub.toolchain_calls == 0

    header.parent.mkdir(exist_ok=True)
    header.touch()
    assert coop.is_available(0)
    assert coop.availability_reason() is None
    assert coop.resolve_target_arch() == "sm_120a"
    assert coop.resolve_target_arch(0) == "sm_120a"
    # The successful readiness and target checks each run once.
    assert env_stub.toolchain_calls == 2
    assert env_stub.driver.init_calls == 1


def test_transient_arch_import_failure_is_retried(env_stub, monkeypatch):
    def fail_import():
        raise ImportError("CuTe Arch unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(_environment, "_load_cute_arch_enum", fail_import)
        assert coop.availability_reason() == "CuTe Arch unavailable"

    assert coop.is_available(0)
    assert coop.availability_reason() is None
    assert env_stub.toolchain_calls == 2


def test_no_gpu_skips_toolchain_load_and_memoizes_driver_failure(env_stub):
    env_stub.driver = _FakeDriver(
        devices=(),
        init_error=_FakeDriver.CUresult.CUDA_ERROR_NO_DEVICE,
    )
    assert coop.is_available() is False
    assert coop.is_available() is False
    assert env_stub.driver.init_calls == 1
    assert env_stub.toolchain_calls == 0
    assert "CUDA_ERROR_NO_DEVICE" in (coop.availability_reason() or "")

    _environment._reset_caches_after_fork()
    assert coop.is_available() is False
    assert env_stub.driver.init_calls == 2


def test_old_driver_rejects_cuda_13_dsl_before_device_queries(env_stub):
    env_stub.driver.version = 12080

    assert not coop.is_available(0)
    reason = coop.availability_reason()
    assert reason is not None
    assert "CUDA driver" in reason
    assert "12.8" in reason
    assert "CUDA 13" in reason
    with pytest.raises(RuntimeError, match="CUDA driver"):
        coop.resolve_target_arch(0)
    assert env_stub.driver.version_calls == 1
    assert env_stub.driver.attribute_calls == 0
    assert env_stub.toolchain_calls == 0


def test_driver_version_query_error_reports_unavailable(env_stub, monkeypatch):
    monkeypatch.setattr(env_stub.driver, "cuDriverGetVersion", lambda: (1, 0))
    assert not coop.is_available()
    reason = coop.availability_reason()
    assert reason is not None
    assert "driver version query failed (ERR_1)" in reason
    assert env_stub.toolchain_calls == 0


@pytest.mark.parametrize(
    "entry_point",
    [
        "cuInit",
        "cuDriverGetVersion",
        "cuDeviceGetCount",
        "cuCtxGetCurrent",
        "cuCtxGetDevice",
        "cuDeviceGet",
        "cuDeviceGetAttribute",
    ],
)
def test_driver_loader_error_reports_unavailable(
    env_stub, monkeypatch, entry_point
):
    env_stub.driver = _FakeDriver(active_device=0)
    calls = 0

    def missing_driver(*args):
        nonlocal calls
        calls += 1
        raise RuntimeError("cannot load libcuda.so.1")

    monkeypatch.setattr(env_stub.driver, entry_point, missing_driver)
    assert coop.is_available() is False
    assert "cannot load libcuda.so.1" in coop.availability_reason()
    with pytest.raises(RuntimeError, match="cannot load libcuda"):
        coop.resolve_target_arch()
    assert env_stub.toolchain_calls == 0
    if entry_point in {"cuInit", "cuDriverGetVersion", "cuDeviceGetCount"}:
        assert calls == 1


def test_secondary_gpu_requires_cute_runtime_device_capability(
    env_stub, monkeypatch
):
    driver = _FakeDriver(devices=((12, 0), (12, 0)), active_device=1)
    env_stub.driver = driver
    get_device = driver.cuDeviceGet

    def fail_device_zero(ordinal):
        if ordinal == 0:
            raise RuntimeError("cannot query device zero")
        return get_device(ordinal)

    monkeypatch.setattr(driver, "cuDeviceGet", fail_device_zero)
    assert coop.is_available() is False
    assert "cannot query device zero" in coop.availability_reason(1)
    # Resolving the requested target alone does not need CuTe's default.
    assert coop.resolve_target_arch(1) == "sm_120a"


def test_failed_context_query_does_not_default_to_device_zero(
    env_stub, monkeypatch
):
    monkeypatch.setattr(env_stub.driver, "cuCtxGetCurrent", lambda: (101, None))
    assert coop.is_available() is False
    assert "ERR_101" in coop.availability_reason()
    assert coop.is_available(0) is True


@pytest.mark.parametrize(
    ("capability", "supported", "expected"),
    [
        ((8, 0), _ALL_NVRTC_ARCHS, "sm_80"),
        ((8, 6), _ALL_NVRTC_ARCHS, "sm_86"),
        ((8, 9), (80, 86, 87), "sm_87"),
        ((8, 9), _ALL_NVRTC_ARCHS, "sm_89"),
        ((9, 0), _ALL_NVRTC_ARCHS, "sm_90a"),
        ((10, 0), _ALL_NVRTC_ARCHS, "sm_100a"),
        ((10, 3), _ALL_NVRTC_ARCHS, "sm_103a"),
        ((10, 7), _ALL_NVRTC_ARCHS, "sm_107a"),
        ((10, 7), (80, 90, 100, 103, 120), "sm_103f"),
        ((10, 7), (80, 90, 100, 120), "sm_100f"),
        ((12, 0), _ALL_NVRTC_ARCHS, "sm_120a"),
        ((12, 1), (80, 90, 100, 120), "sm_120f"),
        ((12, 1), _ALL_NVRTC_ARCHS, "sm_121a"),
    ],
)
def test_resolve_target_arch_normalizes_native_and_family_fallbacks(
    env_stub, capability, supported, expected
):
    _environment._clear_environment_caches()
    env_stub.driver = _FakeDriver(devices=(capability,))
    env_stub.supported_archs = supported
    assert coop.resolve_target_arch() == expected
    assert coop.is_available() is True
    assert coop.availability_reason() is None


@pytest.mark.parametrize(
    ("capability", "native_arch", "fallback_arch"),
    [
        ((8, 8), "sm_88", "sm_87"),
        ((10, 9), "sm_109a", "sm_107f"),
    ],
)
def test_unknown_future_minor_requires_pre_import_cute_dsl_arch_for_jit(
    env_stub, monkeypatch, capability, native_arch, fallback_arch
):
    env_stub.driver = _FakeDriver(devices=(capability,))
    env_stub.supported_archs = _ALL_NVRTC_ARCHS

    # resolve_target_arch still reports the highest compatible family target.
    assert coop.resolve_target_arch() == fallback_arch
    assert coop.is_available() is False
    reason = coop.availability_reason() or ""
    assert native_arch in reason
    assert f"CUTE_DSL_ARCH={fallback_arch}" in reason
    # The readiness diagnostic reuses the incompatible target decision.
    assert env_stub.toolchain_calls == 2

    # Once CuTeDSL has captured CUTE_DSL_ARCH at startup, JIT is ready.
    monkeypatch.setenv("CUTE_DSL_ARCH", fallback_arch)
    env_stub.dsl.envar._arch = fallback_arch
    _environment._clear_environment_caches()
    assert coop.resolve_target_arch() == fallback_arch
    assert coop.is_available() is True
    assert coop.availability_reason() is None


@pytest.mark.parametrize("startup_arch", [None, "sm_100f"])
def test_target_after_cute_cleanup_before_coop_import(startup_arch):
    # CuTe stores the detected arch in the same field as an explicit one.
    script = dedent(
        """
        import os
        from unittest.mock import patch
        from cutlass.base_dsl import env_manager
        from cutlass.cutlass_dsl import CuTeDSL

        dsl = CuTeDSL()
        with patch.object(
            env_manager, "detect_gpu_arch", return_value="sm_107a"
        ):
            dsl._is_supported_arch()
        dsl.post_compilation_cleanup()
        startup = os.environ.pop("CUTE_DSL_ARCH", None)
        assert dsl.envar._arch == (startup or "sm_107a")

        import cuda.coop.cutlass as coop
        from cuda.coop.cutlass import _environment as env

        env._resolve_active_device_ordinal = lambda device: (0, "")
        env._query_device_capability_for_ordinal = lambda ordinal: ((10, 7), "")
        env._resolve_toolchain_libraries = lambda *args, **kwargs: (
            None, None, (13, 4), (100, 103)
        )
        assert coop.resolve_target_arch() == (startup or "sm_103f")
        """
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("CUTE_DSL_ARCH", None)
    if startup_arch:
        env["CUTE_DSL_ARCH"] = startup_arch
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(coop.__file__).parents[3],
        env=env,
        check=True,
    )


def test_explicit_cute_dsl_arch_validates_compatibility(env_stub, monkeypatch):
    env_stub.driver = _FakeDriver(devices=((10, 7),))
    env_stub.supported_archs = (80, 90, 100, 103, 120)

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_100f")
    env_stub.dsl.envar._arch = "sm_100f"
    assert coop.resolve_target_arch() == "sm_100f"
    assert coop.is_available() is True

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_80")
    env_stub.dsl.envar._arch = "sm_80"
    _environment._clear_environment_caches()
    assert coop.is_available() is False
    assert "cannot execute on CUDA device 0 (SM 10.7)" in (
        coop.availability_reason() or ""
    )
    with pytest.raises(RuntimeError, match="cannot execute on CUDA device 0"):
        coop.resolve_target_arch()

    monkeypatch.setenv("CUTE_DSL_ARCH", "100f")
    env_stub.dsl.envar._arch = "100f"
    _environment._clear_environment_caches()
    assert coop.is_available() is False
    assert "not recognized by CuTe DSL" in (coop.availability_reason() or "")


def test_toolchain_version_and_linker_mismatch_diagnostics(
    env_stub, monkeypatch
):
    env_stub.nvrtc_version = (13, 5)
    env_stub.dsl_cuda_version = (13, 4)
    assert coop.is_available() is False
    assert "NVRTC 13.5 is newer than the CuTe DSL device linker 13.4" in (
        coop.availability_reason() or ""
    )
    assert env_stub.toolchain_calls == 2

    _environment._clear_environment_caches()
    monkeypatch.setattr(
        _environment,
        "_query_dsl_versions",
        lambda: (_ for _ in ()).throw(
            RuntimeError(
                "CuTe DSL loaded its CUDA 12.9 runtime; "
                "cuda.coop.cutlass requires CUDA 13"
            )
        ),
    )
    assert coop.is_available() is False
    assert "CUDA 12.9" in (coop.availability_reason() or "")


@pytest.mark.parametrize(
    "version", ["4.8.0", "4.9.0.dev1", "4.10rc1", "4.10.0"]
)
def test_query_dsl_versions_rejects_unsupported_dsl(monkeypatch, version):
    monkeypatch.setattr(
        _environment.importlib.metadata, "version", lambda name: version
    )
    message = f"nvidia-cutlass-dsl>=4.9.0,<4.10, found {version}"
    with pytest.raises(RuntimeError, match=re.escape(message)):
        _environment._query_dsl_versions()


@pytest.mark.parametrize("version", ["4.9.0", "4.9.1rc1", "4.9.1"])
def test_query_dsl_versions_accepts_supported_dsl(monkeypatch, version):
    monkeypatch.setattr(
        _environment.importlib.metadata, "version", lambda name: version
    )
    assert _environment._query_dsl_versions()[0] == version


def test_query_dsl_versions_rejects_cu12_runtime(monkeypatch):
    monkeypatch.setattr(
        _environment.importlib.metadata,
        "version",
        lambda name: "4.9.0",
    )
    fake_cutlass = SimpleNamespace(
        CUDA_VERSION=SimpleNamespace(major=12, minor=9)
    )
    real_import = _environment.importlib.import_module
    monkeypatch.setattr(
        _environment.importlib,
        "import_module",
        lambda name: fake_cutlass if name == "cutlass" else real_import(name),
    )
    with pytest.raises(RuntimeError, match="CUDA 12.9 runtime"):
        _environment._query_dsl_versions()


def test_cache_fingerprint_wraps_runtime_dependency_error(monkeypatch):
    error = _environment._runtime.CutlassRuntimeDependencyError(
        "backend-runtime-missing", "CuTe runtime unavailable"
    )

    def fail_import():
        raise error

    monkeypatch.setattr(
        _environment._runtime, "validate_cutlass_runtime", fail_import
    )
    with pytest.raises(RuntimeError, match=str(error)) as exc:
        coop.cache_fingerprint()
    assert exc.value.__cause__ is error


def test_cache_fingerprint_is_deterministic_sensitive_and_path_independent(
    env_stub, monkeypatch, tmp_path
):
    # Fingerprint works even when no GPU is present.
    env_stub.driver = _FakeDriver(
        devices=(),
        init_error=_FakeDriver.CUresult.CUDA_ERROR_NO_DEVICE,
    )
    monkeypatch.setattr(
        _environment.importlib.metadata,
        "version",
        lambda name: "0.2.0" if name == "cuda-coop-cutlass" else "4.9.0",
    )
    # This checkout can use Git tree IDs for the compiler's local cache.
    source = env_stub.paths.cccl[0]
    (source / ".git").mkdir()
    (source / "version.cuh").write_bytes(b"v1")
    monkeypatch.setattr(
        _identity,
        "_git_include_root_identities",
        lambda repo, roots: {source: "a" * 64},
    )
    assert (
        _identity.include_dirs_identity([str(source)]).roots[0].method
        == "git-tree"
    )
    base = coop.cache_fingerprint()
    assert re.fullmatch(r"[0-9a-f]{64}", base)
    assert coop.cache_fingerprint() == base

    # Relocating include directories with identical contents preserves digest.
    relocated_cccl = tmp_path / "other_mount" / "cccl"
    relocated_cuda = tmp_path / "other_mount" / "cuda" / "include"
    shutil.copytree(
        source, relocated_cccl, ignore=shutil.ignore_patterns(".git")
    )
    relocated_cuda.mkdir(parents=True)
    shutil.copy2(
        env_stub.paths.cuda[0] / "cuda_runtime.h",
        relocated_cuda / "cuda_runtime.h",
    )
    env_stub.paths = CoopIncludePaths(
        cccl=(relocated_cccl,),
        cuda=(relocated_cuda,),
        origin="relocated wheel header bundle",
    )
    assert coop.cache_fingerprint() == base

    # Changing any covered version or content digest produces a new SHA-256.
    seen = {base}
    mutations = [
        lambda: monkeypatch.setattr(
            _environment.importlib.metadata,
            "version",
            lambda name: "0.2.1" if name == "cuda-coop-cutlass" else "4.9.0",
        ),
        lambda: (relocated_cccl / "version.cuh").write_bytes(b"v2"),
        lambda: setattr(env_stub, "dsl_version", "4.9.1"),
        lambda: setattr(env_stub, "dsl_cuda_version", (13, 5)),
        lambda: setattr(env_stub, "nvrtc_version", (13, 3)),
        lambda: setattr(
            env_stub,
            "libraries",
            replace(env_stub.libraries, nvjitlink_version=(13, 4)),
        ),
        lambda: monkeypatch.setattr(
            _environment, "_package_python_digest", lambda: "e" * 64
        ),
    ]
    for mutate in mutations:
        mutate()
        updated = coop.cache_fingerprint()
        assert re.fullmatch(r"[0-9a-f]{64}", updated)
        assert updated not in seen
        seen.add(updated)


def test_cache_fingerprint_tracks_same_version_cuda_header_edits(env_stub):
    header = env_stub.paths.cuda[0] / "crt" / "host_config.h"
    header.parent.mkdir()
    header.write_bytes(b"before")
    original_stat = header.stat()
    before = coop.cache_fingerprint()

    # Keep the toolkit version, path, file size and timestamps unchanged.
    header.write_bytes(b"after!")
    os.utime(header, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    assert coop.cache_fingerprint() != before

    header.write_bytes(b"before")
    assert coop.cache_fingerprint() == before


def test_probe_headers_cover_renderer_includes_and_registered_headers():
    # Importing lowerings changes the compiler registry for the whole process.
    script = dedent(
        r"""
        import importlib
        import pkgutil
        import re
        from cuda.coop.cutlass import _environment, _lowering
        from cuda.coop.cutlass._compiler import _rendering

        modules = pkgutil.walk_packages(
            _lowering.__path__, _lowering.__name__ + "."
        )
        for module in modules:
            importlib.import_module(module.name)
        required = set(_rendering.registered_bundle_headers().values())
        assert "cub/block/block_scan.cuh" in required
        # Renderer preambles can include headers outside their lookup maps.
        include = re.compile(r"#\s*include\s*<((?:cub|cuda|nv|thrust)/[^>]+)>")
        for renderer in _rendering._BUNDLE_RENDERERS.values():
            for line in renderer.include_lines:
                required.update(include.findall(line))
        assert set(_environment._BASE_HEADERS) == {
            "cub/version.cuh", "thrust/version.h",
            "cuda/std/cstdint", "nv/target",
        }
        required.update(_environment._BASE_HEADERS)
        diff = required.symmetric_difference(_environment._PROBE_HEADERS)
        assert not diff, diff
        """
    )
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(coop.__file__).parents[3],
        check=True,
    )


@pytest.mark.parametrize("missing", ["cub/block/block_scan.cuh", "nv/target"])
def test_missing_header_prevents_readiness(monkeypatch, tmp_path, missing):
    for header in _environment._PROBE_HEADERS:
        if header != missing:
            path = tmp_path / header
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    monkeypatch.setenv("CUDA_COOP_CUTLASS_CCCL_ROOT", str(tmp_path))
    monkeypatch.setattr(_environment, "_load_cuda_driver", _FakeDriver)
    monkeypatch.setattr(_environment, "_DRIVER_COUNT_CACHE", {})

    assert not coop.is_available()
    assert missing in coop.availability_reason(0)
    if missing == "nv/target":
        with pytest.raises(RuntimeError, match=re.escape(missing)):
            coop.resolve_target_arch(0)
        with pytest.raises(HeaderResolutionError, match=re.escape(missing)):
            coop.cache_fingerprint()


def test_invalid_cccl_root_reports_unavailable_and_fails_fingerprint(
    monkeypatch, tmp_path
):
    bad_root = tmp_path / "not-a-cccl-bundle"
    bad_root.mkdir()
    monkeypatch.setenv("CUDA_COOP_CUTLASS_CCCL_ROOT", str(bad_root))
    _environment._clear_environment_caches()

    with pytest.raises(HeaderResolutionError):
        coop.cache_fingerprint()
