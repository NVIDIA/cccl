# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check GPU and compiler readiness, select a target, and hash cache inputs.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Function
     - Returns
   * - :func:`~cuda.coop.cutlass.is_available`
     - ``True`` when the runtime, headers, compiler libraries and ``device``
       pass the readiness checks.
   * - :func:`~cuda.coop.cutlass.availability_reason`
     - ``None`` when :func:`~cuda.coop.cutlass.is_available` is ``True``, or a
       message naming the failed requirement.
   * - :func:`~cuda.coop.cutlass.resolve_target_arch`
     - The highest target architecture token supported by ``device``, NVRTC
       and CuTe.
   * - :func:`~cuda.coop.cutlass.cache_fingerprint`
     - A SHA-256 digest of the package, CCCL and CUDA Toolkit headers,
       and the active compiler versions.

`Full example and test on GitHub
<https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/tests/runtime/test_environment.py>`__

.. literalinclude::
    ../../../python/cuda_coop_cutlass/tests/runtime/test_environment.py
    :language: python
    :start-after: # cutlass-environment-example-begin
    :end-before: # cutlass-environment-example-end
    :dedent: 4

Call these functions from ordinary Python code, outside any kernel or
``@cute.jit`` function. None of them allocates GPU memory or creates a CUDA
context.

All four helpers require a CCCL tree with ``cub/version.cuh``,
``thrust/version.h``, ``cuda/std/cstdint`` and ``nv/target``. Only the readiness
checks require the headers for every cooperative primitive. For example,
a missing TopK header makes :func:`~cuda.coop.cutlass.is_available` return
``False``. You can still select a target and fingerprint the partial tree.

Readiness and target checks reuse successful results for the same device
and configuration. The cache key resolves relative CCCL and CUDA Toolkit
paths from the current working directory. Keep the selected headers in
place while using cached results. The process also caches driver
initialization failures and incompatible targets.

If header validation, compiler setup or loading CuTe's architecture
definitions fails, the next call retries setup. Each retry can read
files and look up libraries again.

Select the CUDA Toolkit before calling any helper. Loading the first
compiler library binds the process to that toolkit, even if a later check
fails. Start a new process to switch toolkits.
"""

# Implementation notes.
#
# Keep cutlass and cuda.bindings out of module-scope imports so package import
# reaches validate_cutlass_runtime() first and reports structured missing-DSL
# diagnostics.
#
# Device queries go straight through cuda.bindings.driver so probing an
# unavailable or secondary GPU never creates a primary context or allocates
# device memory.
#
# CuTe DSL captures CUTE_DSL_ARCH when CuTeDSL is first constructed and
# detects device 0 lazily on the first read of dsl.envar.arch. Helpers here
# read dsl.envar._arch without triggering dsl.envar.arch, preserving lazy
# detection while still checking CuTe's _runtime_can_run_compiled contract.
#
# Memoized results are keyed on the resolved device ordinal and relevant
# environment settings, and are cleared in child processes after os.fork.

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

from ._compiler import _runtime
from ._headers import resolve_include_paths
from ._headers._identity import include_dirs_identity
from ._headers._toolkit import (
    ToolkitCompilerLibraries,
    preload_toolkit_compiler_libraries,
    validate_nvrtc_version,
)

_CUTLASS_DSL_REQUIREMENT = ">=4.9.0,<4.10"
_CUTLASS_DSL_VERSIONS = SpecifierSet(_CUTLASS_DSL_REQUIREMENT)
_REQUIRED_CUDA_MAJOR = 13
_MIN_NVRTC_MINOR = 1
_MIN_DEVICE_CAPABILITY = (8, 0)
_SUFFIX_RANK = {"": 0, "f": 1, "a": 2}

_BASE_HEADERS = (
    "cub/version.cuh",
    "thrust/version.h",
    "cuda/std/cstdint",
    "nv/target",
)

# Lowerings register headers lazily. Check every direct CCCL include without
# importing lowerings and changing which headers later compilations require.
_PROBE_HEADERS = (
    *_BASE_HEADERS,
    "cub/block/block_adjacent_difference.cuh",
    "cub/block/block_discontinuity.cuh",
    "cub/block/block_exchange.cuh",
    "cub/block/block_histogram.cuh",
    "cub/block/block_load.cuh",
    "cub/block/block_merge_sort.cuh",
    "cub/block/block_radix_rank.cuh",
    "cub/block/block_radix_sort.cuh",
    "cub/block/block_reduce.cuh",
    "cub/block/block_run_length_decode.cuh",
    "cub/block/block_scan.cuh",
    "cub/block/block_shuffle.cuh",
    "cub/block/block_store.cuh",
    "cub/block/block_topk.cuh",
    "cub/thread/thread_reduce.cuh",
    "cub/util_type.cuh",
    "cub/warp/warp_exchange.cuh",
    "cub/warp/warp_load.cuh",
    "cub/warp/warp_merge_sort.cuh",
    "cub/warp/warp_reduce.cuh",
    "cub/warp/warp_reduce_batched.cuh",
    "cub/warp/warp_scan.cuh",
    "cub/warp/warp_store.cuh",
    "cuda/functional",
    "cuda/hierarchy",
    "cuda/std/__type_traits/conditional.h",
    "cuda/std/functional",
    "cuda/std/limits",
    "cuda/std/type_traits",
)

_CACHE_LOCK = threading.RLock()
_DRIVER_COUNT_CACHE: dict[str, tuple[int | None, str]] = {}
_TARGET_ARCH_CACHE: dict[tuple[Any, ...], tuple[str | None, str | None]] = {}


def _reset_caches_after_fork() -> None:
    """Drop inherited lock and CUDA driver probe state in a forked child."""

    global _CACHE_LOCK
    _CACHE_LOCK = threading.RLock()
    _DRIVER_COUNT_CACHE.clear()
    _TARGET_ARCH_CACHE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_caches_after_fork)


def _clear_environment_caches() -> None:
    """Clear memoized readiness and target-arch results."""

    with _CACHE_LOCK:
        _DRIVER_COUNT_CACHE.clear()
        _TARGET_ARCH_CACHE.clear()


def _require_outside_trace(function_name: str) -> None:
    if "cutlass" not in sys.modules:
        return
    try:
        from ._compiler import _state
    except ImportError:
        return
    if _state._active_trace_module_op() is not None:
        raise RuntimeError(
            f"{function_name} must be called outside an active CuTe trace"
        )


def _validate_device_arg(device: int | None) -> None:
    if device is None:
        return
    if isinstance(device, bool) or not isinstance(device, int):
        raise TypeError(
            f"device must be an int or None, got {type(device).__name__}"
        )
    if device < 0:
        raise ValueError(f"device must be non-negative, got {device}")


def _existing_cute_dsl(dsl_type: type) -> Any | None:
    """Return the existing CuTeDSL singleton without instantiating one."""

    instances = getattr(type(dsl_type), "_instances", None)
    if isinstance(instances, dict):
        return instances.get(dsl_type)
    return None


def _compile_option_gpu_arch(dsl: Any | None, compiler_mod: Any) -> str:
    """Read an explicit GPUArch compile option without touching envar.arch."""

    if dsl is None:
        return ""
    gpu_arch_cls = getattr(compiler_mod, "GPUArch", None)
    compile_options = getattr(dsl, "compile_options", None)
    options = getattr(compile_options, "options", None)
    if gpu_arch_cls is None or options is None:
        return ""
    option = None
    if hasattr(options, "get"):
        option = options.get(gpu_arch_cls)
    else:
        try:
            option = options[gpu_arch_cls]
        except (KeyError, TypeError):
            option = None
    value = getattr(option, "value", None)
    return "" if value is None else str(value).strip()


def _explicit_target_arch(dsl: Any | None, compiler_mod: Any) -> str:
    """Return an explicitly configured target from options or CUTE_DSL_ARCH."""

    option_arch = _compile_option_gpu_arch(dsl, compiler_mod)
    if option_arch:
        return option_arch
    env_arch = os.environ.get("CUTE_DSL_ARCH", "").strip()
    prefix = getattr(getattr(dsl, "envar", None), "prefix", None)
    if env_arch or not prefix:
        return env_arch

    # CuTe 4.9 caches the construction-time setting by both positional
    # arguments. envar._arch can also hold an automatically detected target,
    # even after compilation cleanup resets the architecture check.
    from cutlass.base_dsl.env_manager import get_str_env_var

    return (get_str_env_var(f"{prefix}_ARCH", None) or "").strip()


def _load_cute_arch_enum() -> Any:
    """Import CuTe's Arch enum without triggering its deprecation warning."""

    try:
        return importlib.import_module("cutlass.base_dsl.enums").Arch
    except (ImportError, AttributeError):
        return importlib.import_module("cutlass.base_dsl").Arch


def _query_dsl_versions() -> tuple[str, tuple[int, int]]:
    """Return the validated nvidia-cutlass-dsl version and CUDA flavor."""

    cutlass_mod = importlib.import_module("cutlass")
    raw_version: str | None = None
    try:
        raw_version = importlib.metadata.version("nvidia-cutlass-dsl")
    except importlib.metadata.PackageNotFoundError:
        attr_version = getattr(cutlass_mod, "__version__", None)
        if isinstance(attr_version, str) and attr_version:
            raw_version = attr_version
    if not raw_version:
        raise RuntimeError(
            "unable to determine installed nvidia-cutlass-dsl version"
        )
    try:
        parsed = Version(raw_version)
    except InvalidVersion as exc:
        raise RuntimeError(
            f"unparsable nvidia-cutlass-dsl version {raw_version!r}"
        ) from exc
    # Check the installed version independently of packaging's default
    # policy for selecting prereleases during dependency resolution.
    if not _CUTLASS_DSL_VERSIONS.contains(parsed, prereleases=True):
        raise RuntimeError(
            "cuda.coop.cutlass requires nvidia-cutlass-dsl"
            f"{_CUTLASS_DSL_REQUIREMENT}, found {raw_version}"
        )

    cuda_ver = getattr(cutlass_mod, "CUDA_VERSION", None)
    if cuda_ver is None:
        version_info = importlib.import_module("cutlass.base_dsl.version_info")
        cuda_ver = getattr(version_info, "CUDA_VERSION", None)
    major = getattr(cuda_ver, "major", None)
    minor = getattr(cuda_ver, "minor", None)
    if not isinstance(major, int) or not isinstance(minor, int):
        raise RuntimeError("unable to query CuTe DSL CUDA_VERSION")
    if major != _REQUIRED_CUDA_MAJOR:
        raise RuntimeError(
            f"CuTe DSL loaded its CUDA {major}.{minor} runtime; "
            "cuda.coop.cutlass requires CUDA 13 (nvidia-cutlass-dsl[cu13] "
            "with a CUDA 13 driver)"
        )
    return raw_version, (int(major), int(minor))


def _load_cuda_driver() -> Any:
    from cuda.bindings import driver

    return driver


def _driver_error_label(driver: Any, code: Any) -> str:
    try:
        err, name = driver.cuGetErrorName(code)
        if err == driver.CUresult.CUDA_SUCCESS and name:
            if isinstance(name, bytes):
                return name.decode("utf-8", errors="replace")
            return str(name)
    except Exception:
        pass
    return str(code)


def _query_driver_device_count() -> tuple[int | None, str]:
    """Initialize the CUDA driver once and memoize the visible device count."""

    visible_key = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    with _CACHE_LOCK:
        if visible_key in _DRIVER_COUNT_CACHE:
            return _DRIVER_COUNT_CACHE[visible_key]

    # The bindings can import successfully and load libcuda only on cuInit.
    try:
        outcome = _read_driver_device_count()
    except (ImportError, OSError, RuntimeError) as exc:
        outcome = (None, f"CUDA driver is unavailable: {exc}")
    with _CACHE_LOCK:
        _DRIVER_COUNT_CACHE[visible_key] = outcome
    return outcome


def _read_driver_device_count() -> tuple[int | None, str]:
    driver = _load_cuda_driver()
    (init_err,) = driver.cuInit(0)
    if init_err != driver.CUresult.CUDA_SUCCESS:
        label = _driver_error_label(driver, init_err)
        return None, f"CUDA driver initialization failed ({label})"

    # Check the loaded driver API, which includes any CUDA compatibility
    # package. CuTe's CUDA flavor alone does not establish driver support.
    version_err, version = driver.cuDriverGetVersion()
    if version_err != driver.CUresult.CUDA_SUCCESS:
        label = _driver_error_label(driver, version_err)
        return None, f"CUDA driver version query failed ({label})"

    major, minor_code = divmod(int(version), 1000)
    if major < _REQUIRED_CUDA_MAJOR:
        return None, (
            f"CUDA driver supports CUDA {major}.{minor_code // 10} "
            f"(CUDA {_REQUIRED_CUDA_MAJOR} or newer required)"
        )

    cnt_err, count = driver.cuDeviceGetCount()
    if cnt_err != driver.CUresult.CUDA_SUCCESS:
        label = _driver_error_label(driver, cnt_err)
        return None, f"CUDA device count query failed ({label})"

    device_count = int(count)
    if device_count <= 0:
        return None, "no CUDA devices are available"
    return device_count, ""


def _resolve_active_device_ordinal(
    device: int | None,
) -> tuple[int | None, str]:
    """Resolve None to the active context's ordinal or 0 without a context."""

    device_count, error = _query_driver_device_count()
    if device_count is None:
        return None, error

    if device is not None:
        ordinal = device
    else:
        ordinal = 0
        driver = _load_cuda_driver()
        ctx_err, ctx = driver.cuCtxGetCurrent()
        if ctx_err != driver.CUresult.CUDA_SUCCESS:
            label = _driver_error_label(driver, ctx_err)
            return None, f"active CUDA context query failed ({label})"
        if ctx is not None and int(ctx) != 0:
            dev_err, active_dev = driver.cuCtxGetDevice()
            if dev_err != driver.CUresult.CUDA_SUCCESS:
                label = _driver_error_label(driver, dev_err)
                return (
                    None,
                    f"active CUDA context device query failed ({label})",
                )
            ordinal = int(active_dev)

    if ordinal < 0 or ordinal >= device_count:
        noun = "device" if device_count == 1 else "devices"
        return (
            None,
            f"CUDA device {ordinal} is out of range "
            f"(detected {device_count} {noun})",
        )
    return ordinal, ""


def _query_device_capability_for_ordinal(
    ordinal: int,
) -> tuple[tuple[int, int] | None, str]:
    """Read (major, minor) for a validated device ordinal via Driver API."""

    try:
        return _read_driver_device_capability(ordinal)
    except (ImportError, OSError, RuntimeError) as exc:
        return None, f"CUDA device {ordinal} capability query failed: {exc}"


def _read_driver_device_capability(
    ordinal: int,
) -> tuple[tuple[int, int] | None, str]:
    driver = _load_cuda_driver()
    dev_err, cu_dev = driver.cuDeviceGet(ordinal)
    if dev_err != driver.CUresult.CUDA_SUCCESS:
        label = _driver_error_label(driver, dev_err)
        return None, f"cuDeviceGet({ordinal}) failed ({label})"

    maj_attr = (
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
    )
    min_attr = (
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
    )
    maj_err, major = driver.cuDeviceGetAttribute(maj_attr, cu_dev)
    if maj_err != driver.CUresult.CUDA_SUCCESS:
        label = _driver_error_label(driver, maj_err)
        return (
            None,
            f"compute capability query failed for CUDA device {ordinal} "
            f"({label})",
        )
    min_err, minor = driver.cuDeviceGetAttribute(min_attr, cu_dev)
    if min_err != driver.CUresult.CUDA_SUCCESS:
        label = _driver_error_label(driver, min_err)
        return (
            None,
            f"compute capability query failed for CUDA device {ordinal} "
            f"({label})",
        )
    return (int(major), int(minor)), ""


def _resolve_toolchain_libraries(
    dsl_cuda_version: tuple[int, int],
    *,
    required_headers: tuple[str, ...],
) -> tuple[Any, ToolkitCompilerLibraries, tuple[int, int], tuple[int, ...]]:
    """Resolve headers, preload NVRTC/nvJitLink and query supported archs."""

    from ._compiler import _nvrtc

    paths = resolve_include_paths(
        start=Path(__file__),
        configured_roots=(os.environ.get("CUDA_COOP_CUTLASS_CCCL_ROOT"),),
        required_headers=required_headers,
    )
    # Require a CUDA include root before preloading compiler libraries.
    paths.as_tuple()
    libraries = preload_toolkit_compiler_libraries(paths.cuda)
    nvrtc = _nvrtc._load_nvrtc()
    err, major, minor = nvrtc.nvrtcVersion()
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"NVRTC version query failed: {err}")
    nvrtc_version = (int(major), int(minor))
    validate_nvrtc_version(libraries, nvrtc_version)
    if (
        nvrtc_version[0] != _REQUIRED_CUDA_MAJOR
        or nvrtc_version[1] < _MIN_NVRTC_MINOR
    ):
        raise RuntimeError(
            "cuda.coop.cutlass requires CUDA 13.1 or newer NVRTC, found "
            f"{nvrtc_version[0]}.{nvrtc_version[1]}"
        )
    if sys.platform != "win32" and (
        dsl_cuda_version[0] != nvrtc_version[0]
        or dsl_cuda_version[1] < nvrtc_version[1]
    ):
        raise RuntimeError(
            f"NVRTC {nvrtc_version[0]}.{nvrtc_version[1]} is newer than "
            "the CuTe DSL device linker "
            f"{dsl_cuda_version[0]}.{dsl_cuda_version[1]}"
        )
    arch_err, raw_archs = nvrtc.nvrtcGetSupportedArchs()
    if arch_err != nvrtc.nvrtcResult.NVRTC_SUCCESS or not raw_archs:
        raise RuntimeError(f"NVRTC supported-arch query failed: {arch_err}")
    supported_archs = tuple(sorted({int(arch) for arch in raw_archs}))
    return paths, libraries, nvrtc_version, supported_archs


def _cute_supports_arch_member(
    arch_member: Any,
    arch_enum: Any,
    dsl_cuda_version: tuple[int, int],
) -> bool:
    if dsl_cuda_version <= (13, 3):
        rubin_archs = getattr(arch_enum, "RubinArchs", None)
        if callable(rubin_archs) and arch_member in rubin_archs():
            return False
    return True


def _nvrtc_supports_arch_member(
    arch_member: Any,
    supported_nums: frozenset[int],
) -> bool:
    if arch_member.major * 10 + arch_member.minor not in supported_nums:
        return False
    suffix = arch_member.suffix
    if suffix == "":
        return True
    if suffix == "a":
        return bool(arch_member.major >= 9)
    if suffix == "f":
        return bool(arch_member.major >= 10)
    return False


def _device_can_execute_arch_member(
    dev_major: int,
    dev_minor: int,
    arch_member: Any,
) -> bool:
    if arch_member.major != dev_major:
        return False
    if arch_member.suffix == "a":
        return bool(arch_member.minor == dev_minor)
    return bool(arch_member.minor <= dev_minor)


def _select_target_arch_member(
    *,
    ordinal: int,
    dev_major: int,
    dev_minor: int,
    explicit_arch: str,
    arch_enum: Any,
    dsl_cuda_version: tuple[int, int],
    nvrtc_version: tuple[int, int],
    supported_archs: tuple[int, ...],
) -> tuple[Any | None, str]:
    """Select the target Arch member for device, or explain why none fits."""

    supported_nums = frozenset(supported_archs)
    if explicit_arch:
        try:
            member = arch_enum.from_string(explicit_arch)
        except KeyError:
            return (
                None,
                f"configured target {explicit_arch!r} is not recognized by "
                "CuTe DSL",
            )
        if not _cute_supports_arch_member(member, arch_enum, dsl_cuda_version):
            return (
                None,
                f"configured target {explicit_arch!r} requires a newer "
                "CuTe DSL CUDA runtime than "
                f"{dsl_cuda_version[0]}.{dsl_cuda_version[1]}",
            )
        if not _nvrtc_supports_arch_member(member, supported_nums):
            return (
                None,
                f"configured target {explicit_arch!r} is not supported by "
                f"NVRTC {nvrtc_version[0]}.{nvrtc_version[1]}",
            )
        if not _device_can_execute_arch_member(dev_major, dev_minor, member):
            return (
                None,
                f"configured target {explicit_arch!r} cannot execute on "
                f"CUDA device {ordinal} (SM {dev_major}.{dev_minor})",
            )
        return member, ""

    candidates = [
        member
        for member in arch_enum
        if _cute_supports_arch_member(member, arch_enum, dsl_cuda_version)
        and _nvrtc_supports_arch_member(member, supported_nums)
        and _device_can_execute_arch_member(dev_major, dev_minor, member)
    ]
    if not candidates:
        return (
            None,
            f"no target architecture supported by NVRTC "
            f"{nvrtc_version[0]}.{nvrtc_version[1]} and CuTe DSL can execute "
            f"on CUDA device {ordinal} (SM {dev_major}.{dev_minor})",
        )
    best = max(
        candidates,
        key=lambda item: (item.minor, _SUFFIX_RANK.get(item.suffix, -1)),
    )
    return best, ""


def _effective_dsl_runtime_arch(
    dsl: Any | None,
    ordinal: int,
    dev_major: int,
    dev_minor: int,
) -> tuple[str | None, str]:
    """Predict the runtime target string CuTe checks before execution."""

    if dsl is not None:
        raw_arch = getattr(getattr(dsl, "envar", None), "_arch", None)
        if isinstance(raw_arch, str) and raw_arch.strip():
            return raw_arch.strip(), ""
    if ordinal == 0:
        d0_major, d0_minor = dev_major, dev_minor
    else:
        cap, error = _query_device_capability_for_ordinal(0)
        if cap is None:
            return None, error
        d0_major, d0_minor = cap
    suffix = "a" if d0_major >= 9 else ""
    return f"sm_{d0_major}{d0_minor}{suffix}", ""


def _dsl_can_execute_target(
    dsl: Any | None,
    arch_enum: Any,
    runtime_arch: str,
    target_name: str,
) -> bool:
    if dsl is not None and hasattr(dsl, "_runtime_can_run_compiled"):
        return bool(dsl._runtime_can_run_compiled(runtime_arch, target_name))
    if runtime_arch == target_name:
        return True
    try:
        return bool(
            arch_enum.from_string(runtime_arch).can_run_binary_built_for(
                arch_enum.from_string(target_name)
            )
        )
    except KeyError:
        return False


def _configured_root(name: str) -> str:
    """Identify the selected directory even when the setting is relative."""

    value = os.environ.get(name)
    if not value:
        return ""
    try:
        return str(Path(value).expanduser().resolve())
    except (OSError, RuntimeError):
        # Pathfinder can skip a toolkit fallback. Leave validation to header
        # discovery and keep this key distinct from any resolved path.
        return f"unresolved:{value}"


def _environment_memo_key(
    dsl: Any | None, explicit_arch: str
) -> tuple[str, ...]:
    raw_dsl_arch = ""
    if dsl is not None:
        val = getattr(getattr(dsl, "envar", None), "_arch", None)
        if isinstance(val, str):
            raw_dsl_arch = val
    return (
        _configured_root("CUDA_COOP_CUTLASS_CCCL_ROOT"),
        _configured_root("CUDA_PATH"),
        _configured_root("CUDA_HOME"),
        _configured_root("CUDA_ROOT"),
        os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        explicit_arch,
        raw_dsl_arch,
    )


def _probe_device(
    device: int | None,
    *,
    require_dsl_execution: bool,
) -> tuple[str | None, str | None]:
    """Return (target_arch, error_reason) for device with per-device caching."""

    try:
        runtime = _runtime.validate_cutlass_runtime()
        _, dsl_cuda_version = _query_dsl_versions()
        dsl = _existing_cute_dsl(runtime.dsl_type)
        explicit_arch = _explicit_target_arch(dsl, runtime.compiler)
        env_key = _environment_memo_key(dsl, explicit_arch)
    except Exception as exc:
        return None, str(exc)

    if device is not None:
        direct_key = (device, require_dsl_execution, env_key)
        with _CACHE_LOCK:
            if direct_key in _TARGET_ARCH_CACHE:
                return _TARGET_ARCH_CACHE[direct_key]

    try:
        ordinal, device_error = _resolve_active_device_ordinal(device)
    except (ImportError, OSError, RuntimeError) as exc:
        return None, f"CUDA context query failed: {exc}"
    if ordinal is None:
        if device is not None:
            with _CACHE_LOCK:
                _TARGET_ARCH_CACHE[(device, require_dsl_execution, env_key)] = (
                    None,
                    device_error,
                )
        return None, device_error

    cache_key = (ordinal, require_dsl_execution, env_key)
    with _CACHE_LOCK:
        if cache_key in _TARGET_ARCH_CACHE:
            return _TARGET_ARCH_CACHE[cache_key]

    capability, cap_error = _query_device_capability_for_ordinal(ordinal)
    if capability is None:
        result: tuple[str | None, str | None] = (None, cap_error)
        with _CACHE_LOCK:
            _TARGET_ARCH_CACHE[cache_key] = result
        return result

    dev_major, dev_minor = capability
    if (dev_major, dev_minor) < _MIN_DEVICE_CAPABILITY:
        result = (
            None,
            f"CUDA device {ordinal} (SM {dev_major}.{dev_minor}) is below "
            "the minimum supported compute capability 8.0",
        )
        with _CACHE_LOCK:
            _TARGET_ARCH_CACHE[cache_key] = result
        return result

    headers = _PROBE_HEADERS if require_dsl_execution else _BASE_HEADERS
    try:
        _, _, nvrtc_version, supported_archs = _resolve_toolchain_libraries(
            dsl_cuda_version, required_headers=headers
        )
        arch_enum = _load_cute_arch_enum()
    except Exception as exc:
        # Setup can recover without a change to the device or configuration.
        return None, str(exc)

    member, target_error = _select_target_arch_member(
        ordinal=ordinal,
        dev_major=dev_major,
        dev_minor=dev_minor,
        explicit_arch=explicit_arch,
        arch_enum=arch_enum,
        dsl_cuda_version=dsl_cuda_version,
        nvrtc_version=nvrtc_version,
        supported_archs=supported_archs,
    )
    if member is None:
        result = (None, target_error)
        with _CACHE_LOCK:
            _TARGET_ARCH_CACHE[cache_key] = result
        return result

    target_name = str(member.name)
    if require_dsl_execution:
        runtime_arch, error = _effective_dsl_runtime_arch(
            dsl, ordinal, dev_major, dev_minor
        )
        if runtime_arch is None:
            result = (None, error)
            with _CACHE_LOCK:
                _TARGET_ARCH_CACHE[cache_key] = result
            return result
        if not _dsl_can_execute_target(
            dsl, arch_enum, runtime_arch, target_name
        ):
            try:
                arch_enum.from_string(runtime_arch)
            except KeyError:
                reason = (
                    f"CuTe DSL does not recognize native architecture "
                    f"{runtime_arch} for CUDA device {ordinal} "
                    f"(SM {dev_major}.{dev_minor}); export "
                    f"CUTE_DSL_ARCH={target_name} before importing cutlass"
                )
            else:
                reason = (
                    f"CuTe DSL runtime target {runtime_arch} cannot execute "
                    f"{target_name} on CUDA device {ordinal} "
                    f"(SM {dev_major}.{dev_minor}); export "
                    f"CUTE_DSL_ARCH={target_name} before importing cutlass"
                )
            result = (None, reason)
            with _CACHE_LOCK:
                _TARGET_ARCH_CACHE[cache_key] = result
            return result

    result = (target_name, None)
    with _CACHE_LOCK:
        _TARGET_ARCH_CACHE[cache_key] = result
    return result


def _package_python_digest() -> str:
    """Hash relative paths and contents of the package's Python modules."""

    package_root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    digest.update(b"cuda-coop-cutlass-py-v1\0")
    entries: list[tuple[str, Path]] = []
    for path in package_root.rglob("*.py"):
        relative = path.relative_to(package_root)
        if "__pycache__" in relative.parts:
            continue
        if relative.parts[:2] == ("_headers", "include"):
            continue
        entries.append((relative.as_posix(), path))
    for rel_posix, path in sorted(entries, key=lambda item: item[0]):
        digest.update(rel_posix.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())

    return digest.hexdigest()


def availability_reason(device: int | None = None) -> str | None:
    """Explain a failed readiness check, or return ``None``.

    .. code-block:: python

       reason = coop.availability_reason()
       if reason is not None:
           raise RuntimeError(reason)

    This function runs the same check as
    :func:`~cuda.coop.cutlass.is_available`. It does not allocate GPU memory
    or create a CUDA context.

    Parameters
    ----------
    device : int, optional
        Zero-based CUDA device ordinal. Leave ``device`` out to check the
        device of the active CUDA context, or device ``0`` when no context is
        active.

    Returns
    -------
    str or None
        ``None`` when :func:`~cuda.coop.cutlass.is_available` is ``True`` for
        ``device``, or a message naming the failed requirement.

    Raises
    ------
    TypeError
        When ``device`` is neither an ``int`` nor ``None``.
    ValueError
        When ``device`` is negative.
    RuntimeError
        When called while a kernel is being compiled.
    """

    _require_outside_trace("availability_reason")
    _validate_device_arg(device)
    _, reason = _probe_device(device, require_dsl_execution=True)
    return reason


def is_available(device: int | None = None) -> bool:
    """Check the prerequisites for compiling and running kernels on a GPU.

    .. code-block:: python

       if coop.is_available():
           arch = coop.resolve_target_arch()

    The loaded driver must support CUDA 13 or newer. The check covers
    the installed CuTe DSL, the CUDA 13 NVRTC and device-linker libraries,
    and target architecture support for ``device``.
    It also checks that the selected CCCL tree contains the headers that
    cooperative operations include directly. Compiling a kernel checks
    transitive includes and kernel-specific requirements.

    This check runs without allocating GPU memory or creating a CUDA context.

    Parameters
    ----------
    device : int, optional
        Zero-based CUDA device ordinal. Leave ``device`` out to check the
        device of the active CUDA context, or device ``0`` when no context is
        active.

    Returns
    -------
    bool
        ``True`` when every requirement is met for ``device``, and ``False``
        when a requirement fails. Call
        :func:`~cuda.coop.cutlass.availability_reason` for a diagnostic
        message.

    Raises
    ------
    TypeError
        When ``device`` is neither an ``int`` nor ``None``.
    ValueError
        When ``device`` is negative.
    RuntimeError
        When called while a kernel is being compiled.
    """

    _require_outside_trace("is_available")
    _validate_device_arg(device)
    _, reason = _probe_device(device, require_dsl_execution=True)
    return reason is None


def resolve_target_arch(device: int | None = None) -> str:
    """Return the highest target architecture token for ``device`` and NVRTC.

    .. list-table::
       :header-rows: 1
       :widths: 26 42 32

       * - Device
         - Loaded NVRTC support
         - Returned target
       * - SM 8.0
         - CUDA 13.1 or newer
         - ``"sm_80"``
       * - SM 10.7
         - Includes ``107``
         - ``"sm_107a"``
       * - SM 10.7
         - Highest SM 10.x target is ``103``
         - ``"sm_103f"``
       * - SM 12.0
         - Includes ``120``
         - ``"sm_120a"``

    Pass the returned string to ``cute.compile`` as ``--gpu-arch <arch>`` or
    ``cute.GPUArch(arch)``, or to
    :func:`~cuda.coop.cutlass.compile_operator` as ``arch=arch``. When
    ``CUTE_DSL_ARCH`` or a CuTe ``GPUArch`` compile option names a target,
    ``resolve_target_arch`` validates that target against ``device``, NVRTC
    and CuTe and returns its canonical token. The compile option takes
    precedence. If you unset ``CUTE_DSL_ARCH``, a target CuTe captured
    at import still applies.

    Automatic device detection allows a fallback. When a newer GPU minor
    version exceeds the loaded NVRTC's targets in the same major family,
    ``resolve_target_arch`` selects the highest compatible family target.

    Parameters
    ----------
    device : int, optional
        Zero-based CUDA device ordinal. Leave ``device`` out to select the
        device of the active CUDA context, or device ``0`` when no context is
        active.

    Returns
    -------
    str
        A CuTe target token such as ``"sm_80"``, ``"sm_90a"``, ``"sm_103f"``
        or ``"sm_120a"``.

    Raises
    ------
    TypeError
        When ``device`` is neither an ``int`` nor ``None``.
    ValueError
        When ``device`` is negative.
    RuntimeError
        When no CUDA device, compatible driver, toolchain or target
        architecture is available, or when called while a kernel is being
        compiled.
    """

    _require_outside_trace("resolve_target_arch")
    _validate_device_arg(device)
    target, reason = _probe_device(device, require_dsl_execution=False)
    if target is None:
        raise RuntimeError(
            reason or "unable to resolve a compatible CUDA target architecture"
        )
    return target


def cache_fingerprint() -> str:
    """Return a SHA-256 digest of the package, headers and compiler versions.

    .. code-block:: python

       cache_key = (
           kernel_source_sha256,
           target_arch,
           compile_options,
           compile_time_args,
           coop.cache_fingerprint(),
       )

    Use this digest as one part of a persistent cache key. Add the kernel
    source, target architecture, compiler options, compile-time arguments
    and any other inputs that affect the compiled kernel.

    Each call reads the package sources and the selected CCCL and CUDA
    Toolkit include trees. Editing a header changes the digest even when
    the toolkit version stays the same. Moving the same ordered trees
    between a Git checkout and a copy preserves the digest. The digest also
    covers the package, CuTe DSL, CUDA Toolkit, NVRTC and ``nvJitLink``
    versions. No GPU is required.

    Large include directories can be expensive to read. Compute the digest
    once for a batch of kernels while these inputs stay fixed.

    Returns
    -------
    str
        A 64-character lowercase hexadecimal SHA-256 digest.

    Raises
    ------
    RuntimeError
        When the CuTe DSL runtime, headers or CUDA 13 compiler libraries
        cannot be resolved, or when called while a kernel is being compiled.
    """

    _require_outside_trace("cache_fingerprint")
    try:
        _runtime.validate_cutlass_runtime()
        dsl_version, dsl_cuda_version = _query_dsl_versions()
        paths, libraries, nvrtc_version, _ = _resolve_toolchain_libraries(
            dsl_cuda_version, required_headers=_BASE_HEADERS
        )
    except ImportError as exc:
        raise RuntimeError(str(exc)) from exc
    # Portable keys must use the same content hash inside and outside Git.
    headers = include_dirs_identity(map(str, paths.as_tuple()), use_git=False)
    try:
        coop_version = importlib.metadata.version("cuda-coop-cutlass")
    except importlib.metadata.PackageNotFoundError:
        coop_version = ""

    payload = json.dumps(
        {
            "schema": "cuda.coop.cutlass.cache_fingerprint.v1",
            "platform": sys.platform,
            "cuda_coop_cutlass_version": coop_version,
            "cuda_coop_cutlass_source_sha256": _package_python_digest(),
            "include_roots": [root.digest for root in headers.roots],
            "cutlass_dsl_version": dsl_version,
            "cutlass_dsl_cuda_version": list(dsl_cuda_version),
            "cuda_toolkit_version": list(libraries.toolkit_version),
            "nvrtc_version": list(nvrtc_version),
            "nvjitlink_version": list(libraries.nvjitlink_version),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


availability_reason.cache_clear = _clear_environment_caches  # type: ignore[attr-defined]
is_available.cache_clear = _clear_environment_caches  # type: ignore[attr-defined]
resolve_target_arch.cache_clear = _clear_environment_caches  # type: ignore[attr-defined]


__all__ = [
    "availability_reason",
    "cache_fingerprint",
    "is_available",
    "resolve_target_arch",
]
