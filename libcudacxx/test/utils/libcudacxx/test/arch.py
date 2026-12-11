# ===----------------------------------------------------------------------===##
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#
# ===----------------------------------------------------------------------===##

"""CUDA SM architecture parsing and compile-vs-runtime eligibility analysis."""

from __future__ import annotations

import ctypes
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

CUDA_DRIVER_LIBNAMES: tuple[str, ...] = (
    "libcuda.so",
    "libcuda.dylib",
    "nvcuda.dll",
    "cuda.dll",
)

_ARCH_TOKEN_RE = re.compile(r"^(\d+)([a-z]?)(?:-(real|virtual))?$")
_TOKEN_SPLIT_RE = re.compile(r"[\s;,]+")


@dataclass(frozen=True, order=True)
class PreSmThreshold:
    """A lit ``pre-sm-*`` feature threshold."""

    number: int
    suffix: str
    feature: str


PRE_SM_THRESHOLDS: tuple[PreSmThreshold, ...] = (
    PreSmThreshold(32, "", "pre-sm-32"),
    PreSmThreshold(60, "", "pre-sm-60"),
    PreSmThreshold(70, "", "pre-sm-70"),
    PreSmThreshold(80, "", "pre-sm-80"),
    PreSmThreshold(90, "", "pre-sm-90"),
    PreSmThreshold(90, "a", "pre-sm-90a"),
)


@dataclass(frozen=True)
class CudaArch:
    """Normalized representation of a CUDA compile target architecture."""

    number: int
    suffix: str = ""
    mode: str = "both"

    @property
    def label(self) -> str:
        return f"{self.number}{self.suffix}"

    @property
    def canonical(self) -> str:
        if self.mode == "both":
            return self.label
        return f"{self.label}-{self.mode}"

    @property
    def major(self) -> int:
        return self.number // 10

    def is_below_threshold(self, threshold: PreSmThreshold) -> bool:
        """Return True if compiling for this target activates ``threshold``."""
        return self.number < threshold.number or (
            self.number == threshold.number and self.suffix < threshold.suffix
        )

    def supports_threshold(self, threshold: PreSmThreshold) -> bool:
        """Return True if this compile target satisfies ``threshold``."""
        return not self.is_below_threshold(threshold)

    def can_run_on(self, runtime_sm: int) -> bool:
        """Return True if code compiled for this target can execute on ``runtime_sm``."""
        runtime_major = runtime_sm // 10

        if self.suffix == "a":
            # Architecture-accelerated targets (e.g., sm_90a) are exact-SM only.
            return runtime_sm == self.number

        if self.suffix == "f":
            # Family-specific targets (e.g., sm_100f) run on the same major family >= number.
            return runtime_major == self.major and runtime_sm >= self.number

        if self.mode in ("virtual", "both"):
            # PTX (compute_XX) JIT-compiles forward to any newer SM.
            return runtime_sm >= self.number

        # Real-only SASS (sm_XX) is binary-compatible within the same major architecture.
        return runtime_major == self.major and runtime_sm >= self.number


@dataclass(frozen=True)
class ArchFeatureAnalysis:
    """Result of separating compile-target and runtime SM architecture features."""

    compile_archs: tuple[CudaArch, ...]
    runtime_archs: tuple[int, ...]
    compile_pre_sm: frozenset[str]
    runtime_pre_sm: frozenset[str]
    effective_pre_sm: frozenset[str]
    masked_pre_sm: frozenset[str]
    runtime_only_pre_sm: frozenset[str]
    runtime_features: frozenset[str]
    has_compatible_target: bool | None

    @property
    def min_runtime_sm(self) -> int | None:
        return min(self.runtime_archs) if self.runtime_archs else None

    @property
    def compile_arch_labels(self) -> list[str]:
        return [arch.canonical for arch in self.compile_archs]


def parse_cuda_arch(token: str) -> CudaArch:
    """Parse a single CUDA architecture entry such as ``75``, ``80-real``, ``90a``, or ``120-virtual``."""
    cleaned = token.strip()
    match = _ARCH_TOKEN_RE.fullmatch(cleaned)
    if not match:
        raise ValueError(f"Invalid CUDA architecture specification: {token!r}")
    number_str, suffix, mode = match.groups()
    return CudaArch(number=int(number_str), suffix=suffix, mode=mode or "both")


def parse_compute_archs(raw: str | Iterable[str] | None) -> list[CudaArch]:
    """Parse a delimited string or iterable of CUDA compile targets into sorted unique ``CudaArch`` entries."""
    if raw is None:
        return []
    if isinstance(raw, str):
        tokens = [tok for tok in _TOKEN_SPLIT_RE.split(raw.strip()) if tok]
    else:
        tokens = []
        for item in raw:
            tokens.extend(
                tok for tok in _TOKEN_SPLIT_RE.split(str(item).strip()) if tok
            )

    seen: dict[tuple[int, str, str], CudaArch] = {}
    for token in tokens:
        arch = parse_cuda_arch(token)
        key = (arch.number, arch.suffix, arch.mode)
        seen[key] = arch

    return [seen[key] for key in sorted(seen)]


def parse_runtime_compute_archs(raw: str | Iterable[int | str] | None) -> list[int]:
    """Parse runtime GPU SM capabilities (e.g., ``'90'``, ``'75,90'``, or ``[90]``)."""
    if raw is None:
        return []
    if isinstance(raw, str):
        tokens = [tok for tok in _TOKEN_SPLIT_RE.split(raw.strip()) if tok]
    else:
        tokens = []
        for item in raw:
            if isinstance(item, int):
                tokens.append(str(item))
            else:
                tokens.extend(
                    tok for tok in _TOKEN_SPLIT_RE.split(str(item).strip()) if tok
                )

    result: set[int] = set()
    for token in tokens:
        arch = parse_cuda_arch(token)
        result.add(arch.number)
    return sorted(result)


def format_arch_flags(archs: Sequence[CudaArch], compiler_type: str) -> list[str]:
    """Format compiler architecture flags matching libcudacxx lit conventions."""
    if compiler_type == "clang":
        real_fmt = "--cuda-gpu-arch=sm_{0}"
        virt_fmt = "--cuda-gpu-arch=compute_{0}"
    else:
        real_fmt = "-gencode=arch=compute_{0},code=sm_{0}"
        virt_fmt = "-gencode=arch=compute_{0},code=compute_{0}"

    flags: list[str] = []
    for arch in archs:
        flags.append(real_fmt.format(arch.label))
        if arch.mode == "virtual":
            flags.append(virt_fmt.format(arch.label))
    return sorted(set(flags))


def compute_compile_pre_sm_features(
    compile_archs: Sequence[CudaArch],
) -> frozenset[str]:
    """Compute ``pre-sm-*`` features implied by compile target architectures.

    If ``compile_archs`` is empty (for example, host-only C++ builds), all
    ``pre-sm-*`` features are enabled to match historical lit behavior.
    """
    if not compile_archs:
        return frozenset(t.feature for t in PRE_SM_THRESHOLDS)

    features: set[str] = set()
    for threshold in PRE_SM_THRESHOLDS:
        if any(arch.is_below_threshold(threshold) for arch in compile_archs):
            features.add(threshold.feature)
    return frozenset(features)


def compute_runtime_pre_sm_features(runtime_archs: Sequence[int]) -> frozenset[str]:
    """Compute ``pre-sm-*`` features implied by actual runtime GPU hardware.

    CUDA driver queries report numeric compute capabilities (e.g., ``90`` on
    H100 without a subarchitecture letter). Therefore, a runtime SM ``>= 90``
    satisfies ``pre-sm-90a`` as well as ``pre-sm-90``.
    """
    if not runtime_archs:
        return frozenset()

    min_sm = min(runtime_archs)
    return frozenset(t.feature for t in PRE_SM_THRESHOLDS if min_sm < t.number)


def runtime_arch_is_compatible(
    compile_archs: Sequence[CudaArch], runtime_archs: Sequence[int]
) -> bool:
    """Return True if every detected runtime GPU has at least one compatible compiled target."""
    if not compile_archs or not runtime_archs:
        return False
    return all(
        any(arch.can_run_on(runtime_sm) for arch in compile_archs)
        for runtime_sm in runtime_archs
    )


def analyze_arch_features(
    compile_archs: Sequence[CudaArch],
    runtime_archs: Sequence[int] | None = None,
    *,
    will_execute: bool = True,
) -> ArchFeatureAnalysis:
    """Analyze compile-target and runtime GPU architectures separately.

    - ``compile_pre_sm`` captures ``pre-sm-*`` features forced by the compile
      target list (any compile target below a threshold activates it because
      multi-arch compilation builds device code for all listed targets).
    - ``runtime_pre_sm`` captures ``pre-sm-*`` features required because the
      actual running GPU is older than the threshold.
    - ``effective_pre_sm`` is ``compile_pre_sm | runtime_pre_sm`` when tests
      will execute on a detected GPU, and ``compile_pre_sm`` otherwise. This
      preserves compile safety for multi-arch builds while also preventing
      execution of unsupported SM tests on older hardware.
    - ``masked_pre_sm`` identifies thresholds activated by older compile
      targets even though at least one compiled target both satisfies the
      threshold and can execute on the runtime GPU(s). These represent
      silent false-green skips on capable hardware.
    """
    norm_compile = tuple(compile_archs)
    norm_runtime = tuple(sorted(set(runtime_archs or ())))

    compile_pre_sm = compute_compile_pre_sm_features(norm_compile)
    runtime_pre_sm = compute_runtime_pre_sm_features(norm_runtime)

    if will_execute and norm_runtime:
        effective_pre_sm = compile_pre_sm | runtime_pre_sm
        runtime_only_pre_sm = runtime_pre_sm - compile_pre_sm
    else:
        effective_pre_sm = compile_pre_sm
        runtime_only_pre_sm = frozenset()

    runtime_features: set[str] = set()
    if norm_runtime:
        min_sm = min(norm_runtime)
        runtime_features.add(f"runtime-sm-{min_sm}")
        for threshold in PRE_SM_THRESHOLDS:
            if min_sm < threshold.number:
                runtime_features.add(f"runtime-{threshold.feature}")

    masked: set[str] = set()
    if norm_compile and norm_runtime:
        for threshold in PRE_SM_THRESHOLDS:
            if threshold.feature not in compile_pre_sm:
                continue
            if threshold.feature in runtime_pre_sm:
                continue
            if all(
                any(
                    arch.supports_threshold(threshold) and arch.can_run_on(runtime_sm)
                    for arch in norm_compile
                )
                for runtime_sm in norm_runtime
            ):
                masked.add(threshold.feature)

    has_compatible: bool | None = None
    if norm_compile and norm_runtime:
        has_compatible = runtime_arch_is_compatible(norm_compile, norm_runtime)

    return ArchFeatureAnalysis(
        compile_archs=norm_compile,
        runtime_archs=norm_runtime,
        compile_pre_sm=compile_pre_sm,
        runtime_pre_sm=runtime_pre_sm,
        effective_pre_sm=effective_pre_sm,
        masked_pre_sm=frozenset(masked),
        runtime_only_pre_sm=runtime_only_pre_sm,
        runtime_features=frozenset(runtime_features),
        has_compatible_target=has_compatible,
    )


def detect_runtime_compute_capabilities(
    note_fn: Callable[[str], None] | None = None,
    loader: Callable[[str], object] | None = None,
    libnames: Sequence[str] = CUDA_DRIVER_LIBNAMES,
) -> list[int] | None:
    """Detect runtime GPU SM capabilities via the CUDA Driver API.

    Returns a sorted list of unique SM integers (e.g., ``[90]`` for H100) when
    at least one CUDA device is found, or ``None`` if no CUDA driver or device
    is accessible.
    """
    log = note_fn or (lambda _msg: None)
    load_lib = loader or ctypes.CDLL

    cuda = None
    for libname in libnames:
        try:
            cuda = load_lib(libname)
        except OSError:
            continue
        else:
            break

    if cuda is None:
        log("CUDA driver library not found; skipping runtime GPU SM detection.")
        return None

    CUDA_SUCCESS = 0
    n_gpus = ctypes.c_int()
    cc_major = ctypes.c_int()
    cc_minor = ctypes.c_int()
    device = ctypes.c_int()
    error_str = ctypes.c_char_p()

    def _format_error(code: int) -> str:
        error_str.value = None
        if hasattr(cuda, "cuGetErrorString"):
            cuda.cuGetErrorString(code, ctypes.byref(error_str))
        if error_str.value:
            return error_str.value.decode("utf-8", errors="replace")
        return "unknown CUDA driver error"

    result = cuda.cuInit(0)
    if result != CUDA_SUCCESS:
        log(f"cuInit failed with error code {result}: {_format_error(result)}")
        return None

    result = cuda.cuDeviceGetCount(ctypes.byref(n_gpus))
    if result != CUDA_SUCCESS:
        log(
            f"cuDeviceGetCount failed with error code {result}: {_format_error(result)}"
        )
        return None

    log(f"Found {n_gpus.value} device(s).")
    if n_gpus.value <= 0:
        return None

    deduced: list[int] = []
    for i in range(n_gpus.value):
        result = cuda.cuDeviceGet(ctypes.byref(device), i)
        if result != CUDA_SUCCESS:
            log(f"cuDeviceGet failed with error code {result}: {_format_error(result)}")
            return None
        result = cuda.cuDeviceComputeCapability(
            ctypes.byref(cc_major), ctypes.byref(cc_minor), device
        )
        if result != CUDA_SUCCESS:
            log(
                f"cuDeviceComputeCapability failed for device {i} with error code "
                f"{result}: {_format_error(result)}"
            )
            return None
        sm = cc_major.value * 10 + cc_minor.value
        log(f"Deduced compute capability of device {i + 1} to: {sm}")
        deduced.append(sm)

    log(f"Deduced compute capabilities are: {deduced}")
    return sorted(set(deduced))
