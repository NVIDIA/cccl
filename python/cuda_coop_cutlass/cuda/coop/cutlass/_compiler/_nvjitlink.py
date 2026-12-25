# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Link CuTe caller LTO-IR and device libraries into an executable cubin."""

from __future__ import annotations

import hashlib
import re
import shlex
from pathlib import Path


def read_link_input(path: Path, digest: str | None) -> bytes:
    """Read the exact buffer to link and check its traced digest, if present."""
    data = path.read_bytes()
    if digest is not None and hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"Device library changed since tracing: {path}")
    return data


def load_nvjitlink():
    """Load the Windows device linker selected by CUDA Pathfinder."""

    from cuda.pathfinder import load_nvidia_dynamic_lib

    load_nvidia_dynamic_lib("nvJitLink")
    from cuda.bindings import nvjitlink

    # CuTe emits current NVVM IR even for pre-Blackwell targets, and
    # nvJitLink 13.5 adds the public -nvvm-latest option to read it.
    try:
        major, minor = nvjitlink.version()
    except nvjitlink.nvJitLinkError as exc:
        raise RuntimeError(f"nvJitLink version query failed: {exc}") from exc
    if major != 13 or minor < 5:
        raise RuntimeError(
            "CuTe caller LTO-IR on Windows requires nvJitLink 13.5 or "
            f"newer in the CUDA 13 series, but the loaded library is "
            f"{major}.{minor}"
        )

    return nvjitlink, (major, minor)


def link_lto(
    caller: bytes,
    paths: tuple[tuple[str, str | None], ...],
    arch: str,
    *,
    ptxas_options: str = "",
    warnings_as_errors: bool = False,
) -> bytes:
    """Link the caller and the ordered device libraries for the target SM."""

    nvjitlink, _ = load_nvjitlink()

    options = [f"-arch={arch}", "-lto", "-nvvm-latest"]
    if ptxas_options:
        # CuTe's string options parser wraps --ptxas-options in outer single
        # quotes so argparse does not treat flags as outer options.
        if (
            len(ptxas_options) >= 2
            and ptxas_options[0] == "'" == ptxas_options[-1]
        ):
            ptxas_options = ptxas_options[1:-1]
        flags = shlex.shlex(ptxas_options, posix=True)
        flags.whitespace_split = True
        flags.commenters = ""
        flags.escape = ""  # Backslashes in Windows paths are literal.
        options.extend(f"-Xptxas={flag}" for flag in flags)
    if warnings_as_errors:
        # Cached assembler output omits its register-usage report.
        options.extend(("-no-cache", "-verbose"))
    try:
        handle = nvjitlink.create(len(options), options)
    except nvjitlink.nvJitLinkError as exc:
        raise RuntimeError(
            f"nvJitLink could not create a linker for {arch} "
            f"with options {options!r}: {exc}"
        ) from exc
    failed = True
    operation = "add the CuTe caller"
    try:
        nvjitlink.add_data(
            handle,
            nvjitlink.InputType.LTOIR,
            caller,
            len(caller),
            "caller.ltoir",
        )
        # Python opens Unicode paths with the Windows wide-character API.
        # Keep the input buffers alive through nvJitLinkComplete.
        libraries = []
        for path, digest in paths:
            library = Path(path)
            data = read_link_input(library, digest)
            libraries.append(data)
            operation = f"add {str(library)!r}"
            nvjitlink.add_data(
                handle, nvjitlink.InputType.ANY, data, len(data), library.name
            )

        operation = f"link device code for {arch}"
        nvjitlink.complete(handle)
        if warnings_as_errors:
            from cutlass.base_dsl.compiler import CompilerDiagnosticError
            from cutlass.base_dsl.diagnostics import (
                CompilerDiagnostic,
                format_compiler_diagnostics,
            )

            operation = "read the ptxas resource report"
            log = bytearray(nvjitlink.get_info_log_size(handle))
            nvjitlink.get_info_log(handle, log)
            report = log.rstrip(b"\0").decode("utf-8", errors="replace")
            if any(
                int(stores) or int(loads)
                for stores, loads in re.findall(
                    r"(\d+) bytes spill stores, (\d+) bytes spill loads", report
                )
            ):
                diagnostic = CompilerDiagnostic(
                    severity="error",
                    namespace="ptxas",
                    code="spill",
                    name="PtxasPerfRegisterSpill",
                    message="Registers are spilled to local memory",
                    reason=report,
                )
                raise CompilerDiagnosticError(
                    format_compiler_diagnostics([diagnostic])
                )
        operation = "retrieve the linked cubin"
        cubin = bytearray(nvjitlink.get_linked_cubin_size(handle))
        nvjitlink.get_linked_cubin(handle, cubin)
        failed = False
        return bytes(cubin)
    except nvjitlink.nvJitLinkError as exc:
        try:
            log = bytearray(nvjitlink.get_error_log_size(handle))
            nvjitlink.get_error_log(handle, log)
            detail = log.rstrip(b"\0").decode("utf-8", errors="replace")
        except nvjitlink.nvJitLinkError as log_error:
            detail = f"Could not read the linker error log: {log_error}"
        raise RuntimeError(
            f"nvJitLink could not {operation}: {exc}\n{detail}".rstrip()
        ) from exc
    finally:
        try:
            nvjitlink.destroy(handle)
        except nvjitlink.nvJitLinkError:
            if not failed:
                raise
