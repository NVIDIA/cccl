# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Link CuTe caller and provider LTO-IR before host lowering."""

from __future__ import annotations

import re
from pathlib import Path
from tempfile import TemporaryDirectory

from cutlass._mlir import ir, passmanager

from ._nvjitlink import link_lto


def _pipeline_stages(pipeline):
    # CuTe's extension compiler prepends the LIR conversion. Both routes
    # then run the same CuTe pipeline, with options for this invocation.
    extension = r"(?:lir-to-cute-dsl(?:\{[^{}]*\})?,\s*)?"
    invocation = re.fullmatch(
        r"(builtin\.module\(\s*"
        + extension
        + r"""cute-to-nvvm\{(?:[^{}'"]|'[^']*'|"[^"]*")*)\}\s*\)""",
        pipeline,
    )
    if invocation is None:
        raise RuntimeError(
            f"Unsupported CuTe device compilation pipeline: {pipeline}"
        )
    llvm_only = invocation[1] + " llvm-only=true})"
    full = str(passmanager.PassManager.parse(pipeline))
    prefix = (
        str(passmanager.PassManager.parse(llvm_only)).removesuffix(")") + ","
    )
    # The printer encloses option lists (e.g. ptx-options) in nested
    # braces. Locate the end of the binary pass at the outer brace.
    start = prefix + "cuda-to-binary{"
    if full.startswith(start):
        depth = 1
        for match in re.finditer(
            r'''[{}]|'[^']*'|"[^"]*"''', full[len(start) :]
        ):
            if match[0] == "{":
                depth += 1
            elif match[0] == "}":
                depth -= 1
                if depth == 0:
                    end = len(start) + match.start()
                    host = full[end + 2 :]
                    if full[end + 1] == "," and re.fullmatch(
                        r"cuda-to-llvm\{[^{}]*\},reconcile-unrealized-casts,cuda-error-handling\)",
                        host,
                    ):
                        return (
                            llvm_only,
                            full[len(start) : end],
                            "builtin.module(" + host,
                        )
                    break
    raise RuntimeError(
        f"Unsupported CuTe device compilation pipeline: {pipeline}"
    )


def _caller_target(targets, arch):
    # CuTe spells sm_90a as (conditional, sm_90) and sm_100f as
    # (family, sm_100). All three pieces identify the requested SASS image.
    base = arch.rstrip("af")
    portability = {"": "portable", "a": "conditional", "f": "family"}.get(
        arch.removeprefix(base)
    )
    spec = f"{portability}, [{base}]"
    if str(targets) != f"[#cuda.compute_target<sass, {spec}>]":
        raise RuntimeError(
            f"Expected one CuTe SASS target for {arch}, found {targets}"
        )
    return ir.Attribute.parse(f"[#cuda.compute_target<ltoir, {spec}>]")


def _caller_binary(module, symbol, lto_targets):
    binaries = [
        op
        for op in module.body.operations
        if op.operation.name == "cuda.binary"
    ]
    if len(binaries) != 1:
        raise RuntimeError(
            f"Expected one CuTe cuda.binary, found {len(binaries)}"
        )
    binary = binaries[0]
    if (
        binary.attributes.get("sym_name") != symbol
        or binary.attributes.get("compute_targets") != lto_targets
    ):
        raise RuntimeError(
            f"Expected cuda.binary {symbol} with targets {lto_targets}"
        )
    return binary


def lower_and_link(
    module: ir.Module,
    pipeline: str,
    paths: tuple[tuple[str, str | None], ...],
    arch: str,
    *,
    bitcode_paths: tuple[str, ...] = (),
    cubin_path: str | Path | None = None,
    ptxas_options: str = "",
    enable_verifier: bool = True,
    warnings_as_errors: bool = False,
) -> ir.Module:
    """Lower a CuTe launch and embed its fully linked device image."""
    llvm_only, device_options, host_pipeline = _pipeline_stages(pipeline)
    # Pass each snapshot directly to cuda-to-binary. CuTe's outer option
    # printer loses quoting when its expanded pipeline is parsed again.
    for path in bitcode_paths:
        device_options += f' l="{path}"'

    for gpu in module.body.operations:
        if (
            gpu.operation.name == "gpu.module"
            and "link-libraries" in gpu.attributes
        ):
            del gpu.attributes["link-libraries"]

    # CuTe's llvm-only pass keeps the host launcher and its caller in the
    # same IR module so their symbol and launch metadata stay together.
    def run(passes):
        manager = passmanager.PassManager.parse(passes)
        manager.enable_verifier(enable_verifier)
        manager.run(module.operation)

    run(llvm_only)
    gpu_modules = [
        op for op in module.body.operations if op.operation.name == "gpu.module"
    ]
    if len(gpu_modules) != 1:
        raise RuntimeError(
            f"Expected one CuTe GPU module, found {len(gpu_modules)}"
        )
    gpu = gpu_modules[0]
    symbol = gpu.attributes["sym_name"]
    targets = gpu.attributes.get("compute_targets")
    lto_targets = _caller_target(targets, arch)
    gpu.attributes["compute_targets"] = lto_targets
    with TemporaryDirectory(prefix="cuda-coop-lto-") as scratch:
        prefix = Path(scratch, "caller").as_posix()
        # The pass appends the architecture and .ltoir to this prefix.
        emit_caller = (
            "builtin.module(cuda-to-binary{"
            + device_options
            + f' dump-cubin-path= dump-fatbin-path= dump-ltoir-path="{prefix}"'
            + "})"
        )
        run(emit_caller)
        binary = _caller_binary(module, symbol, lto_targets)
        caller = Path(scratch, f"caller.{arch}.ltoir").read_bytes()

    cubin = link_lto(
        caller,
        paths,
        arch,
        ptxas_options=ptxas_options,
        warnings_as_errors=warnings_as_errors,
    )
    image_type = ir.VectorType.get([len(cubin)], ir.IntegerType.get_signless(8))
    binary.attributes["binary"] = ir.DenseResourceElementsAttr.get_from_buffer(
        cubin, "linked_cubin", image_type, alignment=8
    )
    binary.attributes["compute_targets"] = targets
    run(host_pipeline)
    if cubin_path is not None:
        Path(cubin_path).write_bytes(cubin)
    return module
