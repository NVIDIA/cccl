# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Select the Windows device linker for CuTe modules containing CCCL calls."""

from __future__ import annotations

import hashlib
import re
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory

from cutlass._mlir import ir
from cutlass.base_dsl.compiler import LinkLibraries, PtxasOptions

from ._nvjitlink import read_link_input
from ._windows_lto import lower_and_link

_LINK_PLAN = "cuda_coop.windows_lto_v1"


class _DeviceLinkPipeline:
    def __init__(self, native, pipeline, dsl):
        self.native = native
        self.pipeline = pipeline
        self.dsl = dsl
        self.verify_passes = True

    def __getattr__(self, name):
        return getattr(self.native, name)

    def enable_verifier(self, enable=True):
        self.verify_passes = enable
        self.native.enable_verifier(enable)

    def run(self, operation, *args, **kwargs):
        if _LINK_PLAN not in operation.attributes:
            return self.native.run(operation, *args, **kwargs)

        # CuTe skips the module hash for uncached compilations.
        plan = _capture_link_inputs(self.dsl, operation.opview)
        hashes = {
            entry.name: entry.attr.value for entry in plan["user_input_hashes"]
        }
        paths = tuple(
            (path.value, hashes.get(path.value)) for path in plan["libraries"]
        )
        options = self.dsl.compile_options
        # CuTe merges module libraries into the option after tracing. Use its
        # own serialization to retain Windows quoting and paths with spaces.
        native_option = options.options[LinkLibraries].serialize()
        pipeline = self.pipeline
        bitcode = plan["bitcode"]
        if native_option not in pipeline or (
            len(bitcode) and not native_option
        ):
            raise RuntimeError(
                "Cannot locate CuTe's device link options in the "
                "Windows compilation pipeline"
            )
        with ExitStack() as stack:
            copies = []
            if len(bitcode):
                # CuTe opens raw bitcode itself. Give it private copies of the
                # verified bytes and keep them through native lowering.
                scratch = stack.enter_context(
                    TemporaryDirectory(prefix="cuda-coop-bitcode-")
                )
                if "," in scratch:
                    raise RuntimeError(
                        "CuTe link-libraries requires a temporary directory "
                        f"without commas: {scratch}"
                    )
                for i, path in enumerate(bitcode):
                    data = read_link_input(Path(path.value), hashes[path.value])
                    copy = Path(scratch, f"{i}.bc")
                    copy.write_bytes(data)
                    copies.append(copy.as_posix())
            if native_option:
                pipeline = pipeline.replace(
                    native_option,
                    LinkLibraries(",".join(copies)).serialize(),
                    1,
                )
            lower_and_link(
                operation.opview,
                pipeline,
                paths,
                plan["arch"].value,
                cubin_path=options.full_cubin_path,
                ptxas_options=options.options[PtxasOptions].value,
                enable_verifier=self.verify_passes,
                warnings_as_errors=options.warnings_as_errors,
            )


def _llvm_only_pipeline(pipeline):
    # Preserve surrounding passes, nested option blocks and quoted paths.
    blocks = []

    def enable(match):
        token = match[0]
        if token == "}":
            if blocks.pop():
                return " llvm-only=true}"
        elif token.endswith("{"):
            blocks.append(not blocks and token == "cute-to-nvvm{")
        return token

    return re.sub(r""""[^"]*"|'[^']*'|[\w-]*\{|}""", enable, pipeline)


class _PassManagers:
    """Keep the compiler's diagnostics, hooks and JIT around the device link."""

    def __init__(self, native, dsl):
        self.native = native
        self.dsl = dsl

    @property
    def PassManager(self):
        # CuTe takes a passmanager module in its Compiler constructor.
        return self

    def __getattr__(self, name):
        return getattr(self.native, name)

    def parse(self, pipeline, *args, **kwargs):
        manager = self.native.PassManager.parse(pipeline, *args, **kwargs)
        if "cute-to-nvvm{" not in pipeline:
            return manager
        if "llvm-only" in pipeline:
            # CuTe accepts quoted values and repeated options. Ask its parser
            # whether enabling llvm-only changes the expanded passes.
            llvm_only = _llvm_only_pipeline(pipeline)
            if str(manager) == str(
                self.native.PassManager.parse(llvm_only, *args, **kwargs)
            ):
                return manager
        return _DeviceLinkPipeline(manager, pipeline, self.dsl)


def _capture_link_inputs(dsl, module):
    """Freeze all user inputs once, after persistent and scoped trace hooks."""
    plan = ir.DictAttr(module.operation.attributes[_LINK_PLAN])
    if "user_input_hashes" in plan:
        return plan
    options = dsl.compile_options.options[LinkLibraries]
    inputs = [path for path in options.value.split(",") if path]
    for op in module.body.operations:
        if op.operation.name == "gpu.module":
            inputs.extend(
                path.value for path in op.attributes.get("link-libraries", ())
            )
    # Raw LLVM bitcode is linked before CuTe emits caller LTO-IR. All
    # other device inputs belong to nvJitLink. Include user file contents
    # in the cache key even when the caller reuses the same filename.
    bitcode = []
    device_files = []
    hashes = {}
    for path in dict.fromkeys(inputs):
        with open(path, "rb") as library:
            magic = library.read(4)
            digest = hashlib.sha256(magic)
            for chunk in iter(lambda: library.read(1 << 20), b""):
                digest.update(chunk)
        hashes[path] = ir.StringAttr.get(digest.hexdigest())
        if magic in (b"BC\xc0\xde", b"\xde\xc0\x17\x0b"):
            bitcode.append(ir.StringAttr.get(path))
        else:
            device_files.append(path)
    device_files.extend(path.value for path in plan["libraries"])
    complete = ir.DictAttr.get(
        {
            "arch": plan["arch"],
            "bitcode": ir.ArrayAttr.get(bitcode),
            "user_input_hashes": ir.DictAttr.get(hashes),
            "libraries": ir.ArrayAttr.get(
                [
                    ir.StringAttr.get(path)
                    for path in dict.fromkeys(device_files)
                ]
            ),
        }
    )
    module.operation.attributes[_LINK_PLAN] = complete
    return complete


def configure_device_link(dsl, module, arch, paths):
    """Attach the provider inputs that belong to this cooperative trace."""
    module.operation.attributes[_LINK_PLAN] = ir.DictAttr.get(
        {
            "arch": ir.StringAttr.get("sm_" + arch.removeprefix("compute_")),
            "libraries": ir.ArrayAttr.get(
                [ir.StringAttr.get(p) for p in paths]
            ),
        }
    )
    compiler = dsl.compiler_provider
    if not isinstance(compiler.passmanager, _PassManagers):
        compiler.passmanager = _PassManagers(compiler.passmanager, dsl)
    get_module_hash = dsl.get_module_hash
    if getattr(get_module_hash, "_cuda_coop_windows_link_inputs", False):
        return

    @wraps(get_module_hash)
    def hash_with_link_inputs(module, *args, **kwargs):
        if _LINK_PLAN in module.operation.attributes:
            _capture_link_inputs(dsl, module)
        return get_module_hash(module, *args, **kwargs)

    hash_with_link_inputs._cuda_coop_windows_link_inputs = True
    dsl.get_module_hash = hash_with_link_inputs
