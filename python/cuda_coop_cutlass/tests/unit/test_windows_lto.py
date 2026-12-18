# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the CuTe pipeline and image identity required by Windows linking."""

from types import SimpleNamespace

import pytest
from cutlass._mlir import ir, passmanager

from cuda.coop.cutlass._compiler import _windows_lto, _windows_pipeline

pytestmark = [pytest.mark.unit, pytest.mark.backend_cutlass]


@pytest.mark.parametrize(
    "prefix", ("", "lir-to-cute-dsl, ", "lir-to-cute-dsl{enable-pyir=true}, ")
)
def test_windows_accepts_cute_device_and_host_stages(prefix):
    with ir.Context():
        pipeline = (
            f"builtin.module({prefix}cute-to-nvvm{{cubin-chip=sm_120a"
            " enable-cuda-dialect=true cuda-dialect-external-module=true})"
        )
        llvm_only, options, host = _windows_lto._pipeline_stages(pipeline)
        assert llvm_only.startswith(f"builtin.module({prefix}cute-to-nvvm{{")
        assert str(passmanager.PassManager.parse(llvm_only)).endswith(
            "reconcile-unrealized-casts)"
        )
        assert "cubin-triple=nvptx64-nvidia-cuda" in options
        assert str(passmanager.PassManager.parse(host)) == host


@pytest.mark.parametrize("prefix", ("", "lir-to-cute-dsl, "))
@pytest.mark.parametrize(
    ("options", "native"),
    (
        (r"link-libraries='C:\build\llvm-only=true\plugin.ltoir'", False),
        (r'link-libraries="C:\build dir\llvm-only=true\plugin.ltoir"', False),
        ("link-libraries='llvm-only=true' llvm-only=false", False),
        ("llvm-only=true llvm-only=false", False),
        ("llvm-only=true", True),
        ("llvm-only='true' link-libraries='llvm-only=false'", True),
        ("llvm-only=false llvm-only=1", True),
        ("llvm-only={true}", True),
    ),
)
def test_windows_selects_linker_for_binary_pipeline(prefix, options, native):
    with ir.Context():
        pipeline = (
            f"builtin.module({prefix}cute-to-nvvm{{enable-cuda-dialect=true "
            f"{options}}},canonicalize)"
        )
        managers = _windows_pipeline._PassManagers(passmanager, None)
        parsed = managers.parse(pipeline)
        if native:
            assert isinstance(parsed, passmanager.PassManager)
        else:
            assert isinstance(parsed, _windows_pipeline._DeviceLinkPipeline)


@pytest.mark.parametrize(
    "tail",
    (
        "cuda-to-llvm{},cuda-to-binary{},reconcile-unrealized-casts,cuda-error-handling",
        "cuda-to-binary{},cuda-to-binary{},cuda-to-llvm{},reconcile-unrealized-casts,cuda-error-handling",
        "cuda-to-binary{},cuda-to-llvm{},cuda-error-handling",
        "cuda-to-binary{},cuda-to-llvm{},reconcile-unrealized-casts,cuda-error-handling,cse",
    ),
)
def test_windows_rejects_changed_expanded_pipeline(monkeypatch, tail):
    def parse(pipeline):
        if "llvm-only" in pipeline:
            return "builtin.module(cse)"
        return f"builtin.module(cse,{tail})"

    monkeypatch.setattr(
        passmanager, "PassManager", SimpleNamespace(parse=parse)
    )
    with pytest.raises(
        RuntimeError, match="Unsupported CuTe device compilation pipeline"
    ):
        _windows_lto._pipeline_stages("builtin.module(cute-to-nvvm{})")


@pytest.mark.parametrize(
    "arch, spec",
    (
        ("sm_80", "portable, [sm_80]"),
        ("sm_90a", "conditional, [sm_90]"),
        ("sm_100f", "family, [sm_100]"),
        ("sm_121a", "conditional, [sm_121]"),
    ),
)
def test_windows_converts_single_matching_sass_target(arch, spec):
    with ir.Context():
        targets = ir.Attribute.parse(f"[#cuda.compute_target<sass, {spec}>]")
        lto = _windows_lto._caller_target(targets, arch)
        assert str(lto) == f"[#cuda.compute_target<ltoir, {spec}>]"


@pytest.mark.parametrize(
    "targets",
    (
        "[]",
        "[#cuda.compute_target<ptx, conditional, [sm_120]>]",
        "[#cuda.compute_target<sass, conditional, [sm_121]>]",
        "[#cuda.compute_target<sass, portable, [sm_120]>]",
        "[#cuda.compute_target<sass, conditional, [sm_120, sm_121]>]",
        "[#cuda.compute_target<sass, conditional, [sm_120]>, "
        "#cuda.compute_target<ptx, portable, [sm_120]>]",
    ),
)
def test_windows_rejects_unexpected_targets(targets):
    with (
        ir.Context(),
        pytest.raises(RuntimeError, match="one CuTe SASS target for sm_120a"),
    ):
        _windows_lto._caller_target(ir.Attribute.parse(targets), "sm_120a")


def test_windows_matches_binary_by_symbol_and_compute_targets():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        symbol = ir.StringAttr.get("kernels")
        targets = ir.Attribute.parse(
            "[#cuda.compute_target<ltoir, conditional, [sm_120]>]"
        )
        attrs = {"sym_name": symbol, "compute_targets": targets}
        with pytest.raises(RuntimeError, match="one CuTe cuda.binary, found 0"):
            _windows_lto._caller_binary(module, symbol, targets)
        with ir.InsertionPoint(module.body):
            binary = ir.Operation.create("cuda.binary", attributes=attrs)
            assert (
                _windows_lto._caller_binary(module, symbol, targets).operation
                == binary
            )
            with pytest.raises(RuntimeError, match="Expected cuda.binary"):
                _windows_lto._caller_binary(
                    module, ir.StringAttr.get("other"), targets
                )
            with pytest.raises(RuntimeError, match="Expected cuda.binary"):
                _windows_lto._caller_binary(
                    module, symbol, ir.ArrayAttr.get([])
                )
            ir.Operation.create("cuda.binary", attributes=attrs)
            with pytest.raises(
                RuntimeError, match="one CuTe cuda.binary, found 2"
            ):
                _windows_lto._caller_binary(module, symbol, targets)
