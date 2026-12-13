# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile scalar callback signatures and recover from failed final links."""

import subprocess
import sys
import tempfile
from dataclasses import replace
from unittest.mock import patch

import cutlass
import numpy as np
import pytest
from cuda.pathfinder import find_nvidia_binary_utility
from cutlass import cute
from cutlass.base_dsl.common import DSLUserCodeError, get_current_env_manager
from cutlass.base_dsl.compiler import (
    CompilerDiagnosticError,
    DumpDir,
    GPUArch,
    KeepCUBIN,
    LinkLibraries,
    PtxasOptions,
)
from cutlass.compiler import LlvmIrArtifact
from cutlass.cute.ffi import extern
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import CuTeDSL

import cuda.coop.cutlass as coop
from cuda.coop.cutlass._compiler import (
    _bundle,
    _cache,
    _finalize,
    _nvjitlink,
    _nvrtc,
    _windows_pipeline,
)
from tests.runtime_support import device_array

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]


@cute.jit
def _add_one(a, b) -> cutlass.Int32:
    return a + b + 1


def _launcher(callback, dtype=cutlass.Int32):
    @cute.kernel
    def kernel(destination: cute.Pointer):
        thread = cute.arch.thread_idx()[0]
        result = coop.reduce(
            coop.this_block(), dtype(thread), binary_op=callback
        )
        if thread == 0:
            cute.make_tensor(destination, cute.make_layout(1))[0] = result

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    return launch


def _compile(launch, dtype=cutlass.Int32):
    pointer = make_ptr(dtype, 0, cute.AddressSpace.gmem, assumed_align=16)
    return cute.compile[(GPUArch("sm_80"),)](launch, pointer)


@pytest.fixture
def windows_device_link(monkeypatch):
    if sys.platform == "win32":
        return
    if _nvrtc.resolve_compile_context(()).nvjitlink_version < (13, 5):
        pytest.skip(
            "The Windows device linker requires nvJitLink 13.5 or later"
        )
    # Restore the native module hash and pass manager after forcing Windows.
    dsl = CuTeDSL()
    monkeypatch.setattr(dsl, "get_module_hash", dsl.get_module_hash)
    compiler = dsl.compiler_provider
    monkeypatch.setattr(compiler, "passmanager", compiler.passmanager)
    monkeypatch.setattr(
        _finalize,
        "_attach_link_inputs",
        _windows_pipeline.configure_device_link,
    )


@pytest.mark.usefixtures("windows_device_link")
@pytest.mark.parametrize("arch", ("sm_80", "sm_90a"))
def test_windows_device_link_targets(tmp_path, arch):
    callback = coop.compile_operator(_add_one, cutlass.Int32, arch=arch)
    pointer = make_ptr(
        cutlass.Int32, 0, cute.AddressSpace.gmem, assumed_align=16
    )
    options = (
        f"--gpu-arch {arch} --keep-cubin --dump-dir '{tmp_path}' "
        "--ptxas-options '--maxrregcount=32 --warn-on-spills'"
    )
    with patch.object(
        _windows_pipeline,
        "lower_and_link",
        wraps=_windows_pipeline.lower_and_link,
    ) as link:
        cute.compile(_launcher(callback), pointer, options=options)
    link.assert_called_once()
    assert link.call_args.args[3] == arch
    (cubin,) = tmp_path.glob("*.cubin")
    assert arch in cubin.name
    assert cubin.read_bytes().startswith(b"\x7fELF")
    cuobjdump = find_nvidia_binary_utility("cuobjdump")
    if cuobjdump is not None:
        sass = subprocess.check_output(
            [cuobjdump, "--dump-sass", str(cubin)], text=True
        )
        assert f"code for {arch}\n" in sass


@pytest.mark.usefixtures("windows_device_link")
def test_windows_final_link_promotes_register_spills():
    source = """
    extern "C" __global__ void force_spill(volatile int* data) {
        const unsigned int offset = threadIdx.x * 96;
        int values[96];
        #pragma unroll
        for (int i = 0; i < 96; ++i) values[i] = data[offset + i];
        __threadfence_block();
        #pragma unroll
        for (int i = 0; i < 96; ++i) data[offset + i] = values[i] * 3 + 7;
    }
    """
    context = _nvrtc.resolve_compile_context(())
    caller = _nvrtc.compile_ltoir(
        source, _nvrtc.compiler_options(context, "compute_80")
    )
    assert _nvjitlink.link_lto(caller, (), "sm_80", warnings_as_errors=True)
    flags = "--maxrregcount=32"
    assert _nvjitlink.link_lto(caller, (), "sm_80", ptxas_options=flags)
    # A cached ptxas invocation omits diagnostics. Repeat the same link.
    for _ in range(2):
        with pytest.raises(CompilerDiagnosticError, match="spill") as error:
            _nvjitlink.link_lto(
                caller,
                (),
                "sm_80",
                ptxas_options=flags,
                warnings_as_errors=True,
            )
        assert "force_spill" in str(error.value)


@pytest.mark.gpu
@pytest.mark.usefixtures("windows_device_link")
def test_windows_device_link_mixed_libraries(tmp_path, monkeypatch):
    """Run one kernel that calls user bitcode, user LTO and a CCCL scan."""
    callback = coop.compile_operator(_add_one, cutlass.Int32)
    library_dir = tmp_path / "user λ llvm-only=true"
    library_dir.mkdir()
    lto = library_dir / "combine.ltoir"
    lto.write_bytes(callback._ltoir)
    scratch = tmp_path / "O'Brien, Temp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    bitcode = tmp_path / "triple.bc"
    multiply = tmp_path / "multiply.bc"
    multiply.write_bytes(
        LlvmIrArtifact.from_textual_form(
            b"define i32 @multiply(i32 %a, i32 %b) { %p = mul i32 %a, %b "
            b"ret i32 %p }"
        ).get_bitcode()
    )

    def write_bitcode(factor):
        source = (
            "declare i32 @multiply(i32, i32)\n"
            "define i32 @triple(i32 %x) { "
            f"%y = call i32 @multiply(i32 %x, i32 {factor}) ret i32 %y }}"
        )
        bitcode.write_bytes(
            LlvmIrArtifact.from_textual_form(source.encode()).get_bitcode()
        )

    write_bitcode(3)

    @extern(name=callback.symbol)
    def combine(a: cutlass.Int32, b: cutlass.Int32) -> cutlass.Int32: ...

    @extern
    def triple(x: cutlass.Int32) -> cutlass.Int32: ...

    @cute.kernel
    def kernel(destination: cute.Pointer):
        block = coop.this_block()
        thread = block.rank()
        output = cute.make_tensor(destination, cute.make_layout(32))
        value = combine(triple(cutlass.Int32(thread)), cutlass.Int32(0))
        output[thread] = coop.inclusive_scan(block, cutlass.Int32(value))

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    def append_bitcode(dsl, module, name):
        _bundle.append_link_library_attr(module, str(bitcode))
        _bundle.append_link_library_attr(module, str(multiply))

    options = (
        LinkLibraries(str(lto)),
        PtxasOptions("--maxrregcount=32 --warn-on-spills"),
        KeepCUBIN,
        DumpDir(str(tmp_path)),
    )
    result = np.full(32, -1, dtype=np.int32)
    with device_array(result) as dst:
        compiled = cute.compile[options](
            launch, dst, trace_finalize_hooks=append_bitcode
        )
        compiled(dst)
    np.testing.assert_array_equal(result, np.cumsum(3 * np.arange(32) + 1))
    (cubin,) = tmp_path.glob("*.cubin")
    assert cubin.read_bytes().startswith(b"\x7fELF")

    def append_libraries(dsl, module, name):
        append_bitcode(dsl, module, name)
        _bundle.append_link_library_attr(module, str(lto))

    # Direct JIT launches use the module hash. Replacing just the scoped
    # library contents must produce a new result for the same specialization.
    with CuTeDSL().trace_finalize_hooks(append_libraries):
        for factor in (3, 5):
            write_bitcode(factor)
            with device_array(result) as dst:
                launch(dst)
            np.testing.assert_array_equal(
                result, np.cumsum(factor * np.arange(32) + 1)
            )


@pytest.mark.parametrize("failure", ("provider-compile", "final-link"))
def test_failed_compile_or_link_can_retry(monkeypatch, tmp_path, failure):
    callback = coop.compile_operator(_add_one, cutlass.Int32, arch="sm_80")
    launch = _launcher(callback)
    original = _bundle.compile_bundle_source_with_layouts
    attempted = []
    malformed = tmp_path / "invalid-provider.ltoir"
    malformed.write_bytes(b"This is deliberately not NVIDIA LTO-IR.\n")

    def fail_bundle(*args, **kwargs):
        attempted.append(True)
        if failure == "provider-compile":
            raise RuntimeError("injected callback provider compilation failure")
        compilation = original(*args, **kwargs)
        _cache.add_managed_bundle_path(str(malformed))
        return replace(compilation, path=str(malformed))

    with monkeypatch.context() as patch:
        patch.setattr(
            _bundle, "compile_bundle_source_with_layouts", fail_bundle
        )
        with pytest.raises(Exception) as caught:
            _compile(launch)
    assert attempted
    if failure == "provider-compile":
        assert "injected callback provider compilation failure" in str(
            caught.value
        )
    else:
        message = str(caught.value).lower()
        assert any(
            token in message for token in ("link", "lto", "nvvm", "compile")
        ), message
    assert get_current_env_manager() is None
    assert _compile(launch) is not None
    assert get_current_env_manager() is None


def test_callback_dtype_must_match_collective():
    callback = coop.compile_operator(_add_one, cutlass.Int32, arch="sm_80")
    with pytest.raises(Exception, match="dtype|type.*match"):
        _compile(_launcher(callback, cutlass.Float32), cutlass.Float32)


def test_unprepared_callback_is_rejected():
    with pytest.raises(Exception, match="compile_operator|custom callbacks"):
        _compile(_launcher(_add_one))


@pytest.mark.parametrize(
    "signature", ("one-argument", "return-dtype", "return-body")
)
def test_callback_signature_must_be_binary_and_closed(signature):
    @cute.jit
    def unary(a) -> cutlass.Int32:
        return a

    @cute.jit
    def wrong_return(a, b) -> cutlass.Float32:
        return cutlass.Float32(a + b)

    @cute.jit
    def wrong_body(a, b) -> cutlass.Int32:
        return cutlass.Float32(a + b)

    callback = {
        "one-argument": unary,
        "return-dtype": wrong_return,
        "return-body": wrong_body,
    }[signature]
    message = (
        "two|binary|argument"
        if signature == "one-argument"
        else ("return|result|dtype")
    )
    with pytest.raises(Exception, match=message):
        coop.compile_operator(callback, cutlass.Int32, arch="sm_80")
    assert get_current_env_manager() is None


@pytest.mark.parametrize("dtype", (cutlass.Float16, cutlass.BFloat16))
@pytest.mark.parametrize(
    "signature", ("one-argument", "unannotated", "return-dtype", "return-body")
)
def test_16_bit_float_callback_keeps_its_type(dtype, signature):
    """Check the callback signature and result behind the Uint16 ABI."""

    @cute.jit
    def unary(a) -> dtype:
        return a

    @cute.jit
    def unannotated(a, b):
        return a + b

    @cute.jit
    def wrong_return(a, b) -> cutlass.Float32:
        return cutlass.Float32(a + b)

    @cute.jit
    def promoted_body(a, b) -> dtype:
        return cutlass.Float32(a) + cutlass.Float32(b)

    callback = {
        "one-argument": unary,
        "unannotated": unannotated,
        "return-dtype": wrong_return,
        "return-body": promoted_body,
    }[signature]
    message = {
        "one-argument": "two scalar arguments",
        "unannotated": "return annotation of",
        "return-dtype": "return annotation of",
        "return-body": "return value must match",
    }[signature]
    with pytest.raises(TypeError, match=message):
        coop.compile_operator(callback, dtype, arch="sm_80")
    assert get_current_env_manager() is None


class _CallbackTypes:
    Half = cutlass.Float16
    Float16 = cutlass.Float32


def test_16_bit_float_callback_resolves_postponed_annotations():
    @cute.jit
    def valid(a, b) -> "_CallbackTypes.Half":
        return a + b

    @cute.jit
    def invalid(a, b) -> "_CallbackTypes.Float16":
        return a + b

    callback = coop.compile_operator(valid, cutlass.Float16, arch="sm_80")
    assert callback.dtype is cutlass.Float16
    with pytest.raises(TypeError, match="return annotation of Float16"):
        coop.compile_operator(invalid, cutlass.Float16, arch="sm_80")


@pytest.mark.parametrize("dtype", (cutlass.Float16, cutlass.BFloat16))
def test_16_bit_float_callback_requires_jit(dtype):
    def plain(a, b) -> dtype:
        return a + b

    with pytest.raises(TypeError, match=r"@cute\.jit"):
        coop.compile_operator(plain, dtype, arch="sm_80")


def test_callback_architecture_must_match_kernel():
    callback = coop.compile_operator(_add_one, cutlass.Int32, arch="sm_90")
    with pytest.raises(DSLUserCodeError, match="targets.*sm_90|architecture"):
        _compile(_launcher(callback))


@pytest.mark.parametrize(
    "profile, message",
    (("commutative-only", "(?i)commutativ"), ("batched", "reduce_batched")),
)
def test_unsupported_callback_profiles(profile, message):
    callback = coop.compile_operator(_add_one, cutlass.Int32, arch="sm_80")

    @cute.kernel
    def kernel(destination: cute.Pointer):
        if cutlass.const_expr(profile == "commutative-only"):
            coop.reduce(
                coop.this_block(),
                cutlass.Int32(1),
                binary_op=callback,
                algorithm="raking_commutative_only",
            )
        else:
            values = coop.ThreadData(
                1, dtype=cutlass.Int32, values=[cutlass.Int32(1)]
            )
            coop.reduce_batched(coop.this_warp(), values, binary_op=callback)

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    with pytest.raises(Exception, match=message):
        _compile(launch)


def test_callback_preparation_requires_host_context():
    @cute.kernel
    def kernel(destination: cute.Pointer):
        coop.compile_operator(_add_one, cutlass.Int32, arch="sm_80")

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    with pytest.raises(
        Exception, match="outside.*trac|during.*trac|active.*trac|before.*trac"
    ):
        _compile(launch)


@pytest.mark.parametrize("arch", ("sm_nope", "sm_90aa", "compute_90x"))
def test_invalid_callback_arch(arch):
    with pytest.raises(DSLUserCodeError, match="Invalid configured CUDA arch"):
        coop.compile_operator(_add_one, cutlass.Int32, arch=arch)
