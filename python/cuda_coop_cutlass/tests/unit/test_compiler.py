# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check provider artifacts and finalization with a compiler stub.

The fixture keeps real cache paths and bundle logic but supplies predictable
LTO bytes. Tests distinguish memory hits, disk reuse, corruption, concurrent
publication and failed attempts. Finalization must attach only the current
trace's bundle while retaining user-supplied link libraries. Rendered direct
wrappers omit scratch and barriers; unused storage controls do not change
request identity.
"""

import errno
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest
from cutlass import BFloat16, Float16, Int32
from cutlass.base_dsl.compiler import LinkLibraries, PtxasOptions

from cuda.coop.cutlass._compiler import (
    _bundle,
    _cache,
    _finalize,
    _nvrtc,
    _rendering,
    _state,
)
from cuda.coop.cutlass._lowering._load_store import _CubLoadStoreRequest
from cuda.coop.cutlass._planning import ArgumentBinding, this_block, this_warp
from tests._group_planning import _load_store, _plan

pytestmark = [pytest.mark.unit, pytest.mark.backend_cutlass]


@pytest.fixture
def compilation(monkeypatch, tmp_path):
    """Isolate caches and record native compilation with deterministic bytes.

    The mutable context lets tests vary header or tool identities without
    finding another toolkit. A private disk cache and fresh in-memory state
    prevent earlier tests from satisfying a request before the stub runs.
    """

    monkeypatch.setenv(_cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(_cache, "_SOURCE_CACHE", {})
    monkeypatch.setattr(_cache, "_MANAGED_BUNDLE_PATHS", set())
    state = SimpleNamespace(
        calls=[],
        context=_nvrtc.CompileContext(
            ("/headers",),
            "headers-v1",
            "/toolkit",
            (13, 3),
            "/nvrtc",
            "/builtins",
            (13, 3),
            "/nvjitlink",
            (13, 3),
        ),
    )
    monkeypatch.setattr(
        _nvrtc, "resolve_compile_context", lambda headers: state.context
    )

    def compile_source(source, options):
        state.calls.append((source, options))
        return b"test-lto-ir:" + source.encode()

    monkeypatch.setattr(_nvrtc, "compile_ltoir", compile_source)
    return state


def _compile(source="provider", arch="compute_120"):
    return _bundle.compile_bundle_source(source, arch=arch, required_headers=())


def test_cache_reuses_only_intact_artifacts(compilation):
    path = Path(_compile())
    assert _compile() == str(path)
    assert len(compilation.calls) == 1
    # Clearing the memory cache forces disk reuse; corrupt bytes must rebuild.
    _cache._SOURCE_CACHE.clear()
    assert _compile() == str(path)
    assert len(compilation.calls) == 1
    path.write_bytes(b"damaged-lto")
    assert _compile() == str(path)
    assert len(compilation.calls) == 2
    assert path.read_bytes() == b"test-lto-ir:provider"
    assert str(path) in _cache.managed_bundle_paths()


def test_cache_directory_can_change_after_a_memory_hit(
    compilation, monkeypatch, tmp_path
):
    first = Path(_compile())
    assert _compile() == str(first)
    second_dir = tmp_path / "another-cache"
    monkeypatch.setenv(_cache.CACHE_DIR_ENV, str(second_dir))
    second = Path(_compile())
    assert second.parent == second_dir
    assert second.read_bytes() == first.read_bytes()
    assert len(compilation.calls) == 2
    monkeypatch.setenv(_cache.CACHE_DIR_ENV, str(first.parent))
    assert _compile() == str(first)
    assert len(compilation.calls) == 2


def test_cache_identity_includes_source_target_headers_and_toolkit(compilation):
    paths = {_compile(), _compile("other"), _compile(arch="compute_90")}
    compilation.context = replace(
        compilation.context, header_identity="headers-v2"
    )
    paths.add(_compile())
    compilation.context = replace(
        compilation.context, nvrtc_path="/other-nvrtc"
    )
    paths.add(_compile())
    assert len(paths) == len(compilation.calls) == 5


def test_concurrent_compilation_publishes_one_artifact(compilation):
    with ThreadPoolExecutor(max_workers=4) as executor:
        paths = list(executor.map(lambda _: _compile(), range(12)))
    assert len(set(paths)) == 1
    assert len(compilation.calls) == 1


def test_artifact_lock_closes_interrupted_acquisition(tmp_path, monkeypatch):
    attempts = []

    def interrupt(descriptor, *args):
        attempts.append(descriptor)
        if os.name == "nt" and len(attempts) == 1:
            raise OSError(errno.EDEADLK, "CRT contention timeout")
        raise KeyboardInterrupt

    if os.name == "nt":
        monkeypatch.setattr(_cache.msvcrt, "locking", interrupt)
    else:
        monkeypatch.setattr(_cache.fcntl, "flock", interrupt)
    with pytest.raises(KeyboardInterrupt):
        with _cache.artifact_lock(str(tmp_path / "provider"), scope="test"):
            pytest.fail("acquisition was interrupted")

    (descriptor,) = set(attempts)
    assert descriptor not in _cache._ACTIVE_ARTIFACT_LOCK_FDS
    with pytest.raises(OSError) as error:
        os.fstat(descriptor)
    assert error.value.errno == errno.EBADF


@pytest.mark.skipif(os.name != "nt", reason="Windows CRT byte-range lock")
def test_windows_artifact_lock_waits_after_crt_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv(_cache.CACHE_DIR_ENV, str(tmp_path))
    path = _cache.artifact_path("provider", scope="test")
    lock_path = Path(f"{path}.lock")
    contended = tmp_path / "contended"
    acquire = dedent(
        """
        import errno
        import msvcrt
        import sys
        from pathlib import Path

        # Use the same source checkout or installed wheel as pytest.
        sys.path[:] = sys.argv[3:]
        from cuda.coop.cutlass._compiler import _cache

        locking = msvcrt.locking
        lock_events = []

        def report_timeout(descriptor, mode, size):
            try:
                locking(descriptor, mode, size)
            except OSError as exc:
                if mode == msvcrt.LK_LOCK and exc.errno == errno.EDEADLK:
                    lock_events.append("timeout")
                    Path(sys.argv[2]).touch()
                raise
            if mode == msvcrt.LK_LOCK:
                lock_events.append("acquired")

        msvcrt.locking = report_timeout
        with _cache.artifact_lock(sys.argv[1], scope="test"):
            assert lock_events[-2:] == ["timeout", "acquired"], lock_events
        """
    )
    with lock_path.open("x+b") as holder:
        _cache.msvcrt.locking(holder.fileno(), _cache.msvcrt.LK_NBLCK, 1)
        worker = subprocess.Popen(
            [sys.executable, "-I", "-c", acquire, path, contended, *sys.path]
        )
        try:
            deadline = time.monotonic() + 45
            while not contended.exists():
                assert worker.poll() is None, "contender exited early"
                assert time.monotonic() < deadline, "no CRT timeout signal"
                time.sleep(0.05)
            # A worker using the old protocol can initialize its own lock.
            (tmp_path / "provider.ltoir.lock").write_bytes(b"\0")
            assert lock_path.stat().st_size == 0
            _cache.msvcrt.locking(holder.fileno(), _cache.msvcrt.LK_UNLCK, 1)
            assert worker.wait(timeout=15) == 0
        finally:
            worker.kill()
            worker.wait(timeout=5)


def test_compilation_failure_does_not_poison_retry(compilation, monkeypatch):
    compile_source = _nvrtc.compile_ltoir

    def fail(*args):
        raise RuntimeError("deliberate compiler failure")

    monkeypatch.setattr(_nvrtc, "compile_ltoir", fail)
    with pytest.raises(RuntimeError, match="deliberate compiler failure"):
        _compile()
    assert not list(Path(_cache.configured_cache_dir()).glob("*.ltoir"))
    monkeypatch.setattr(_nvrtc, "compile_ltoir", compile_source)
    assert Path(_compile()).is_file()


def _request(kind="load", **kwargs):
    return _CubLoadStoreRequest(
        _plan(this_block(), _load_store(kind, dtype=Int32, **kwargs)), Int32
    )


def test_direct_provider_has_no_storage_abi_or_barriers():
    load = _request(valid_items=ArgumentBinding.runtime())
    store = _request("store")
    source = _rendering.render_bundle_source([store, load, load])
    assert source.count(f"void {load.symbol_name}(") == 1
    assert source.count(f"void {store.symbol_name}(") == 1
    assert "TempStorage" not in source
    assert "__shared__" not in source
    assert "__syncthreads" not in source
    assert "valid_items < 0 || valid_items > 128" in source


@pytest.mark.parametrize(
    "load_scope, store_scope",
    (("block", "block"), ("warp", "warp"), ("block", "warp")),
)
def test_bundle_includes_only_requested_load_store_headers(
    load_scope, store_scope
):
    groups = {"block": this_block, "warp": this_warp}
    requests = [
        _CubLoadStoreRequest(
            _plan(groups[scope](), _load_store(kind, dtype=Int32)), Int32
        )
        for scope, kind in ((load_scope, "load"), (store_scope, "store"))
    ]
    source = _rendering.render_bundle_source([*requests, requests[0]])
    includes = [
        line for line in source.splitlines() if line.startswith("#include")
    ]
    assert includes == sorted(
        (
            f"#include <cub/{load_scope}/{load_scope}_load.cuh>",
            f"#include <cub/{store_scope}/{store_scope}_store.cuh>",
            "#include <cuda/std/cstdint>",
        )
    )


@pytest.mark.parametrize(
    "dtype, header",
    ((Float16, "cuda_fp16.h"), (BFloat16, "cuda_bf16.h")),
)
@pytest.mark.parametrize("common_pch", (False, True))
def test_bundle_defines_16_bit_floats_before_cub_headers(
    dtype, header, common_pch
):
    requests = [
        _CubLoadStoreRequest(
            _plan(this_block(), _load_store(kind, dtype=dtype)), dtype
        )
        for kind in ("load", "store")
    ]
    includes = [
        line
        for line in _rendering.render_bundle_source(
            requests, common_pch=common_pch
        ).splitlines()
        if line.startswith("#include")
    ]
    assert includes[0] == f"#include <{header}>"
    assert len(includes) == len(set(includes))
    if common_pch:
        assert "#include <cub/block/block_scan.cuh>" in includes
    else:
        assert len(includes) == 4


def test_bit_carried_wrapper_converts_values_only():
    lines = [
        "__half combine(__half lhs, const __half* items, int count) {",
        "  return lhs;",
        "}",
    ]
    wrapped = _rendering.bit_carried_wrapper(lines, "combine")
    assert wrapped == [
        "static __device__ __forceinline__ __half "
        "combine_value(__half lhs, const __half* items, int count) {",
        "  return lhs;",
        "}",
        "unsigned short combine(unsigned short lhs, const __half* items, "
        "int count) {",
        "  return __half_as_ushort(combine_value(__ushort_as_half(lhs), "
        "items, count));",
        "}",
    ]
    void_lines = ["void store(__nv_bfloat16 value, unsigned int rank) {", "}"]
    assert _rendering.bit_carried_wrapper(void_lines, "store")[-3:] == [
        "void store(unsigned short value, unsigned int rank) {",
        "  store_value(__ushort_as_bfloat16(value), rank);",
        "}",
    ]
    pointer_only = ["void load(const __half* items, __half* out) {", "}"]
    assert _rendering.bit_carried_wrapper(pointer_only, "load") == pointer_only


def test_bit_carried_wrapper_rejects_unparsed_signatures():
    lines = ["template <int N> __half sum(__half value) {", "}"]
    with pytest.raises(ValueError, match="cannot parse the signature of sum"):
        _rendering.bit_carried_wrapper(lines, "sum")


def test_storage_free_request_identity_ignores_storage_controls():
    from cuda.coop.cutlass._planning import StorageOwnership

    default = _request()
    explicit = _request(
        storage_ownership=StorageOwnership.CALLER,
        storage_sharing="exclusive",
        storage_size_in_bytes=256,
        storage_alignment=64,
        storage_auto_sync=False,
    )
    assert default == explicit
    assert default.symbol_name == explicit.symbol_name


def test_finalize_preserves_unrelated_session_and_user_link_libraries(
    compilation, monkeypatch
):
    """Keep trace ownership separate from removal of managed link paths.

    An unrelated finalization removes managed bundle paths from the options,
    but must retain the user's library and the pending owner session.
    Only finalizing the owning module consumes that session and links its
    bundle; a repeated hook must not attach it again.
    """

    class Options:
        def __init__(self):
            self.options = {}

    options = Options()
    owned_module, unrelated_module = object(), object()
    session = _state.get_or_create_bundle_session(
        options, trace_module_op=owned_module
    )
    session.add(_request())
    path = _compile()
    options.options[LinkLibraries] = LinkLibraries(
        f"/user/provider.ltoir,{path}"
    )
    dsl = SimpleNamespace(compile_options=options)
    _finalize._trace_finalize_hook(dsl, unrelated_module, "unrelated")
    assert _state.lookup_bundle_session(options) is session
    assert options.options[LinkLibraries].value == "/user/provider.ltoir"
    linked = []
    monkeypatch.setattr(
        _finalize._target, "resolve_nvrtc_arch", lambda *a: "compute_120"
    )
    monkeypatch.setattr(
        _finalize,
        "_attach_link_inputs",
        lambda owner, module, arch, paths: linked.extend(
            (module, path) for path in paths
        ),
    )
    monkeypatch.setattr(
        _finalize._convergence,
        "lower_convergent_provider_calls",
        lambda module, requests: None,
    )
    _finalize._trace_finalize_hook(dsl, owned_module, "owned")
    assert _state.lookup_bundle_session(options) is None
    assert len(linked) == 1
    assert linked[0][0] is owned_module
    assert Path(linked[0][1]).is_file()
    _finalize._trace_finalize_hook(dsl, owned_module, "owned")
    assert len(linked) == 1


@pytest.mark.parametrize(
    ("version", "reported"),
    [((13, 4), r"13\.4"), ((14, 0), r"14\.0")],
)
def test_windows_linker_rejects_an_older_caller_ir_reader(
    monkeypatch, version, reported
):
    from cuda import pathfinder
    from cuda.bindings import nvjitlink
    from cuda.coop.cutlass._compiler import _nvjitlink

    monkeypatch.setattr(
        pathfinder, "load_nvidia_dynamic_lib", lambda name: None
    )
    monkeypatch.setattr(nvjitlink, "version", lambda: version)
    with pytest.raises(RuntimeError, match=rf"13\.5 or newer.*{reported}"):
        _nvjitlink.link_lto(b"", (), "sm_80")


@pytest.mark.parametrize(
    ("ptxas_options", "expected"),
    (
        (
            "--maxrregcount=32 --warn-on-spills",
            ("-Xptxas=--maxrregcount=32", "-Xptxas=--warn-on-spills"),
        ),
        (
            "'--maxrregcount=32 --warn-on-spills'",
            ("-Xptxas=--maxrregcount=32", "-Xptxas=--warn-on-spills"),
        ),
        (
            "'--opt=\"C:\\dir with space\\file\" -v'",
            (r"-Xptxas=--opt=C:\dir with space\file", "-Xptxas=-v"),
        ),
        (
            "--opt='C:\\dir with space\\file' -v",
            (r"-Xptxas=--opt=C:\dir with space\file", "-Xptxas=-v"),
        ),
    ),
)
def test_windows_linker_splits_ptxas_options(
    monkeypatch, ptxas_options, expected
):
    from cuda import pathfinder
    from cuda.bindings import nvjitlink
    from cuda.coop.cutlass._compiler import _nvjitlink

    recorded = []

    def create(count, options):
        assert count == len(options)
        recorded.extend(options)
        return 1

    monkeypatch.setattr(
        pathfinder, "load_nvidia_dynamic_lib", lambda name: None
    )
    monkeypatch.setattr(nvjitlink, "version", lambda: (13, 5))
    monkeypatch.setattr(nvjitlink, "create", create)
    monkeypatch.setattr(nvjitlink, "add_data", lambda *args: None)
    monkeypatch.setattr(nvjitlink, "complete", lambda handle: None)
    monkeypatch.setattr(nvjitlink, "get_linked_cubin_size", lambda handle: 4)
    monkeypatch.setattr(nvjitlink, "get_linked_cubin", lambda handle, buf: None)
    monkeypatch.setattr(nvjitlink, "destroy", lambda handle: None)

    assert (
        _nvjitlink.link_lto(b"", (), "sm_80", ptxas_options=ptxas_options)
        == b"\x00\x00\x00\x00"
    )
    assert tuple(recorded) == (
        "-arch=sm_80",
        "-lto",
        "-nvvm-latest",
        *expected,
    )


def test_windows_linker_checks_the_bytes_passed_to_add_data(
    monkeypatch, tmp_path
):
    from cuda import pathfinder
    from cuda.bindings import nvjitlink
    from cuda.coop.cutlass._compiler import _nvjitlink

    library = tmp_path / "user.ltoir"
    original = b"original input"
    replacement = b"replacement input"
    digest = hashlib.sha256(original).hexdigest()
    paths = ((str(library), digest),)
    added = []
    destroyed = []

    def add_data(handle, kind, buf, size, name):
        if kind == nvjitlink.InputType.ANY:
            library.write_bytes(replacement)
        added.append((name, buf))

    monkeypatch.setattr(
        pathfinder, "load_nvidia_dynamic_lib", lambda name: None
    )
    monkeypatch.setattr(nvjitlink, "version", lambda: (13, 5))
    monkeypatch.setattr(nvjitlink, "create", lambda *args: 1)
    monkeypatch.setattr(nvjitlink, "add_data", add_data)
    monkeypatch.setattr(nvjitlink, "destroy", destroyed.append)
    monkeypatch.setattr(nvjitlink, "complete", lambda handle: None)
    monkeypatch.setattr(nvjitlink, "get_linked_cubin_size", lambda handle: 1)
    monkeypatch.setattr(nvjitlink, "get_linked_cubin", lambda handle, buf: None)

    library.write_bytes(replacement)
    with pytest.raises(
        RuntimeError, match=r"changed since tracing: .*user\.ltoir"
    ):
        _nvjitlink.link_lto(b"caller", paths, "sm_80")
    assert added == [("caller.ltoir", b"caller")]
    assert destroyed == [1]

    library.write_bytes(original)
    assert _nvjitlink.link_lto(b"caller", paths, "sm_80") == bytes(1)
    assert added[-1] == (library.name, original)
    assert destroyed == [1, 1]


@pytest.mark.parametrize("interrupted_hash_setup", [False, True])
def test_windows_link_plan_belongs_to_the_traced_module(
    monkeypatch, tmp_path, interrupted_hash_setup
):
    from cutlass._mlir import ir, passmanager

    from cuda.coop.cutlass._compiler import _windows_pipeline

    scratch = tmp_path / "O'Brien, Temp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    user = tmp_path / "user library.ltoir"
    user.write_bytes(b"external device image")
    bitcode = tmp_path / "user bitcode.bc"
    original_bitcode = b"BC\xc0\xde"
    bitcode.write_bytes(original_bitcode)
    libraries = LinkLibraries(f"{user},{bitcode}")
    options = SimpleNamespace(
        options={LinkLibraries: libraries, PtxasOptions: PtxasOptions("-v")},
        full_cubin_path="final.cubin",
        warnings_as_errors=True,
    )
    compiler = SimpleNamespace(passmanager=passmanager)
    dsl = SimpleNamespace(
        compile_options=options,
        compiler_provider=compiler,
        get_module_hash=str,
    )
    if interrupted_hash_setup:
        compiler.passmanager = _windows_pipeline._PassManagers(passmanager, dsl)
    linked = []

    def record(
        module,
        pipeline,
        paths,
        arch,
        *,
        bitcode_paths,
        cubin_path,
        ptxas_options,
        enable_verifier,
        warnings_as_errors,
    ):
        assert warnings_as_errors
        assert libraries.serialize() not in pipeline
        assert str(bitcode) not in pipeline
        (snapshot,) = scratch.glob("cuda-coop-bitcode-*/*.bc")
        assert bitcode_paths == (snapshot.as_posix(),)
        assert snapshot.as_posix() not in pipeline
        bitcode.write_bytes(b"rebuilt bitcode")
        assert snapshot.read_bytes() == original_bitcode
        assert enable_verifier is False
        assert (arch, cubin_path, ptxas_options) == (
            "sm_120a",
            "final.cubin",
            "-v",
        )
        linked.append((module.operation, paths))

    monkeypatch.setattr(_windows_pipeline, "lower_and_link", record)
    with ir.Context(), ir.Location.unknown():
        first = ir.Module.parse("module {gpu.module @kernels {}}")
        second = ir.Module.parse("module {gpu.module @kernels {}}")
        for module, provider in (
            (first, "first.ltoir"),
            (second, "second.ltoir"),
        ):
            _windows_pipeline.configure_device_link(
                dsl, module, "compute_120a", (provider, str(user))
            )
            module_key = dsl.get_module_hash(module)
            assert hashlib.sha256(user.read_bytes()).hexdigest() in module_key
        passes = "cubin-chip=sm_120a " + libraries.serialize()
        pipeline = compiler.passmanager.PassManager.parse(
            f"builtin.module(cute-to-nvvm{{{passes}}})"
        )
        pipeline.enable_verifier(False)
        user_input = (str(user), hashlib.sha256(user.read_bytes()).hexdigest())
        pipeline.run(second.operation)
        assert not list(scratch.iterdir())
        with pytest.raises(
            RuntimeError, match=r"changed since tracing: .*user bitcode\.bc"
        ):
            pipeline.run(first.operation)
        assert not list(scratch.iterdir())
        bitcode.write_bytes(original_bitcode)
        pipeline.run(first.operation)
        bitcode.write_bytes(original_bitcode)
        assert linked == [
            (second.operation, (user_input, ("second.ltoir", None))),
            (first.operation, (user_input, ("first.ltoir", None))),
        ]
        missing_options = compiler.passmanager.PassManager.parse(
            "builtin.module(cute-to-nvvm{cubin-chip=sm_120a})"
        )
        with pytest.raises(RuntimeError, match="device link options"):
            missing_options.run(first.operation)
        replacement = b"replacement device image"
        user.write_bytes(replacement)
        _windows_pipeline.configure_device_link(
            dsl, first, "compute_120a", ("first.ltoir", str(user))
        )
        module_key = dsl.get_module_hash(first)
        assert hashlib.sha256(replacement).hexdigest() in module_key
