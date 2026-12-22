# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exercise runtime availability, target resolution and cache fingerprinting."""

from __future__ import annotations

import os
import re
import subprocess
import sys

import numpy as np
import pytest
from cutlass import cute

import cuda.coop.cutlass as coop
from cuda.coop.cutlass import _environment
from tests.runtime_support import device_array, values_for

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@pytest.fixture(autouse=True)
def _isolated_environment_caches():
    _environment._clear_environment_caches()
    yield
    _environment._clear_environment_caches()


def test_environment_example():
    """Probe the active GPU, select its target arch and run a block scan."""

    # cutlass-environment-example-begin
    from cutlass import cute

    import cuda.coop.cutlass as coop

    assert coop.is_available()
    arch = coop.resolve_target_arch()
    fingerprint = coop.cache_fingerprint()

    @cute.kernel
    def prefix_sum_kernel(source: cute.Pointer, destination: cute.Pointer):
        block = coop.this_block()
        values = coop.load(block, source, items_per_thread=2)
        scanned = coop.inclusive_sum(block, values)
        coop.store(block, destination, scanned)

    @cute.jit
    def launch_prefix_sum(source: cute.Pointer, destination: cute.Pointer):
        prefix_sum_kernel(source, destination).launch(grid=1, block=64)

    # cutlass-environment-example-end
    assert coop.availability_reason() is None
    assert arch.startswith("sm_")
    assert re.fullmatch(r"[0-9a-f]{64}", fingerprint)

    values = values_for(np.int32, 128, shift=11)
    output = np.full_like(values, -1)
    with device_array(values) as src, device_array(output) as dst:
        compiled = cute.compile(
            launch_prefix_sum, src, dst, options=f"--gpu-arch {arch}"
        )
        compiled(src, dst)
    np.testing.assert_array_equal(output, values.cumsum(dtype=np.int32))


def test_missing_topk_header_allows_target_and_fingerprint(
    monkeypatch, tmp_path
):
    """A partial CCCL bundle still has an identity and a compiler target."""

    missing = "cub/block/block_topk.cuh"
    for header in _environment._PROBE_HEADERS:
        path = tmp_path / header
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setenv("CUDA_COOP_CUTLASS_CCCL_ROOT", str(tmp_path))
    (tmp_path / missing).unlink()

    assert not coop.is_available()
    assert missing in coop.availability_reason()
    assert coop.resolve_target_arch().startswith("sm_")
    digest = coop.cache_fingerprint()
    assert not coop.is_available()

    (tmp_path / missing).touch()
    assert coop.cache_fingerprint() != digest
    assert coop.is_available()


def test_fresh_process_probes_do_not_create_cuda_context():
    """Verify host probes leave cuCtxGetCurrent null in a fresh interpreter."""

    script = (
        "import cuda.coop.cutlass as coop\n"
        "from cuda.bindings import driver\n"
        "assert coop.is_available() is True\n"
        "assert coop.availability_reason() is None\n"
        "arch = coop.resolve_target_arch()\n"
        "fp = coop.cache_fingerprint()\n"
        "err, ctx = driver.cuCtxGetCurrent()\n"
        "assert err == driver.CUresult.CUDA_SUCCESS\n"
        "assert int(ctx) == 0, f'unexpected active CUDA context: {ctx}'\n"
        "assert arch.startswith('sm_') and len(fp) == 64\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_family_target_fallback_executes_on_blackwell_or_newer(monkeypatch):
    """Verify family-portable sm_<major>0f fallback compiles and runs."""

    cap, err = _environment._query_device_capability_for_ordinal(0)
    assert cap is not None, err
    major, _ = cap
    if major < 10:
        pytest.skip("Family-portable 'f' targets start at SM 10.0")

    real_resolve = _environment._resolve_toolchain_libraries

    def restricted_toolchain(dsl_cuda_version, *, required_headers):
        paths, libs, nvrtc_ver, archs = real_resolve(
            dsl_cuda_version, required_headers=required_headers
        )
        base_arch = major * 10
        filtered = tuple(
            a for a in archs if (a // 10 != major) or (a == base_arch)
        )
        return paths, libs, nvrtc_ver, filtered

    with monkeypatch.context() as patch:
        patch.setattr(
            _environment, "_resolve_toolchain_libraries", restricted_toolchain
        )
        # Simulate a newer minor revision in this GPU's major family.
        patch.setattr(
            _environment,
            "_query_device_capability_for_ordinal",
            lambda ordinal: ((major, 9), ""),
        )
        _environment._clear_environment_caches()
        family_arch = coop.resolve_target_arch()
        assert family_arch == f"sm_{major}0f"
    _environment._clear_environment_caches()

    import cutlass

    @cute.kernel
    def reduce_kernel(source: cute.Pointer, destination: cute.Pointer):
        block = coop.this_block()
        values = coop.load(block, source, items_per_thread=2)
        total = coop.sum(block, values)
        if block.rank() == 0:
            cute.make_tensor(destination, cute.make_layout(1))[0] = total

    @cute.jit
    def launch_reduce(source: cute.Pointer, destination: cute.Pointer):
        reduce_kernel(source, destination).launch(grid=1, block=64)

    values = np.arange(1, 129, dtype=np.int32)
    output = np.zeros(1, dtype=np.int32)
    with device_array(values) as src, device_array(output) as dst:
        compiled = cute.compile(
            launch_reduce, src, dst, options=f"--gpu-arch {family_arch}"
        )
        compiled(src, dst)
    assert int(output[0]) == int(values.sum())
    del cutlass
