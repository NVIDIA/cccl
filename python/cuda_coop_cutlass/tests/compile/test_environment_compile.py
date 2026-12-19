# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Verify host-only guards and CPU-only toolchain fingerprinting under CuTe."""

from __future__ import annotations

import re

import cutlass
import pytest
from cutlass import cute
from cutlass.base_dsl.compiler import GPUArch
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]


@pytest.mark.parametrize(
    ("name", "helper"),
    [
        ("is_available", coop.is_available),
        ("availability_reason", coop.availability_reason),
        ("resolve_target_arch", coop.resolve_target_arch),
        ("cache_fingerprint", coop.cache_fingerprint),
    ],
)
def test_environment_helpers_reject_calls_inside_active_trace(name, helper):
    @cute.kernel
    def kernel(destination: cute.Pointer):
        helper()
        thread = cute.arch.thread_idx()[0]
        cute.make_tensor(destination, cute.make_layout(32))[thread] = (
            cutlass.Int32(thread)
        )

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    pointer = make_ptr(
        cutlass.Int32, 0, cutlass.AddressSpace.gmem, assumed_align=16
    )
    with pytest.raises(
        Exception, match=f"{name}.*outside an active CuTe trace"
    ):
        cute.compile[(GPUArch("sm_80"),)](launch, pointer)


def test_cache_fingerprint_succeeds_without_gpu(monkeypatch):
    digest = coop.cache_fingerprint()
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert coop.cache_fingerprint() == digest

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    coop.is_available.cache_clear()
    if not coop.is_available():
        reason = coop.availability_reason()
        assert isinstance(reason, str) and reason
        with pytest.raises(RuntimeError):
            coop.resolve_target_arch()
    assert coop.cache_fingerprint() == digest
