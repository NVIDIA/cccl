# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Exercise plain and cooperative JIT launches in one compiler process."""

import os
import subprocess
import sys
from unittest.mock import patch

import cutlass
import numpy as np
import pytest
from cutlass import cute
from cutlass.base_dsl.common import DSLRuntimeError

import cuda.coop.cutlass as coop
from cuda.coop.cutlass._compiler import (
    _finalize,
    _nvrtc,
    _windows_lto,
    _windows_pipeline,
)
from tests.runtime_support import device_array
from tests.support.paths import TESTS_ROOT

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


@cute.kernel
def _plain_kernel(dst: cute.Pointer, offset: cutlass.Constexpr):
    lane = cute.arch.thread_idx()[0]
    cute.make_tensor(dst, cute.make_layout(32))[lane] = cutlass.Int32(
        lane + offset
    )


@cute.jit
def _plain(dst: cute.Pointer, offset: cutlass.Constexpr):
    _plain_kernel(dst, offset).launch(grid=1, block=32)


@cute.kernel
def _scan_kernel(dst: cute.Pointer, offset: cutlass.Constexpr):
    group = coop.this_block()
    lane = group.rank()
    value = coop.inclusive_scan(group, cutlass.Int32(lane + offset))
    cute.make_tensor(dst, cute.make_layout(32))[lane] = value


@cute.jit
def _scan(dst: cute.Pointer, offset: cutlass.Constexpr):
    _scan_kernel(dst, offset).launch(grid=1, block=32)


def _check(launch, offset, expected):
    result = np.full(32, -1, dtype=np.int32)
    with device_array(result) as dst:
        launch(dst, offset)
    np.testing.assert_array_equal(result, expected)


def _run_sequence():
    if sys.platform != "win32":
        # Exercise the Windows link path on Linux GPU CI as well.
        _finalize._attach_link_inputs = _windows_pipeline.configure_device_link

    lanes = np.arange(32, dtype=np.int32)
    native_link = _windows_lto.link_lto
    with (
        patch.object(_windows_lto, "link_lto", wraps=native_link) as link,
        patch.object(
            _windows_pipeline,
            "lower_and_link",
            wraps=_windows_pipeline.lower_and_link,
        ) as lower,
    ):
        _check(_plain, 1, lanes + 1)
        assert link.call_count == 0
        for _ in range(2):
            _check(_scan, 1, np.cumsum(lanes + 1))
            assert link.call_count == 1
        _check(_plain, 2, lanes + 2)
        assert link.call_count == 1

        # Force a cold specialization through the real nvJitLink failure path.
        def reject_caller(caller, *args, **kwargs):
            return native_link(b"invalid caller LTO-IR", *args, **kwargs)

        link.side_effect = reject_caller
        with pytest.raises(DSLRuntimeError, match="nvJitLink could not"):
            _check(_scan, 2, np.cumsum(lanes + 2))
        assert link.call_count == 2
        failed_module = lower.call_args.args[0].operation
        _check(_plain, 3, lanes + 3)
        assert link.call_count == 2
        link.side_effect = None
        _check(_scan, 2, np.cumsum(lanes + 2))
        assert link.call_count == 3
        assert lower.call_args.args[0].operation != failed_module


def test_plain_and_cooperative_compiles_share_one_process(tmp_path):
    if sys.platform != "win32":
        if _nvrtc.resolve_compile_context(()).nvjitlink_version < (13, 4):
            pytest.skip("The Windows device linker requires nvJitLink 13.4+")

    # Start before CuTe initializes its singleton and reads the cache settings.
    env = os.environ.copy()
    env["CUTE_DSL_CACHE_DIR"] = str(tmp_path / "cute")
    env["CUTE_DSL_NO_CACHE"] = "0"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            "-c",
            f"import sys, types; sys.path[:] = {sys.path!r}; "
            "tests = types.ModuleType('tests'); "
            f"tests.__path__ = {[str(TESTS_ROOT)]!r}; "
            "sys.modules['tests'] = tests; "
            "from tests.runtime.test_windows_device_link import _run_sequence; "
            "_run_sequence()",
        ],
        env=env,
        check=True,
        timeout=300,
    )
