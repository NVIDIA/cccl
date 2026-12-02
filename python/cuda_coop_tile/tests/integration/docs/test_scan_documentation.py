# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run the scan calls that the API reference shows and check their results.

The docstrings of ``cuda.coop.tile.scan`` and of the package quote lines from
the kernels in this file. ``test_tile_docs_sources.py`` checks that every
quoted line is still here.
"""

import pytest

from ...backends.tile_python.support.e2e import (
    configure_e2e_environment,
    import_e2e_modules,
)

pytestmark = [
    pytest.mark.backend_tile_python,
    pytest.mark.runtime,
    pytest.mark.gpu,
]


def test_scan_takes_the_mode_and_the_operation_as_arguments(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def scan_kernel(source, results):
        values = ct.load(source, index=(0,), shape=(256,))
        # tile-scan-general-begin
        totals = coop.scan(values, mode="inclusive")
        smallest_before = coop.scan(values, scan_op="min", initial_value=4)
        # tile-scan-general-end
        largest = coop.inclusive_scan(values, methods=("scan_op", "max"))
        ct.store(results, index=(0,), tile=totals)
        ct.store(results, index=(1,), tile=smallest_before)
        ct.store(results, index=(2,), tile=largest)

    source = torch.arange(256, device="cuda", dtype=torch.int32) % 5 + 2
    results = torch.empty(3 * 256, device="cuda", dtype=torch.int32)
    ct.launch(
        torch.cuda.current_stream(), (1, 1, 1), scan_kernel, (source, results)
    )
    torch.cuda.synchronize()

    inclusive_min = source.cummin(dim=0).values
    exclusive_min = torch.cat(
        (torch.full_like(source[:1], 4), inclusive_min[:-1])
    )
    expected = torch.stack(
        (
            source.cumsum(dim=0, dtype=torch.int32),
            torch.minimum(exclusive_min, torch.full_like(source, 4)),
            source.cummax(dim=0).values,
        )
    )
    assert torch.equal(results.reshape(3, 256), expected)


def test_small_tiles_need_a_worker_hint(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    # tile-scan-small-begin
    @ct.kernel(num_worker_warps=1)
    def small_kernel(counts, offsets):
        values = ct.load(counts, index=(0,), shape=(32,))
        ct.store(offsets, index=(0,), tile=coop.exclusive_sum(values))
        # tile-scan-small-end

    counts = torch.arange(32, device="cuda", dtype=torch.int32) % 5
    offsets = torch.empty_like(counts)
    ct.launch(
        torch.cuda.current_stream(), (1, 1, 1), small_kernel, (counts, offsets)
    )
    torch.cuda.synchronize()
    assert torch.equal(
        offsets, counts.cumsum(dim=0, dtype=torch.int32) - counts
    )
