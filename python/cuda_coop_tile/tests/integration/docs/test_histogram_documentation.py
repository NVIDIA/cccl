# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the Histogram explorer's model against kernels, and run the
Histogram calls that no example program makes.

The explorer draws what ``tile_reference.histogram`` counts for a tile of 256
samples. The first test counts those same tiles in a kernel, for every
function, every number of bins and every choice of samples the explorer
offers. The tests after it hold calls that the API reference describes and
``examples/histogram.py`` does not make. ``test_tile_docs_sources.py`` checks
that every line a docstring quotes is a line of that program or of a kernel
in this file.
"""

import pytest

from ...backends.tile_python.support.e2e import (
    configure_e2e_environment,
    import_e2e_modules,
)
from ...support import tile_explorer_cases as cases
from ...support import tile_reference

pytestmark = [
    pytest.mark.backend_tile_python,
    pytest.mark.runtime,
    pytest.mark.gpu,
]

ITEMS = cases.HISTOGRAM_ITEMS

# The number of threads in a kernel must divide the number of bins. A kernel
# that says nothing has too many for 32 or 64 bins, so a kernel that counts
# 256 samples in 32 bins asks for one worker warp, and in 64 bins for two.
_WORKER_WARPS = {32: 1, 64: 2}


def _explorer_calls():
    """Each function and number of bins the explorer offers, once.

    The last item of each entry lists the choices of samples the explorer
    draws for that call.
    """
    table = cases.histogram_table()
    seen = {}
    for function in cases.HISTOGRAM_FUNCTIONS:
        for settings in cases.settings_of(table, function):
            bins, pattern = cases._histogram_options(function, settings)
            patterns = seen.setdefault((function, bins), [])
            if pattern not in patterns:
                patterns.append(pattern)
    return [(*key, patterns) for key, patterns in seen.items()]


def _histogram_kernel(ct, coop, function, bins):
    """A kernel that makes the call an explorer case prints.

    The load fills the positions past the end of the array with zeros, which
    is how the explorer's partly filled tile comes about. The number of bins
    is fixed when the kernel compiles, and so is the number of worker warps.
    """
    warps = _WORKER_WARPS.get(bins)

    if function == "histogram_256":

        @ct.kernel
        def kernel(source, result):
            samples = ct.load(
                source,
                index=(0,),
                shape=(ITEMS,),
                padding_mode=ct.PaddingMode.ZERO,
            )
            counts = coop.histogram_256(samples)
            ct.store(result, index=(0,), tile=counts)

    elif warps is None:

        @ct.kernel
        def kernel(source, result):
            samples = ct.load(
                source,
                index=(0,),
                shape=(ITEMS,),
                padding_mode=ct.PaddingMode.ZERO,
            )
            counts = coop.histogram(samples, bins=bins)
            ct.store(result, index=(0,), tile=counts)

    else:

        @ct.kernel(num_worker_warps=warps)
        def kernel(source, result):
            samples = ct.load(
                source,
                index=(0,),
                shape=(ITEMS,),
                padding_mode=ct.PaddingMode.ZERO,
            )
            counts = coop.histogram(samples, bins=bins)
            ct.store(result, index=(0,), tile=counts)

    return kernel


@pytest.mark.parametrize(
    "function,bins,patterns",
    _explorer_calls(),
    ids=lambda value: str(value),
)
def test_histogram_kernel_matches_reference(
    function, bins, patterns, monkeypatch
):
    """Every setting of the Histogram explorer. The samples are data, so one
    compiled kernel counts each choice of them."""
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()
    kernel = _histogram_kernel(ct, coop, function, bins)
    checked = 0
    for pattern in patterns:
        samples = cases._histogram_samples(pattern, bins)
        # The partly filled tile is loaded from an array of six values. The
        # model is given the zeros that the load supplies.
        held = cases.HISTOGRAM_FIRST if pattern == "padding" else ITEMS
        assert not any(samples[held:])
        source = torch.tensor(samples[:held], dtype=torch.uint8, device="cuda")
        # A result of ``bins`` counts leaves the second half of this array
        # as it was.
        result = torch.full((2 * bins,), -1, dtype=torch.int32, device="cuda")
        ct.launch(
            torch.cuda.current_stream(), (1, 1, 1), kernel, (source, result)
        )
        torch.cuda.synchronize()
        if function == "histogram_256":
            expected = tile_reference.histogram_256(samples)
        else:
            expected = tile_reference.histogram(samples, bins=bins)
        assert result.tolist() == [*expected, *[-1] * bins], (
            function,
            bins,
            pattern,
        )
        checked += 1
    assert checked == len(cases.HISTOGRAM_SAMPLES)


def test_histogram_has_256_bins_when_bins_is_left_out(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def default_bins_kernel(source, counts_out):
        samples = ct.load(source, index=(0,), shape=(256,))
        counts = coop.histogram(samples)
        ct.store(counts_out, index=(0,), tile=counts)

    # Squares repeat some values and leave others out. They reach 249, so
    # fewer than 256 bins would not hold them.
    host = [index * index % 251 for index in range(256)]
    assert max(host) == 249
    source = torch.tensor(host, dtype=torch.uint8, device="cuda")
    counts = torch.full((2 * 256,), -1, dtype=torch.int32, device="cuda")
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        default_bins_kernel,
        (source, counts),
    )
    torch.cuda.synchronize()

    expected = [host.count(value) for value in range(256)]
    assert tile_reference.histogram(host) == expected
    assert counts.tolist() == [*expected, *[-1] * 256]


def test_histogram_takes_an_empty_methods_tuple(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def empty_methods_kernel(source, results):
        samples = ct.load(source, index=(0,), shape=(256,))
        counts = coop.histogram(samples, bins=256, methods=())
        every_byte = coop.histogram_256(samples, methods=())
        ct.store(results, index=(0,), tile=counts)
        ct.store(results, index=(1,), tile=every_byte)

    host = [index * index % 251 for index in range(256)]
    source = torch.tensor(host, dtype=torch.uint8, device="cuda")
    results = torch.full((2 * 256,), -1, dtype=torch.int32, device="cuda")
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        empty_methods_kernel,
        (source, results),
    )
    torch.cuda.synchronize()

    expected = tile_reference.histogram_256(host)
    assert results.tolist() == [*expected, *expected]
