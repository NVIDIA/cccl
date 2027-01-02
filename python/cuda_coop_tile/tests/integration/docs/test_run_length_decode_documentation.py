# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the Run-length decode model against kernels.

The Run-length decode explorer draws what ``tile_reference`` computes for two
tiles of 128 runs and a result of 256 positions, which a kernel can launch as
drawn. The first test runs every setting of the explorer and compares all 256
positions with the same model. The others run the two calls the explorer
prints first, as they are printed, and a call whose lengths are ``uint64``.

The docstring of ``cuda.coop.tile.run_length_decode_with_offsets`` quotes the
second of those two calls and the numbers its test expects.
``test_tile_docs_sources.py`` checks that the quoted line is still here. The
docstring of ``run_length_decode`` quotes ``examples/run_length_decode.py``.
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

RUNS = cases.RUN_LENGTH_DECODE_RUN_ITEMS
ITEMS = cases.RUN_LENGTH_DECODE_ITEMS
# The explorer draws 0 as the value of a run of length zero. A kernel gets
# this value there, so a result that held it would not match the model.
UNUSED = -1
# An offset that no result of these tests holds.
UNSET = 12345


def _decode_kernel(ct, coop, function, with_offset):
    """A kernel that makes one call of the explorer.

    A kernel spells out its keywords, so each form of the call is written
    once here. ``start`` is the ``decoded_window_offset`` of the forms that
    pass one, and it arrives at launch.
    """
    with_offsets = cases.RUN_LENGTH_DECODE_FUNCTIONS[function]

    if with_offsets and with_offset:

        @ct.kernel
        def kernel(value_source, length_source, start, decoded, within):
            run_values = ct.load(value_source, index=(0,), shape=(RUNS,))
            run_lengths = ct.load(length_source, index=(0,), shape=(RUNS,))
            values, offsets = coop.run_length_decode_with_offsets(
                run_values,
                run_lengths,
                decoded_items=256,
                decoded_window_offset=start,
            )
            ct.store(decoded, index=(0,), tile=values)
            ct.store(within, index=(0,), tile=offsets)

    elif with_offsets:

        @ct.kernel
        def kernel(value_source, length_source, start, decoded, within):
            run_values = ct.load(value_source, index=(0,), shape=(RUNS,))
            run_lengths = ct.load(length_source, index=(0,), shape=(RUNS,))
            values, offsets = coop.run_length_decode_with_offsets(
                run_values, run_lengths, decoded_items=256
            )
            ct.store(decoded, index=(0,), tile=values)
            ct.store(within, index=(0,), tile=offsets)

    elif with_offset:

        @ct.kernel
        def kernel(value_source, length_source, start, decoded, within):
            run_values = ct.load(value_source, index=(0,), shape=(RUNS,))
            run_lengths = ct.load(length_source, index=(0,), shape=(RUNS,))
            values = coop.run_length_decode(
                run_values,
                run_lengths,
                decoded_items=256,
                decoded_window_offset=start,
            )
            ct.store(decoded, index=(0,), tile=values)

    else:

        @ct.kernel
        def kernel(value_source, length_source, start, decoded, within):
            run_values = ct.load(value_source, index=(0,), shape=(RUNS,))
            run_lengths = ct.load(length_source, index=(0,), shape=(RUNS,))
            values = coop.run_length_decode(
                run_values, run_lengths, decoded_items=256
            )
            ct.store(decoded, index=(0,), tile=values)

    return kernel


def _run_tiles(torch, run_values, run_lengths, length_type):
    """The two run tiles on the GPU, with ``UNUSED`` in each run of length
    zero."""
    host = [
        value if length else UNUSED
        for value, length in zip(run_values, run_lengths)
    ]
    return (
        torch.tensor(host, dtype=torch.int32, device="cuda"),
        torch.tensor(run_lengths, dtype=length_type, device="cuda"),
    )


def _results(torch, length_type):
    """Two arrays for a result, filled with values that no result holds."""
    return (
        torch.tensor([UNUSED] * ITEMS, dtype=torch.int32, device="cuda"),
        torch.tensor([UNSET] * ITEMS, dtype=length_type, device="cuda"),
    )


@pytest.mark.parametrize(
    "function,with_offset",
    [
        (function, with_offset)
        for function in cases.RUN_LENGTH_DECODE_FUNCTIONS
        for with_offset in (False, True)
    ],
    ids=lambda value: str(value),
)
def test_run_length_decode_kernel_matches_reference(
    function, with_offset, monkeypatch
):
    """Every setting of the explorer, with the offset passed at launch, so
    one compiled kernel runs each offset and each set of runs.

    ``decoded_items`` is fixed when a kernel compiles and is 256 in every
    setting. All 256 positions of each result are compared.
    """
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()
    with_offsets = cases.RUN_LENGTH_DECODE_FUNCTIONS[function]
    table = cases.run_length_decode_table()
    kernel = _decode_kernel(ct, coop, function, with_offset)
    checked = 0
    for settings in cases.settings_of(table, function):
        run_values, run_lengths, offset = cases._rld_options(settings)
        if (offset is not None) != with_offset:
            continue
        start = offset or 0
        value_source, length_source = _run_tiles(
            torch, run_values, run_lengths, torch.uint32
        )
        decoded, within = _results(torch, torch.uint32)
        ct.launch(
            torch.cuda.current_stream(),
            (1, 1, 1),
            kernel,
            (value_source, length_source, start, decoded, within),
        )
        torch.cuda.synchronize()
        values, offsets = tile_reference.run_length_decode_with_offsets(
            run_values,
            run_lengths,
            decoded_items=ITEMS,
            decoded_window_offset=start,
        )
        assert decoded.cpu().tolist() == values, (function, settings)
        if with_offsets:
            assert within.cpu().tolist() == offsets, (function, settings)
        checked += 1
    assert checked


def test_explorer_default_calls_take_the_offset_as_a_number(monkeypatch):
    """The two calls the explorer prints first, with the offset written in
    the kernel, on the runs the explorer draws first."""
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def values_kernel(value_source, length_source, decoded):
        run_values = ct.load(value_source, index=(0,), shape=(128,))
        run_lengths = ct.load(length_source, index=(0,), shape=(128,))
        values = coop.run_length_decode(
            run_values, run_lengths, decoded_items=256, decoded_window_offset=2
        )
        ct.store(decoded, index=(0,), tile=values)

    @ct.kernel
    def offsets_kernel(value_source, length_source, decoded, within):
        run_values = ct.load(value_source, index=(0,), shape=(128,))
        run_lengths = ct.load(length_source, index=(0,), shape=(128,))
        values, offsets = coop.run_length_decode_with_offsets(
            run_values, run_lengths, decoded_items=256, decoded_window_offset=2
        )
        ct.store(decoded, index=(0,), tile=values)
        ct.store(within, index=(0,), tile=offsets)

    # Three runs, 7 7 7 4 9 9, then 125 runs of length zero.
    run_values = [7, 4, 9] + [0] * 125
    run_lengths = [3, 1, 2] + [0] * 125
    value_source, length_source = _run_tiles(
        torch, run_values, run_lengths, torch.uint32
    )
    # The result starts at the third 7. Its last 252 positions hold no
    # item: their value is 0 and their offset is the largest uint32.
    expected = [7, 4, 9, 9] + [0] * 252
    expected_offsets = [2, 0, 0, 1] + [4294967295] * 252
    model = tile_reference.run_length_decode_with_offsets(
        run_values, run_lengths, decoded_items=256, decoded_window_offset=2
    )
    assert model == (expected, expected_offsets)

    decoded, _ = _results(torch, torch.uint32)
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        values_kernel,
        (value_source, length_source, decoded),
    )
    torch.cuda.synchronize()
    assert decoded.cpu().tolist() == expected

    decoded, within = _results(torch, torch.uint32)
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        offsets_kernel,
        (value_source, length_source, decoded, within),
    )
    torch.cuda.synchronize()
    assert decoded.cpu().tolist() == expected
    assert within.cpu().tolist() == expected_offsets


def test_uint64_lengths_take_the_offset_in_a_one_element_tile(monkeypatch):
    """Lengths of ``uint64`` give offsets of ``uint64``, and a position
    without an item gets the largest ``uint64``. The offset is loaded as a
    tile of one element, and one compiled kernel takes each of them."""
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def kernel(value_source, length_source, window, decoded, within):
        run_values = ct.load(value_source, index=(0,), shape=(128,))
        run_lengths = ct.load(length_source, index=(0,), shape=(128,))
        start = ct.load(window, index=(0,), shape=(1,))
        values, offsets = coop.run_length_decode_with_offsets(
            run_values,
            run_lengths,
            decoded_items=256,
            decoded_window_offset=start,
        )
        ct.store(decoded, index=(0,), tile=values)
        ct.store(within, index=(0,), tile=offsets)

    # 120 runs of 1 to 9 items with scattered values, 591 items in all, then
    # 8 runs of length zero.
    run_values = [(index * 37) % 101 + 1 for index in range(128)]
    run_lengths = [index % 9 + 1 if index < 120 else 0 for index in range(128)]
    total = sum(run_lengths)
    value_source, length_source = _run_tiles(
        torch, run_values, run_lengths, torch.uint64
    )
    # The first window, one that crosses the end of the sequence, one that
    # starts at its end, and one far past any uint32.
    for start in (0, 500, total, 1 << 40):
        window = torch.tensor([start], dtype=torch.uint64, device="cuda")
        decoded, within = _results(torch, torch.uint64)
        ct.launch(
            torch.cuda.current_stream(),
            (1, 1, 1),
            kernel,
            (value_source, length_source, window, decoded, within),
        )
        torch.cuda.synchronize()
        values, offsets = tile_reference.run_length_decode_with_offsets(
            run_values,
            run_lengths,
            decoded_items=256,
            decoded_window_offset=start,
            length_bits=64,
        )
        assert decoded.cpu().tolist() == values, start
        assert within.cpu().tolist() == offsets, start
