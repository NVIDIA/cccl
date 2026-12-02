# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the Adjacent difference and discontinuity explorer against kernels.

The explorer draws what ``tile_reference`` computes for one tile of eight
values or for two tiles of four. A kernel takes no tile that small, so each
test fills tiles of 256 by repeating the explorer's values, launches one
block for each tile and compares what the kernel stores with the same model,
one tile at a time. It then compares the results the explorer draws with the
end of the kernel's tile that has the same neighbors.

Each kernel makes its call as the explorer prints it.
``test_tile_docs_sources.py`` checks that a line a docstring quotes from
these kernels is still here.
"""

import math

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

ITEMS = 256


def _tiles():
    """Tiles of 256 values made from the explorer's two sets of values.

    Each set gives three tiles: one repeats its eight values, and the next
    two repeat its first four and its last four, as the explorer's two tiles
    of four hold them. The tiles follow each other in one array, as the
    explorer draws them: the tile of the first four values of ``runs`` ends
    with the 5 that the tile of its last four begins with.
    """
    tiles = []
    for values in cases.ADJACENT_DISCONTINUITY_VALUES.values():
        for part in (values, values[:4], values[4:]):
            tiles.append(part * (ITEMS // len(part)))
    return tiles


def _expected(function, row, values):
    """What the model returns in ``row`` of ``function`` for one tile."""
    if row == "run_ids":
        heads = tile_reference.discontinuity_flag_heads(values)
        return tile_reference.scan(heads, inclusive=True)
    result = getattr(tile_reference, function)(values)
    if function == "discontinuity_flag_heads_and_tails":
        return result[("heads", "tails").index(row)]
    return result


def _drawn_tiles(function, row):
    """Each tile the explorer draws in ``row`` for ``function``.

    Yields the results drawn for one tile with the number of the tile of
    ``_tiles()`` that repeats the same values.
    """
    table = cases.adjacent_discontinuity_table()
    names = list(cases.ADJACENT_DISCONTINUITY_VALUES)
    for settings in cases.settings_of(table, function):
        case = table["cases"][cases.case_key(function, settings)]
        cells = case["frames"][-1]["cells"]
        if row not in cells:
            continue
        drawn = [cell["v"] for cell in cells[row]]
        first = 3 * names.index(settings["values"])
        if int(settings["tiles"]) == 1:
            yield first, drawn
        else:
            half = len(drawn) // 2
            yield first + 1, drawn[:half]
            yield first + 2, drawn[half:]


def _check(stored, function, row):
    """``stored`` is what a kernel stored in ``row`` of ``function``, as one
    list for each tile of ``_tiles()``.

    Every tile is compared with the model of that tile alone. Then each tile
    the explorer draws is compared with the kernel's tile that repeats its
    values. A result that looks at the value before it is drawn as the
    kernel stores it at the start of a tile, where no value comes before
    position 0. One that looks at the value after it is drawn as the kernel
    stores it at the end of a tile.
    """
    tiles = _tiles()
    assert len(stored) == len(tiles)
    for number, values in enumerate(tiles):
        expected = _expected(function, row, values)
        assert stored[number] == expected, (function, row, number)
    before = row in ("heads", "run_ids") or function.endswith("_left")
    compared = 0
    for number, drawn in _drawn_tiles(function, row):
        count = len(drawn)
        end = stored[number][:count] if before else stored[number][-count:]
        assert end == drawn, (function, row, number)
        compared += 1
    assert compared


def _run(torch, ct, kernel, rows):
    """Launch ``kernel`` with one block for each tile of ``_tiles()``.

    The kernel takes the values and ``rows`` arrays to store into. Returns
    what it stored in each array, as one list for each tile.
    """
    tiles = _tiles()
    host = [value for tile in tiles for value in tile]
    source = torch.tensor(host, dtype=torch.int32, device="cuda")
    # A position the kernel does not store keeps a value no result has.
    results = [torch.full_like(source, -99) for _ in range(rows)]
    ct.launch(
        torch.cuda.current_stream(),
        (len(tiles), 1, 1),
        kernel,
        (source, *results),
    )
    torch.cuda.synchronize()
    return [result.reshape(len(tiles), ITEMS).tolist() for result in results]


def test_subtract_left_kernel_matches_reference(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def left_kernel(source, result):
        tile_index = ct.bid(0)
        values = ct.load(source, index=(tile_index,), shape=(ITEMS,))
        differences = coop.adjacent_difference_subtract_left(values)
        ct.store(result, index=(tile_index,), tile=differences)

    (differences,) = _run(torch, ct, left_kernel, 1)
    _check(differences, "adjacent_difference_subtract_left", "differences")


def test_subtract_right_kernel_matches_reference(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def right_kernel(source, result):
        tile_index = ct.bid(0)
        values = ct.load(source, index=(tile_index,), shape=(ITEMS,))
        differences = coop.adjacent_difference_subtract_right(values)
        ct.store(result, index=(tile_index,), tile=differences)

    (differences,) = _run(torch, ct, right_kernel, 1)
    _check(differences, "adjacent_difference_subtract_right", "differences")


def test_flag_heads_kernel_and_its_run_ids_match_reference(monkeypatch):
    """The head flags, and the run numbers that ``inclusive_sum`` makes of
    them. The numbers start again from 1 in each tile."""
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def run_ids_kernel(source, heads_out, ids_out):
        tile_index = ct.bid(0)
        values = ct.load(source, index=(tile_index,), shape=(ITEMS,))
        heads = coop.discontinuity_flag_heads(values)
        run_ids = coop.inclusive_sum(heads)
        ct.store(heads_out, index=(tile_index,), tile=heads)
        ct.store(ids_out, index=(tile_index,), tile=run_ids)

    heads, run_ids = _run(torch, ct, run_ids_kernel, 2)
    _check(heads, "discontinuity_flag_heads", "heads")
    _check(run_ids, "discontinuity_flag_heads", "run_ids")


def test_flag_tails_kernel_matches_reference(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def tails_kernel(source, result):
        tile_index = ct.bid(0)
        values = ct.load(source, index=(tile_index,), shape=(ITEMS,))
        tails = coop.discontinuity_flag_tails(values)
        ct.store(result, index=(tile_index,), tile=tails)

    (tails,) = _run(torch, ct, tails_kernel, 1)
    _check(tails, "discontinuity_flag_tails", "tails")


def test_flag_heads_and_tails_kernel_matches_reference(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def pair_kernel(source, heads_out, tails_out):
        tile_index = ct.bid(0)
        values = ct.load(source, index=(tile_index,), shape=(ITEMS,))
        heads, tails = coop.discontinuity_flag_heads_and_tails(values)
        ct.store(heads_out, index=(tile_index,), tile=heads)
        ct.store(tails_out, index=(tile_index,), tile=tails)

    heads, tails = _run(torch, ct, pair_kernel, 2)
    _check(heads, "discontinuity_flag_heads_and_tails", "heads")
    _check(tails, "discontinuity_flag_heads_and_tails", "tails")


def _same(stored, expected):
    """Whether two lists hold the same numbers. A NaN equals a NaN here."""
    return len(stored) == len(expected) and all(
        a == b or (a != a and b != b) for a, b in zip(stored, expected)
    )


def test_floating_point_kernel_matches_reference(monkeypatch):
    """The model compares and subtracts as the element type does.

    A NaN differs from every value, itself included, so each NaN is a run of
    its own, and -0.0 equals 0.0. A difference with a NaN is a NaN, and so
    is infinity minus infinity.
    """
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def special_kernel(source, left_out, right_out, heads_out, tails_out):
        values = ct.load(source, index=(0,), shape=(128,))
        left = coop.adjacent_difference_subtract_left(values)
        right = coop.adjacent_difference_subtract_right(values)
        heads, tails = coop.discontinuity_flag_heads_and_tails(values)
        ct.store(left_out, index=(0,), tile=left)
        ct.store(right_out, index=(0,), tile=right)
        ct.store(heads_out, index=(0,), tile=heads)
        ct.store(tails_out, index=(0,), tile=tails)

    nan, inf = math.nan, math.inf
    special = [0.0, -0.0, nan, nan, 1.0, 1.0, inf, inf, -inf, 2.0]
    host = special + [2.0] * (128 - len(special))
    source = torch.tensor(host, dtype=torch.float32, device="cuda")
    left = torch.full_like(source, -99.0)
    right = torch.full_like(source, -99.0)
    heads = torch.full((128,), -99, dtype=torch.int32, device="cuda")
    tails = torch.full_like(heads, -99)
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        special_kernel,
        (source, left, right, heads, tails),
    )
    torch.cuda.synchronize()

    expected_heads, expected_tails = (
        tile_reference.discontinuity_flag_heads_and_tails(host)
    )
    # Written out once, so a model that changes with the kernel still fails.
    assert expected_heads[:10] == [1, 0, 1, 1, 1, 0, 1, 0, 1, 1]
    assert expected_tails[:10] == [0, 1, 1, 1, 0, 1, 0, 1, 1, 0]
    assert heads.tolist() == expected_heads
    assert tails.tolist() == expected_tails
    assert _same(
        left.tolist(), tile_reference.adjacent_difference_subtract_left(host)
    )
    assert _same(
        right.tolist(), tile_reference.adjacent_difference_subtract_right(host)
    )
