# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the Exchange and shuffle explorer's model against kernels.

The explorer draws what ``tile_reference`` computes for a tile that holds 0
to 255. A kernel can launch a tile of that length, so these tests run every
function and argument the explorer offers on the same 256 values and compare
each result with the model.

With CUDA 13.5 a kernel has 128 threads unless it carries a worker hint. An
exchange needs ``block_threads`` threads, and ``shuffle_offset`` and
``shuffle_rotate`` need one thread for each value, so those kernels set the
hint.

The last test runs the forms of ``distance`` that the example program
``examples/exchange_shuffle.py`` does not. A docstring may quote a line of
its kernel, and ``test_tile_docs_sources.py`` checks that a quoted line is
still here.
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

ITEMS = cases.EXCHANGE_SHUFFLE_ITEMS
# The thread count of a kernel with no worker hint.
DEFAULT_THREADS = 128


def _widths():
    """Each ``block_threads`` the explorer offers."""
    table = cases.exchange_shuffle_table()
    return sorted(
        {
            int(settings["block_threads"])
            for function, control in cases.EXCHANGE_SHUFFLE_FUNCTIONS.items()
            if control == "block_threads"
            for settings in cases.settings_of(table, function)
        }
    )


def _distances():
    """Each shuffle that takes a distance, with each distance the explorer
    offers for it. ``None`` is the call that passes no distance."""
    table = cases.exchange_shuffle_table()
    return [
        (function, cases._exchange_shuffle_options(settings).get("distance"))
        for function, control in cases.EXCHANGE_SHUFFLE_FUNCTIONS.items()
        if control == "distance"
        for settings in cases.settings_of(table, function)
    ]


def _exchange_kernel(ct, coop, block_threads):
    """A kernel that makes both exchanges of one tile and stores the tile
    after them. Only a width of 128 compiles with no worker hint."""

    def body(source, blocked_out, striped_out, kept):
        values = ct.load(source, index=(0,), shape=(ITEMS,))
        blocked = coop.exchange_striped_to_blocked(
            values, block_threads=block_threads
        )
        striped = coop.exchange_blocked_to_striped(
            values, block_threads=block_threads
        )
        ct.store(blocked_out, index=(0,), tile=blocked)
        ct.store(striped_out, index=(0,), tile=striped)
        ct.store(kept, index=(0,), tile=values)

    if block_threads == DEFAULT_THREADS:
        return ct.kernel(body)
    return ct.kernel(num_worker_warps=block_threads // 32)(body)


@pytest.mark.parametrize("block_threads", _widths())
def test_exchange_kernel_matches_reference(block_threads, monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()
    host = list(cases.EXCHANGE_SHUFFLE_VALUES)
    source = torch.tensor(host, dtype=torch.int32, device="cuda")
    kernel = _exchange_kernel(ct, coop, block_threads)

    def run(tile):
        outputs = [torch.full_like(source, -1) for _ in range(3)]
        ct.launch(
            torch.cuda.current_stream(), (1, 1, 1), kernel, (tile, *outputs)
        )
        torch.cuda.synchronize()
        return outputs

    to_blocked = tile_reference.exchange_striped_to_blocked
    to_striped = tile_reference.exchange_blocked_to_striped
    width = {"block_threads": block_threads}
    blocked, striped, kept = run(source)
    assert blocked.cpu().tolist() == to_blocked(host, **width)
    assert striped.cpu().tolist() == to_striped(host, **width)
    assert kept.cpu().tolist() == host

    # The same kernel on each result: one exchange undoes the other when
    # both take the same block_threads.
    _, restored, _ = run(blocked)
    assert restored.cpu().tolist() == host
    restored, _, _ = run(striped)
    assert restored.cpu().tolist() == host


def test_shuffle_up_and_down_kernel_matches_reference(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def kernel(source, up_out, down_out, kept):
        values = ct.load(source, index=(0,), shape=(ITEMS,))
        previous = coop.shuffle_up(values)
        following = coop.shuffle_down(values)
        ct.store(up_out, index=(0,), tile=previous)
        ct.store(down_out, index=(0,), tile=following)
        ct.store(kept, index=(0,), tile=values)

    host = list(cases.EXCHANGE_SHUFFLE_VALUES)
    source = torch.tensor(host, dtype=torch.int32, device="cuda")
    up, down, kept = (torch.full_like(source, -1) for _ in range(3))
    ct.launch(
        torch.cuda.current_stream(), (1, 1, 1), kernel, (source, up, down, kept)
    )
    torch.cuda.synchronize()
    assert up.cpu().tolist() == tile_reference.shuffle_up(host)
    assert down.cpu().tolist() == tile_reference.shuffle_down(host)
    assert kept.cpu().tolist() == host


@pytest.mark.parametrize(
    "function,distance", _distances(), ids=lambda value: str(value)
)
def test_shuffle_kernel_with_a_constant_distance_matches_reference(
    function, distance, monkeypatch
):
    """Each call the explorer prints, with the distance written in the
    kernel. A tile of 256 values needs 256 threads."""
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()
    primitive = getattr(coop, function)

    if distance is None:

        @ct.kernel(num_worker_warps=ITEMS // 32)
        def kernel(source, result, kept):
            values = ct.load(source, index=(0,), shape=(ITEMS,))
            ct.store(result, index=(0,), tile=primitive(values))
            ct.store(kept, index=(0,), tile=values)

        expected_options = {}

    else:

        @ct.kernel(num_worker_warps=ITEMS // 32)
        def kernel(source, result, kept):
            values = ct.load(source, index=(0,), shape=(ITEMS,))
            moved = primitive(values, distance=distance)
            ct.store(result, index=(0,), tile=moved)
            ct.store(kept, index=(0,), tile=values)

        expected_options = {"distance": distance}

    host = list(cases.EXCHANGE_SHUFFLE_VALUES)
    source = torch.tensor(host, dtype=torch.int32, device="cuda")
    result = torch.full_like(source, -1)
    kept = torch.full_like(source, -1)
    ct.launch(
        torch.cuda.current_stream(), (1, 1, 1), kernel, (source, result, kept)
    )
    torch.cuda.synchronize()
    expected = getattr(tile_reference, function)(host, **expected_options)
    assert result.cpu().tolist() == expected
    assert kept.cpu().tolist() == host


@pytest.mark.parametrize("function", ["shuffle_offset", "shuffle_rotate"])
def test_shuffle_kernel_with_a_runtime_distance_matches_reference(
    function, monkeypatch
):
    """One compiled kernel takes each distance the explorer offers."""
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()
    primitive = getattr(coop, function)

    @ct.kernel(num_worker_warps=ITEMS // 32)
    def kernel(source, distance, result, kept):
        values = ct.load(source, index=(0,), shape=(ITEMS,))
        moved = primitive(values, distance=distance)
        ct.store(result, index=(0,), tile=moved)
        ct.store(kept, index=(0,), tile=values)

    host = list(cases.EXCHANGE_SHUFFLE_VALUES)
    source = torch.tensor(host, dtype=torch.int32, device="cuda")
    distances = [
        distance
        for name, distance in _distances()
        if name == function and distance is not None
    ]
    assert distances
    for distance in distances:
        result = torch.full_like(source, -1)
        kept = torch.full_like(source, -1)
        ct.launch(
            torch.cuda.current_stream(),
            (1, 1, 1),
            kernel,
            (source, distance, result, kept),
        )
        torch.cuda.synchronize()
        expected = getattr(tile_reference, function)(host, distance=distance)
        assert result.cpu().tolist() == expected, (function, distance)
        assert kept.cpu().tolist() == host, (function, distance)


def test_shuffle_distance_is_a_runtime_value_a_tile_or_left_out(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def distance_kernel(source, distance, step_array, results):
        values = ct.load(source, index=(0,), shape=(128,))
        steps = ct.load(step_array, index=(0,), shape=(1,))
        shifted = coop.shuffle_offset(values, distance=distance)
        rotated = coop.shuffle_rotate(values, distance=steps)
        next_values = coop.shuffle_offset(values)
        turned = coop.shuffle_rotate(values)
        ct.store(results, index=(0,), tile=shifted)
        ct.store(results, index=(1,), tile=rotated)
        ct.store(results, index=(2,), tile=next_values)
        ct.store(results, index=(3,), tile=turned)
        ct.store(results, index=(4,), tile=values)

    # 128 different values, none of them its own position.
    host = [(index * 37) % 128 + 1000 for index in range(128)]
    source = torch.tensor(host, dtype=torch.int32, device="cuda")
    step_array = torch.tensor([7], dtype=torch.int32, device="cuda")
    results = torch.full((5 * 128,), -1, dtype=torch.int32, device="cuda")
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        distance_kernel,
        (source, -5, step_array, results),
    )
    torch.cuda.synchronize()
    shifted, rotated, next_values, turned, kept = results.reshape(
        5, 128
    ).tolist()
    assert shifted == tile_reference.shuffle_offset(host, distance=-5)
    assert rotated == tile_reference.shuffle_rotate(host, distance=7)
    # A call that passes no distance uses 1.
    assert next_values == tile_reference.shuffle_offset(host, distance=1)
    assert next_values == tile_reference.shuffle_down(host)
    assert turned == tile_reference.shuffle_rotate(host, distance=1)
    assert kept == host
