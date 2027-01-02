# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the explorers' reference model against kernels.

The documentation explorers draw what ``tile_reference`` computes for eight
values. A kernel cannot scan a tile that small with the default workers, so
the Scan tests run every function and operation the explorer offers on a
tile of 256 values and compare the kernel's result with the same model. A
reduction takes a tile of any size, so the Reduce tests run the explorer's
own tiles of eight values. The TopK tests put the explorer's eight keys at
the start of a tile of 256, followed by keys that are never selected.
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

ITEMS = 256


def _scan_settings():
    """Each function, operation and starting-value argument, once.

    The last item of each entry lists the starting values the explorer offers
    for that argument.
    """
    table = cases.scan_table()
    seen = {}
    for function, (inclusive, start_name) in cases.SCAN_FUNCTIONS.items():
        for settings in cases.settings_of(table, function):
            scan_op = settings.get("scan_op", "+")
            passed = settings[start_name] != cases.NOT_PASSED
            key = (function, scan_op, start_name if passed else None)
            starts = seen.setdefault(key, [])
            start = int(settings[start_name]) if passed else None
            if start not in starts:
                starts.append(start)
    return [(*key, starts) for key, starts in seen.items()]


def _scan_kernel(ct, coop, function, scan_op, start_name):
    """A kernel that makes the call an explorer case prints.

    A kernel spells out its keywords, so each form of the call is written
    once here.
    """
    primitive = getattr(coop, function)
    named_operation = function.endswith("_scan")

    if not named_operation and start_name is None:

        @ct.kernel
        def kernel(source, start, result):
            values = ct.load(source, index=(0,), shape=(ITEMS,))
            ct.store(result, index=(0,), tile=primitive(values))

    elif not named_operation:

        @ct.kernel
        def kernel(source, start, result):
            values = ct.load(source, index=(0,), shape=(ITEMS,))
            scanned = primitive(values, prefix_value=start)
            ct.store(result, index=(0,), tile=scanned)

    elif start_name is None:

        @ct.kernel
        def kernel(source, start, result):
            values = ct.load(source, index=(0,), shape=(ITEMS,))
            scanned = primitive(values, scan_op=scan_op)
            ct.store(result, index=(0,), tile=scanned)

    elif start_name == "initial_value":

        @ct.kernel
        def kernel(source, start, result):
            values = ct.load(source, index=(0,), shape=(ITEMS,))
            scanned = primitive(values, scan_op=scan_op, initial_value=start)
            ct.store(result, index=(0,), tile=scanned)

    else:

        @ct.kernel
        def kernel(source, start, result):
            values = ct.load(source, index=(0,), shape=(ITEMS,))
            scanned = primitive(values, scan_op=scan_op, prefix_value=start)
            ct.store(result, index=(0,), tile=scanned)

    return kernel


@pytest.mark.parametrize(
    "function,scan_op,start_name,starts",
    _scan_settings(),
    ids=lambda value: str(value),
)
def test_scan_kernel_matches_reference(
    function, scan_op, start_name, starts, monkeypatch
):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()
    inclusive, _ = cases.SCAN_FUNCTIONS[function]
    # Products of 256 values stay within int32 when most of them are one.
    if scan_op == "*":
        host = [2 if index % 37 == 5 else 1 for index in range(ITEMS)]
    else:
        host = [(index * 7) % 5 + 1 for index in range(ITEMS)]
    source = torch.tensor(host, dtype=torch.int32, device="cuda")
    result = torch.empty_like(source)
    kernel = _scan_kernel(ct, coop, function, scan_op, start_name)

    # One compiled kernel takes each starting value the explorer offers.
    for start in starts:
        ct.launch(
            torch.cuda.current_stream(),
            (1, 1, 1),
            kernel,
            (source, 0 if start is None else start, result),
        )
        torch.cuda.synchronize()
        expected = tile_reference.scan(
            host, inclusive=inclusive, scan_op=scan_op, start=start
        )
        assert result.cpu().tolist() == expected, (function, scan_op, start)


def _reduce_cases():
    """The Reduce explorer's cases that differ in what a kernel computes.

    ``sum`` runs every setting. ``reduce`` runs each operation on each tile
    and axis with ``keepdims`` and ``broadcast`` off, because those two shape
    a result the same way for every operation.
    """
    table = cases.reduce_table()
    chosen = []
    for function in cases.REDUCE_FUNCTIONS:
        for settings in cases.settings_of(table, function):
            options = cases._reduce_options(function, settings)
            _, _, keepdims, broadcast, _ = options
            if function == "sum" or not (keepdims or broadcast):
                chosen.append((function, *options))
    return chosen


def _reduce_kernel(
    ct,
    coop,
    function,
    shape,
    axis,
    keepdims,
    broadcast,
    binary_op,
    result_shape,
    stored,
):
    """A kernel that makes one Reduce call, checks that its result has
    ``result_shape`` and stores it at ``stored``. Every option is a value
    fixed when the kernel compiles."""
    origin = (0,) * len(shape)

    if function == "sum":

        @ct.kernel
        def kernel(source, result):
            values = ct.load(source, index=origin, shape=shape)
            reduced = coop.sum(
                values, axis=axis, keepdims=keepdims, broadcast=broadcast
            )
            ct.static_assert(reduced.shape == result_shape)
            ct.store(result, index=stored, tile=reduced)

    else:

        @ct.kernel
        def kernel(source, result):
            values = ct.load(source, index=origin, shape=shape)
            reduced = coop.reduce(
                values,
                axis=axis,
                keepdims=keepdims,
                binary_op=binary_op,
                broadcast=broadcast,
            )
            ct.static_assert(reduced.shape == result_shape)
            ct.store(result, index=stored, tile=reduced)

    return kernel


@pytest.mark.parametrize(
    "function,shape,axis,keepdims,broadcast,binary_op",
    _reduce_cases(),
    ids=lambda value: str(value),
)
def test_reduce_kernel_matches_reference(
    function, shape, axis, keepdims, broadcast, binary_op, monkeypatch
):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()
    expected, result_shape = tile_reference.reduce(
        cases.REDUCE_VALUES,
        shape,
        axis=axis,
        keepdims=keepdims,
        broadcast=broadcast,
        binary_op=binary_op,
    )
    source = torch.tensor(
        cases.REDUCE_VALUES, dtype=torch.int32, device="cuda"
    ).reshape(shape)
    # A result with no axes is one value, which a store writes to one
    # position of an array. The array has a second position that the store
    # leaves alone. A store also takes a result of shape (1,) there, so the
    # kernel asserts the shape of its result.
    stored_shape = result_shape or (2,)
    result = torch.full(stored_shape, -1, dtype=torch.int32, device="cuda")
    kernel = _reduce_kernel(
        ct,
        coop,
        function,
        shape,
        axis,
        keepdims,
        broadcast,
        binary_op,
        result_shape,
        (0,) * len(stored_shape),
    )
    ct.launch(torch.cuda.current_stream(), (1, 1, 1), kernel, (source, result))
    torch.cuda.synchronize()
    if not result_shape:
        expected = [*expected, -1]
    assert result.flatten().tolist() == expected


def _topk_kernel(ct, coop, function, with_valid_items):
    """A kernel that makes one TopK call with counts it receives at launch."""
    primitive = getattr(coop, function)
    pairs = cases.TOPK_FUNCTIONS[function][1]

    if pairs and with_valid_items:

        @ct.kernel
        def kernel(key_source, value_source, k, valid_items, top, top_values):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = primitive(
                keys, values, k=k, valid_items=valid_items
            )
            ct.store(top, index=(0,), tile=result)
            ct.store(top_values, index=(0,), tile=result_values)

    elif pairs:

        @ct.kernel
        def kernel(key_source, value_source, k, valid_items, top, top_values):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = primitive(keys, values, k=k)
            ct.store(top, index=(0,), tile=result)
            ct.store(top_values, index=(0,), tile=result_values)

    elif with_valid_items:

        @ct.kernel
        def kernel(key_source, value_source, k, valid_items, top, top_values):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = primitive(keys, k=k, valid_items=valid_items)
            ct.store(top, index=(0,), tile=result)

    else:

        @ct.kernel
        def kernel(key_source, value_source, k, valid_items, top, top_values):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = primitive(keys, k=k)
            ct.store(top, index=(0,), tile=result)

    return kernel


@pytest.mark.parametrize(
    "function,with_valid_items",
    [
        (function, with_valid_items)
        for function in cases.TOPK_FUNCTIONS
        for with_valid_items in (False, True)
    ],
    ids=lambda value: str(value),
)
def test_topk_kernel_matches_reference(function, with_valid_items, monkeypatch):
    """Every setting of the TopK explorer, with ``k`` and ``valid_items``
    passed at launch, so one compiled kernel runs each of them.

    A selection has no fixed order, so the defined positions are compared
    as a sorted list. Each selected value names the position its key came
    from, which checks that keys keep their values and that no position is
    selected twice.
    """
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()
    largest, pairs = cases.TOPK_FUNCTIONS[function]
    table = cases.topk_table()
    kernel = _topk_kernel(ct, coop, function, with_valid_items)
    ids = torch.arange(ITEMS, dtype=torch.int32, device="cuda")
    checked = 0
    for settings in cases.settings_of(table, function):
        keys, k, valid = cases._topk_options(settings)
        if (valid is not None) != with_valid_items:
            continue
        # The rest of the tile holds keys that lose to every key drawn.
        filler = min(keys) - 1 if largest else max(keys) + 1
        host = [*keys, *[filler] * (ITEMS - len(keys))]
        source = torch.tensor(host, dtype=torch.int32, device="cuda")
        top = torch.full_like(source, -1)
        top_values = torch.full_like(source, -1)
        ct.launch(
            torch.cuda.current_stream(),
            (1, 1, 1),
            kernel,
            (source, ids, k, valid or 0, top, top_values),
        )
        torch.cuda.synchronize()
        count = min(k, len(keys) if valid is None else valid)
        selected = top[:count].tolist()
        expected = tile_reference.topk(
            keys, k=k, largest=largest, valid_items=valid
        )
        assert sorted(selected) == expected, (function, settings)
        if pairs:
            sources = top_values[:count].tolist()
            assert len(set(sources)) == count, (function, settings)
            assert all(
                0 <= position < (valid if valid is not None else len(keys))
                for position in sources
            )
            assert [keys[position] for position in sources] == selected
        checked += 1
    assert checked
