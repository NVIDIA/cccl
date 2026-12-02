# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the explorers' reference model against kernels.

The documentation explorers draw what ``tile_reference`` computes for eight
values. A kernel cannot run a tile that small with the default workers, so
these tests run every function and operation the explorer offers on a tile
of 256 values and compare the kernel's result with the same model.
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
