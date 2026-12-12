# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run merge sort kernels and compare them with the reference model.

The Merge sort explorer draws what ``tile_reference`` computes for eight
keys. A kernel with the default workers sorts a tile of 256, so the first
test puts the explorer's eight keys at the end of a tile whose other 248
keys are larger. It compares the kernel's whole result with the same model
on the 256 keys, and the eight smallest keys of that result with the row the
explorer draws.

The other tests run calls that the Merge sort page and the API reference
describe and that ``examples/merge_sort.py`` does not make. A docstring may
quote a line of a kernel in this file, and ``test_tile_docs_sources.py``
checks that a quoted line is still here.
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
DRAWN = len(cases.MERGE_SORT_VALUES)
# The keys and values of the positions before the explorer's eight. Each key
# is larger than every key and every oob_default the explorer offers.
FILLER_KEYS = list(range(100, 100 + ITEMS - DRAWN))
FILLER_VALUES = list(range(1000, 1000 + ITEMS - DRAWN))


def _sort_kernel(ct, coop, function, descending, partial):
    """A kernel that makes one merge sort call.

    The direction is fixed when the kernel is compiled, and so is whether
    the call takes ``valid_items`` and ``oob_default``. Their values arrive
    at launch. A kernel spells out its keywords, so each form of the call
    is written once here.
    """
    pairs = cases.MERGE_SORT_FUNCTIONS[function]

    if pairs and partial:

        @ct.kernel
        def kernel(
            key_source,
            value_source,
            valid_items,
            oob_default,
            sorted_keys,
            sorted_values,
        ):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = coop.merge_sort_pairs(
                keys,
                values,
                descending=descending,
                valid_items=valid_items,
                oob_default=oob_default,
            )
            ct.store(sorted_keys, index=(0,), tile=result)
            ct.store(sorted_values, index=(0,), tile=result_values)

    elif pairs:

        @ct.kernel
        def kernel(
            key_source,
            value_source,
            valid_items,
            oob_default,
            sorted_keys,
            sorted_values,
        ):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = coop.merge_sort_pairs(
                keys, values, descending=descending
            )
            ct.store(sorted_keys, index=(0,), tile=result)
            ct.store(sorted_values, index=(0,), tile=result_values)

    elif partial:

        @ct.kernel
        def kernel(
            key_source,
            value_source,
            valid_items,
            oob_default,
            sorted_keys,
            sorted_values,
        ):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = coop.merge_sort_keys(
                keys,
                descending=descending,
                valid_items=valid_items,
                oob_default=oob_default,
            )
            ct.store(sorted_keys, index=(0,), tile=result)

    else:

        @ct.kernel
        def kernel(
            key_source,
            value_source,
            valid_items,
            oob_default,
            sorted_keys,
            sorted_values,
        ):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = coop.merge_sort_keys(keys, descending=descending)
            ct.store(sorted_keys, index=(0,), tile=result)

    return kernel


def _drawn(case, row):
    """The values of one row in the last frame of an explorer case."""
    return [cell["v"] for cell in case["frames"][-1]["cells"][row]]


@pytest.mark.parametrize(
    "function,descending,partial",
    [
        (function, descending, partial)
        for function in cases.MERGE_SORT_FUNCTIONS
        for descending in (False, True)
        for partial in (False, True)
    ],
    ids=lambda value: str(value),
)
def test_merge_sort_kernel_matches_reference(
    function, descending, partial, monkeypatch
):
    """Every setting of the Merge sort explorer, with ``valid_items`` and
    ``oob_default`` passed at launch, so one compiled kernel runs each pair
    of them.

    The keys of a result are compared position by position. Equal keys may
    come with their values in any order, so the pairs of a result are
    compared as a sorted list.
    """
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()
    pairs = cases.MERGE_SORT_FUNCTIONS[function]
    table = cases.merge_sort_table()
    kernel = _sort_kernel(ct, coop, function, descending, partial)
    host_values = [*FILLER_VALUES, *cases.MERGE_SORT_VALUES]
    value_source = torch.tensor(host_values, dtype=torch.int32, device="cuda")
    # The explorer's keys are the smallest of the tile, so its result is at
    # the end that holds the smallest keys.
    drawn = slice(-DRAWN, None) if descending else slice(0, DRAWN)
    checked = 0
    for settings in cases.settings_of(table, function):
        keys, drawn_descending, valid, oob = cases._merge_sort_options(settings)
        if drawn_descending != descending or (valid is not None) != partial:
            continue
        case = table["cases"][cases.case_key(function, settings)]
        assert max(keys) < FILLER_KEYS[0], settings
        assert oob is None or oob < FILLER_KEYS[0], settings
        host = [*FILLER_KEYS, *keys]
        options = {"descending": descending}
        if partial:
            # The fillers come first and all of them are read, so the
            # positions left out are the ones the explorer leaves out.
            options.update(
                valid_items=len(FILLER_KEYS) + valid, oob_default=oob
            )
        key_source = torch.tensor(host, dtype=torch.int32, device="cuda")
        sorted_keys = torch.full_like(key_source, -1)
        sorted_values = torch.full_like(key_source, -1)
        ct.launch(
            torch.cuda.current_stream(),
            (1, 1, 1),
            kernel,
            (
                key_source,
                value_source,
                options.get("valid_items", 0),
                options.get("oob_default", 0),
                sorted_keys,
                sorted_values,
            ),
        )
        torch.cuda.synchronize()
        result = sorted_keys.tolist()
        expected = tile_reference.merge_sort_keys(host, **options)
        assert result == expected, (function, settings)
        assert result[drawn] == _drawn(case, "result"), (function, settings)
        if pairs:
            carried = sorted_values.tolist()
            expected_pairs = tile_reference.merge_sort_pairs(
                host, host_values, **options
            )
            assert sorted(zip(result, carried)) == sorted(
                zip(*expected_pairs)
            ), (function, settings)
            assert sorted(zip(result[drawn], carried[drawn])) == sorted(
                zip(_drawn(case, "result"), _drawn(case, "result_values"))
            ), (function, settings)
        checked += 1
    assert checked


def test_merge_sort_pairs_orders_distances_and_carries_their_ids(monkeypatch):
    """Keys and values may have different element types."""
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def by_distance_kernel(distance_array, id_array, distances_out, ids_out):
        distances = ct.load(distance_array, index=(0,), shape=(256,))
        ids = ct.load(id_array, index=(0,), shape=(256,))
        nearest_first, their_ids = coop.merge_sort_pairs(distances, ids)
        ct.store(distances_out, index=(0,), tile=nearest_first)
        ct.store(ids_out, index=(0,), tile=their_ids)

    host_ids = list(range(256))
    # 256 different distances, the four smallest at ids 7, 60, 113 and 166.
    host_distances = [(i * 29 + 53) % 256 / 4 for i in host_ids]
    ids = torch.tensor(host_ids, dtype=torch.int32, device="cuda")
    distances = torch.tensor(host_distances, dtype=torch.float32, device="cuda")
    nearest_first = torch.full_like(distances, -1)
    their_ids = torch.full_like(ids, -1)
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        by_distance_kernel,
        (distances, ids, nearest_first, their_ids),
    )
    torch.cuda.synchronize()

    # The distances differ, so each id has one place.
    expected = tile_reference.merge_sort_pairs(host_distances, host_ids)
    assert nearest_first.tolist() == expected[0]
    assert their_ids.tolist() == expected[1]
    assert nearest_first[:4].tolist() == [0.0, 0.25, 0.5, 0.75]
    assert their_ids[:4].tolist() == [7, 60, 113, 166]


def test_merge_sort_takes_32_keys_and_64_with_a_worker_hint(monkeypatch):
    """A tile of 32 keys sorts in any kernel. The length of a longer tile
    is a multiple of the kernel's worker count, which is 128 with CUDA 13.5
    unless the kernel carries a hint, so 64 keys take a hint of one or two
    worker warps."""
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def sort_32_kernel(source, result):
        keys = ct.load(source, index=(0,), shape=(32,))
        ct.store(result, index=(0,), tile=coop.merge_sort_keys(keys))

    @ct.kernel(num_worker_warps=2)
    def sort_64_kernel(source, result):
        keys = ct.load(source, index=(0,), shape=(64,))
        ct.store(result, index=(0,), tile=coop.merge_sort_keys(keys))

    for kernel, items in ((sort_32_kernel, 32), (sort_64_kernel, 64)):
        # Different keys from 0 to 96, in a scattered order.
        host = [i * 73 % 97 for i in range(items)]
        source = torch.tensor(host, dtype=torch.int32, device="cuda")
        result = torch.full_like(source, -1)
        ct.launch(
            torch.cuda.current_stream(), (1, 1, 1), kernel, (source, result)
        )
        torch.cuda.synchronize()
        assert result.tolist() == tile_reference.merge_sort_keys(host), items


def test_merge_sort_leaves_its_inputs_unchanged(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def kept_kernel(scores, ids, sorted_out, ids_out, kept_scores, kept_ids):
        keys = ct.load(scores, index=(0,), shape=(256,))
        values = ct.load(ids, index=(0,), shape=(256,))
        ordered, carried = coop.merge_sort_pairs(
            keys, values, descending=True, valid_items=193, oob_default=-1
        )
        ct.store(sorted_out, index=(0,), tile=ordered)
        ct.store(ids_out, index=(0,), tile=carried)
        # The two tiles are stored after the sort that read them.
        ct.store(kept_scores, index=(0,), tile=keys)
        ct.store(kept_ids, index=(0,), tile=values)

    # Every score from 0 to 255 once, in a scattered order.
    host_scores = [i * 73 % 256 for i in range(256)]
    host_ids = list(range(1000, 1256))
    scores = torch.tensor(host_scores, dtype=torch.int32, device="cuda")
    ids = torch.tensor(host_ids, dtype=torch.int32, device="cuda")
    outputs = [torch.full_like(scores, -7) for _ in range(4)]
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        kept_kernel,
        (scores, ids, *outputs),
    )
    torch.cuda.synchronize()
    ordered, carried, kept_scores, kept_ids = (
        output.tolist() for output in outputs
    )

    assert kept_scores == host_scores
    assert kept_ids == host_ids
    # The scores differ and every padded pair is the same, so each value
    # has one place.
    expected = tile_reference.merge_sort_pairs(
        host_scores, host_ids, descending=True, valid_items=193, oob_default=-1
    )
    assert (ordered, carried) == expected
    assert ordered[:3] == [255, 254, 253] and ordered[193:] == [-1] * 63
    assert carried[:3] == [1007, 1014, 1021] and carried[193:] == [0] * 63


def test_merge_sort_takes_valid_items_from_zero_to_the_length(monkeypatch):
    """One compiled kernel sorts the first 193 keys, all 256 and none.

    With no key read, every position of the result holds ``oob_default``
    and every value is 0.
    """
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def counted_kernel(scores, ids, count, padding, sorted_out, ids_out):
        keys = ct.load(scores, index=(0,), shape=(256,))
        values = ct.load(ids, index=(0,), shape=(256,))
        ordered, carried = coop.merge_sort_pairs(
            keys, values, valid_items=count, oob_default=padding
        )
        ct.store(sorted_out, index=(0,), tile=ordered)
        ct.store(ids_out, index=(0,), tile=carried)

    # Every score from 0 to 255 once, in a scattered order.
    host_scores = [i * 73 % 256 for i in range(256)]
    host_ids = list(range(1000, 1256))
    scores = torch.tensor(host_scores, dtype=torch.int32, device="cuda")
    ids = torch.tensor(host_ids, dtype=torch.int32, device="cuda")
    padding = 2147483647
    for count in (193, 256, 0):
        ordered = torch.full_like(scores, -7)
        carried = torch.full_like(ids, -7)
        ct.launch(
            torch.cuda.current_stream(),
            (1, 1, 1),
            counted_kernel,
            (scores, ids, count, padding, ordered, carried),
        )
        torch.cuda.synchronize()
        expected = tile_reference.merge_sort_pairs(
            host_scores, host_ids, valid_items=count, oob_default=padding
        )
        assert (ordered.tolist(), carried.tolist()) == expected, count
        if count == 0:
            assert ordered.tolist() == [padding] * 256
            assert carried.tolist() == [0] * 256


def test_merge_sort_takes_its_options_through_methods(monkeypatch):
    """``methods`` holds the options as names and values, and a keyword
    replaces the entry of the same name."""
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def methods_kernel(source, results):
        keys = ct.load(source, index=(0,), shape=(256,))
        largest_first = coop.merge_sort_keys(keys, methods=("descending", True))
        first_193 = coop.merge_sort_keys(
            keys,
            methods=("descending", True, "valid_items", 193, "oob_default", -1),
        )
        smallest_first = coop.merge_sort_keys(
            keys, descending=False, methods=("descending", True)
        )
        ct.store(results, index=(0,), tile=largest_first)
        ct.store(results, index=(1,), tile=first_193)
        ct.store(results, index=(2,), tile=smallest_first)

    # Every score from 0 to 255 once, in a scattered order.
    host = [i * 73 % 256 for i in range(256)]
    source = torch.tensor(host, dtype=torch.int32, device="cuda")
    results = torch.full((3 * 256,), -7, dtype=torch.int32, device="cuda")
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        methods_kernel,
        (source, results),
    )
    torch.cuda.synchronize()

    largest_first, first_193, smallest_first = results.reshape(3, 256).tolist()
    assert largest_first == tile_reference.merge_sort_keys(
        host, descending=True
    )
    assert first_193 == tile_reference.merge_sort_keys(
        host, descending=True, valid_items=193, oob_default=-1
    )
    assert smallest_first == tile_reference.merge_sort_keys(host)
