# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run the radix sort and rank calls the documentation shows.

The Radix sort and rank explorer draws what ``tile_reference`` computes for
eight keys. A kernel sorts a tile of 256 keys with the default workers, so
these tests put the explorer's eight keys at the start of a tile of 256,
followed by keys that go after them in every order the explorer offers. They
compare the whole result with the model and its first eight positions with
the row the explorer draws. The other tests check the order of signed,
unsigned and floating-point keys, and that a rank is the position a sort
gives each key.
"""

import struct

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


def _keys_kernel(ct, primitive, with_begin, with_end, descending):
    """A kernel that makes one ``radix_sort_keys`` or ``radix_rank_keys``
    call the way an explorer case prints it.

    A kernel spells out its keywords, so each form of the call is written
    once here. ``descending`` is fixed when the kernel is compiled. The two
    bounds are passed at launch, so one compiled kernel runs every pair of
    bounds of its form.
    """
    if with_begin and with_end and descending:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = primitive(
                keys, begin_bit=begin_bit, end_bit=end_bit, descending=True
            )
            ct.store(out, index=(0,), tile=result)

    elif with_begin and with_end:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = primitive(keys, begin_bit=begin_bit, end_bit=end_bit)
            ct.store(out, index=(0,), tile=result)

    elif with_begin and descending:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = primitive(keys, begin_bit=begin_bit, descending=True)
            ct.store(out, index=(0,), tile=result)

    elif with_begin:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = primitive(keys, begin_bit=begin_bit)
            ct.store(out, index=(0,), tile=result)

    elif with_end and descending:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = primitive(keys, end_bit=end_bit, descending=True)
            ct.store(out, index=(0,), tile=result)

    elif with_end:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = primitive(keys, end_bit=end_bit)
            ct.store(out, index=(0,), tile=result)

    elif descending:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = primitive(keys, descending=True)
            ct.store(out, index=(0,), tile=result)

    else:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            result = primitive(keys)
            ct.store(out, index=(0,), tile=result)

    return kernel


def _pairs_kernel(ct, primitive, with_begin, with_end, descending):
    """The same eight forms for ``radix_sort_pairs``, which also stores the
    values."""
    if with_begin and with_end and descending:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = primitive(
                keys,
                values,
                begin_bit=begin_bit,
                end_bit=end_bit,
                descending=True,
            )
            ct.store(out, index=(0,), tile=result)
            ct.store(extra, index=(0,), tile=result_values)

    elif with_begin and with_end:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = primitive(
                keys, values, begin_bit=begin_bit, end_bit=end_bit
            )
            ct.store(out, index=(0,), tile=result)
            ct.store(extra, index=(0,), tile=result_values)

    elif with_begin and descending:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = primitive(
                keys, values, begin_bit=begin_bit, descending=True
            )
            ct.store(out, index=(0,), tile=result)
            ct.store(extra, index=(0,), tile=result_values)

    elif with_begin:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = primitive(keys, values, begin_bit=begin_bit)
            ct.store(out, index=(0,), tile=result)
            ct.store(extra, index=(0,), tile=result_values)

    elif with_end and descending:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = primitive(
                keys, values, end_bit=end_bit, descending=True
            )
            ct.store(out, index=(0,), tile=result)
            ct.store(extra, index=(0,), tile=result_values)

    elif with_end:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = primitive(keys, values, end_bit=end_bit)
            ct.store(out, index=(0,), tile=result)
            ct.store(extra, index=(0,), tile=result_values)

    elif descending:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = primitive(keys, values, descending=True)
            ct.store(out, index=(0,), tile=result)
            ct.store(extra, index=(0,), tile=result_values)

    else:

        @ct.kernel
        def kernel(key_source, value_source, begin_bit, end_bit, out, extra):
            keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
            values = ct.load(value_source, index=(0,), shape=(ITEMS,))
            result, result_values = primitive(keys, values)
            ct.store(out, index=(0,), tile=result)
            ct.store(extra, index=(0,), tile=result_values)

    return kernel


@pytest.mark.parametrize(
    "function,with_begin,with_end,descending",
    [
        (function, with_begin, with_end, descending)
        for function in cases.RADIX_FUNCTIONS
        for with_begin in (False, True)
        for with_end in (False, True)
        for descending in (False, True)
    ],
    ids=lambda value: str(value),
)
def test_radix_kernel_matches_reference_and_explorer(
    function, with_begin, with_end, descending, monkeypatch
):
    """Every setting of the explorer, one compiled kernel for each form of
    the call.

    The keys after the first eight compare last in every range of bits: 15
    has each of bits 0 to 3 set, for the orders that put the smallest first,
    and 0 has none set, for the orders that put the largest first. Equal
    keys keep their order in the tile, so the first eight positions of a
    sort hold the explorer's eight keys in the order it draws, and the first
    eight ranks are the ranks it draws.
    """
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()
    pairs, ranks = cases.RADIX_FUNCTIONS[function]
    table = cases.radix_sort_rank_table()
    build = _pairs_kernel if pairs else _keys_kernel
    kernel = build(
        ct, getattr(coop, function), with_begin, with_end, descending
    )
    count = len(cases.RADIX_KEYS)
    filler = 0 if descending else 15
    host = [*cases.RADIX_KEYS, *[filler] * (ITEMS - count)]
    # The values after the first eight tell the equal keys apart.
    host_values = [*cases.RADIX_VALUES, *range(1000, 1000 + ITEMS - count)]
    source = torch.tensor(host, dtype=torch.int32, device="cuda")
    values = torch.tensor(host_values, dtype=torch.int32, device="cuda")
    read = {"key_bits": cases.RADIX_KEY_BITS, "kind": "signed"}
    checked = 0
    for settings in cases.settings_of(table, function):
        begin, end, direction = cases._radix_options(settings)
        form = (begin is not None, end is not None, direction)
        if form != (with_begin, with_end, descending):
            continue
        result = torch.full_like(source, -1)
        result_values = torch.full_like(source, -1)
        ct.launch(
            torch.cuda.current_stream(),
            (1, 1, 1),
            kernel,
            (source, values, begin or 0, end or 0, result, result_values),
        )
        torch.cuda.synchronize()
        passed = cases._radix_passed(begin, end, descending)
        case = table["cases"][cases.case_key(function, settings)]
        drawn = case["frames"][0]["cells"]
        if ranks:
            expected = tile_reference.radix_rank_keys(host, **read, **passed)
        elif pairs:
            expected, expected_values = tile_reference.radix_sort_pairs(
                host, host_values, **read, **passed
            )
            moved = result_values.tolist()
            assert moved == expected_values, (function, settings)
            assert moved[:count] == [
                cell["v"] for cell in drawn["result_values"]
            ], (function, settings)
        else:
            expected = tile_reference.radix_sort_keys(host, **read, **passed)
        returned = result.tolist()
        assert returned == expected, (function, settings)
        assert returned[:count] == [cell["v"] for cell in drawn["result"]], (
            function,
            settings,
        )
        checked += 1
    assert checked


def _float32_bits(value: float) -> int:
    """The bits of a float32 value as an int32."""
    return struct.unpack("<i", struct.pack("<f", value))[0]


@pytest.mark.parametrize("kind", tile_reference.RADIX_KINDS)
def test_radix_sort_orders_each_kind_of_key_as_the_reference_says(
    kind, monkeypatch
):
    """Signed keys sort negative first, unsigned keys by their bits, and
    float32 keys by value with ``-nan`` first, ``+nan`` last and the two
    zeros equal."""
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def kernel(source, ascending_out, descending_out):
        keys = ct.load(source, index=(0,), shape=(ITEMS,))
        ascending = coop.radix_sort_keys(keys)
        descending = coop.radix_sort_keys(keys, descending=True)
        ct.store(ascending_out, index=(0,), tile=ascending)
        ct.store(descending_out, index=(0,), tile=descending)

    if kind == "signed":
        key_bits = 32
        host = [(index * 73) % 256 - 128 for index in range(ITEMS)]
        host[0], host[1] = -(2**31), 2**31 - 1
        source = torch.tensor(host, dtype=torch.int32, device="cuda")
    elif kind == "unsigned":
        # Read as int8, the keys from 128 up would be negative.
        key_bits = 8
        host = [(index * 73 + 5) % 256 for index in range(ITEMS)]
        source = torch.tensor(host, dtype=torch.uint8, device="cuda")
    else:
        # The model takes a float32 key as its bits. The first nine are
        # +0, 1, -0, +nan, -inf, -1, -nan, +inf and +0, and the rest are the
        # multiples of 0.25 from -29.75 to 31.75, which hold +0 again. The
        # zeros are equal keys, +0, -0, +0 and +0 in the order of the tile.
        # Both sorts keep that order, and its reverse is another order.
        key_bits = 32
        special = [
            0x00000000,
            0x3F800000,
            0x80000000,
            0x7FC00000,
            0xFF800000,
            0xBF800000,
            0xFFC00000,
            0x7F800000,
            0x00000000,
        ]
        host = [
            *[bits - (1 << 32) if bits >> 31 else bits for bits in special],
            *[
                _float32_bits((index - 128) * 0.25)
                for index in range(len(special), ITEMS)
            ],
        ]
        as_bits = torch.tensor(host, dtype=torch.int32, device="cuda")
        source = as_bits.view(torch.float32)

    ascending = torch.empty_like(source)
    descending = torch.empty_like(source)
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        kernel,
        (source, ascending, descending),
    )
    torch.cuda.synchronize()

    def held(tensor) -> list[int]:
        if kind == "float":
            return tensor.view(torch.int32).tolist()
        return tensor.tolist()

    read = {"key_bits": key_bits, "kind": kind}
    assert held(ascending) == tile_reference.radix_sort_keys(host, **read)
    assert held(descending) == tile_reference.radix_sort_keys(
        host, **read, descending=True
    )
    if kind == "float":
        # The zeros keep the order of the tile in both sorts, so the
        # descending result is another list than the ascending one reversed.
        assert held(descending) != held(ascending)[::-1]
    else:
        assert held(ascending) == sorted(host)


def test_radix_rank_is_the_position_a_sort_gives_each_key(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def kernel(key_source, id_source, sorted_out, ids_out, ranks_out):
        keys = ct.load(key_source, index=(0,), shape=(ITEMS,))
        ids = ct.load(id_source, index=(0,), shape=(ITEMS,))
        by_digit, by_digit_ids = coop.radix_sort_pairs(
            keys, ids, begin_bit=4, end_bit=8
        )
        digit_ranks = coop.radix_rank_keys(keys, begin_bit=4, end_bit=8)
        ct.store(sorted_out, index=(0,), tile=by_digit)
        ct.store(ids_out, index=(0,), tile=by_digit_ids)
        ct.store(ranks_out, index=(0,), tile=digit_ranks)

    ids = torch.arange(ITEMS, device="cuda", dtype=torch.int32)
    # Every key from 0 to 255 once, so 16 keys share each value of bits 4
    # to 7.
    keys = (ids * 37 + 11) % 256
    by_digit = torch.empty_like(keys)
    by_digit_ids = torch.empty_like(keys)
    digit_ranks = torch.empty_like(keys)
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        kernel,
        (keys, ids, by_digit, by_digit_ids, digit_ranks),
    )
    torch.cuda.synchronize()

    host = keys.tolist()
    positions = list(range(ITEMS))
    read = {"key_bits": 32, "kind": "signed", "begin_bit": 4, "end_bit": 8}
    expected, expected_ids = tile_reference.radix_sort_pairs(
        host, positions, **read
    )
    assert by_digit.tolist() == expected
    assert by_digit_ids.tolist() == expected_ids
    ranks = digit_ranks.tolist()
    assert ranks == tile_reference.radix_rank_keys(host, **read)
    # The sort puts the key of position i at position ranks[i].
    assert [expected_ids[rank] for rank in ranks] == positions
