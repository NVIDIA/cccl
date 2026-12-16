# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check Load result ownership and argument choices before compilation."""

from copy import copy
from importlib import import_module

import ml_dtypes
import numpy as np
import pytest
from cutlass import Int32, cute
from cutlass._mlir import ir

import cuda.coop.cutlass as coop
from cuda.coop.cutlass._compiler import _launch
from cuda.coop.cutlass._planning import LaunchFacts
from cuda.coop.cutlass._planning.block import _common

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]


@pytest.fixture
def block_launch(monkeypatch):
    monkeypatch.setattr(
        _launch, "current_kernel_launch_facts", lambda: LaunchFacts((64, 1, 1))
    )


@pytest.mark.parametrize("value", (np.inf, -np.inf, np.nan))
def test_nonfinite_bfloat16_default(block_launch, value):
    with pytest.raises(ValueError, match="oob_default must be finite"):
        coop.load(
            coop.this_block(),
            object(),
            items_per_thread=1,
            valid_items=31,
            oob_default=ml_dtypes.bfloat16(value),
        )


@pytest.mark.parametrize(
    "group,width",
    [
        (coop.this_block(), 64),
        (coop.this_warp(), 32),
        (coop.this_warp().group_by(8), 8),
    ],
)
def test_load_rejects_oversized_tile_before_allocation(
    monkeypatch, block_launch, group, width
):
    movement = import_module("cuda.coop.cutlass._group_load_store")

    def unexpected_allocation(*args, **kwargs):
        pytest.fail("allocated output before checking the tile size")

    monkeypatch.setattr(movement, "ThreadData", unexpected_allocation)
    with pytest.raises(ValueError, match="tile size must fit a signed 32-bit"):
        coop.load(group, object(), items_per_thread=(1 << 31) // width)


@pytest.mark.parametrize("kind", ("oversized", "memory", "structural"))
def test_store_rejects_unusable_payload_before_reading_it(block_launch, kind):
    class Unread:
        items_per_thread = 2
        dtype = np.int32

        def __len__(self):
            pytest.fail("read the length of a rejected payload")

        def __getitem__(self, index):
            pytest.fail("read an item of a rejected payload")

    if kind == "oversized":
        # A payload whose items were never allocated: the tile-size check
        # must reject it before anything reads them.
        payload = coop.ThreadData.__new__(coop.ThreadData)
        payload.items_per_thread = (1 << 31) // 64
        error, message = ValueError, "tile size must fit a signed 32-bit"
    elif kind == "memory":
        payload = Unread()
        payload.memspace = "global"
        error, message = TypeError, "group-first load"
    else:
        payload = Unread()
        error, message = TypeError, "ThreadData.from_values"
    with pytest.raises(error, match=message):
        coop.store(coop.this_block(), object(), payload)


@pytest.mark.parametrize("form", ("register_tensor", "tensor_ssa"))
def test_store_checks_cute_tile_before_reading_items(
    monkeypatch, block_launch, form
):
    # Exercise the overflow path with a small native payload.
    monkeypatch.setattr(_common, "_MAX_TILE_ITEMS", 64)

    def unexpected_read(*args, **kwargs):
        pytest.fail("read a CuTe item before checking the tile size")

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            tensor = cute.make_rmem_tensor(2, Int32)
            value = tensor.load() if form == "tensor_ssa" else tensor
            monkeypatch.setattr(type(value), "__getitem__", unexpected_read)
            with pytest.raises(ValueError, match="tile size must fit"):
                coop.store(coop.this_block(), object(), value)


@pytest.mark.parametrize("items_per_thread", (1, 4))
@pytest.mark.parametrize("alignment", (None, np.int64(1), 128))
def test_load_result_ownership(
    monkeypatch, block_launch, items_per_thread, alignment
):
    """Fresh results preserve dtype, alignment, and independent ownership.

    The provider spy isolates facade behavior from memory access and code
    generation, which are covered by the runtime movement tests.
    """

    lowering = import_module("cuda.coop.cutlass._lowering._load_store")
    calls = []

    def provider_load(**kwargs):
        output = kwargs["output"]
        calls.append(output)
        output.dtype = np.int32
        for item, value in enumerate(kwargs["source"]):
            output[item] = np.int32(value)

    monkeypatch.setattr(lowering, "provider_load", provider_load)
    source = list(range(items_per_thread))
    group = coop.this_block()
    original = coop.load(
        group,
        source,
        items_per_thread=items_per_thread,
        alignment=alignment,
    )
    assert isinstance(original, coop.ThreadData)
    assert original.items_per_thread == items_per_thread
    assert original.dtype is np.int32
    assert original.alignment == alignment
    assert copy(original).alignment == alignment
    alias = original
    updated = [value + 10 for value in source]
    original = coop.load(group, updated, items_per_thread=items_per_thread)
    assert original is not alias
    assert list(alias) == source
    assert list(original) == updated

    assert calls == [alias, original]


@pytest.mark.parametrize("dtype", (None, np.uint32))
def test_declared_dtype_reaches_the_providers(monkeypatch, block_launch, dtype):
    """Forward the memory dtype declaration unchanged to both providers."""

    lowering = import_module("cuda.coop.cutlass._lowering._load_store")
    declared = []
    for name in ("provider_load", "provider_store"):
        monkeypatch.setattr(
            lowering, name, lambda **kwargs: declared.append(kwargs["dtype"])
        )
    group = coop.this_block()
    if dtype is None:
        payload = coop.load(group, object(), items_per_thread=1)
        payload[0] = 1  # The spy provider assigns nothing.
        coop.store(group, object(), payload)
    else:
        payload = coop.load(group, object(), items_per_thread=1, dtype=dtype)
        payload[0] = 1
        coop.store(group, object(), payload, dtype=dtype)
    assert declared == [dtype, dtype]


def test_load_requires_explicit_extent_and_rejects_output():
    group = coop.this_block()
    with pytest.raises(TypeError, match="items_per_thread"):
        coop.load(group, object())
    with pytest.raises(TypeError):
        coop.load(group, object(), coop.ThreadData(1), items_per_thread=1)
    for count, error in (
        (True, TypeError),
        (1.5, TypeError),
        (0, ValueError),
        (-1, ValueError),
    ):
        with pytest.raises(error, match="items_per_thread"):
            coop.load(group, object(), items_per_thread=count)


@pytest.mark.parametrize(
    "alignment,error",
    (
        (True, TypeError),
        (1.5, TypeError),
        (0, ValueError),
        (-8, ValueError),
        (3, ValueError),
    ),
)
def test_load_alignment_invalid(alignment, error):
    with pytest.raises(error, match="alignment"):
        coop.load(
            coop.this_block(), object(), items_per_thread=1, alignment=alignment
        )
