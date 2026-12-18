# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile every payload-reading primitive with each accepted input form.

A primitive reads a payload argument given as a ThreadData, a CuTe TensorSSA
or a CuTe register tensor. Other indexable objects are rejected while the
kernel is traced, before any item is read. The kernels compile for SM80
without a launch.
"""

import cutlass
import pytest
from cutlass import cute
from cutlass.base_dsl.compiler import GPUArch
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]


class _Unread:
    """The removed structural form, which must be rejected unread."""

    items_per_thread = 2
    dtype = cutlass.Int32

    def __len__(self):
        raise AssertionError("read the length of a rejected payload")

    def __getitem__(self, index):
        raise AssertionError("read an item of a rejected payload")


def _call(primitive, block, destination, value, convert):
    """Call one primitive, converting every payload argument with convert."""

    ones = coop.ThreadData.from_values(
        cutlass.Int32(1), cutlass.Int32(1), dtype=cutlass.Int32
    )
    if primitive == "store":
        coop.store(block, destination, value)
    elif primitive == "exchange":
        coop.exchange(block, value)
    elif primitive == "exchange_scatter":
        coop.exchange(
            block,
            value,
            mode="scatter_to_striped_flagged",
            ranks=convert(ones),
            valid_flags=convert(ones),
        )
    elif primitive == "shuffle":
        coop.shuffle(block, value, mode="down")
    elif primitive == "scan":
        coop.inclusive_sum(block, value)
    elif primitive == "reduce":
        coop.sum(block, value)
    elif primitive == "reduce_batched":
        coop.reduce_batched(coop.this_warp(), value, binary_op="+")
    elif primitive == "histogram":
        coop.histogram(block, value, bins=4)
    elif primitive == "merge_sort":
        coop.merge_sort_pairs(block, value, value)
    elif primitive == "adjacent_difference":
        coop.adjacent_difference(block, value)
    elif primitive == "discontinuity":
        coop.discontinuity(block, value)
    elif primitive == "radix_sort":
        coop.radix_sort_pairs(block, value, value)
    elif primitive == "radix_rank":
        coop.radix_rank_keys(block, value)
    elif primitive == "run_length":
        coop.run_length_decode(
            block, value, convert(ones), decoded_items_per_thread=2
        )
    elif primitive == "topk":
        coop.topk_min_pairs(block, value, value, k=1)
    else:
        raise AssertionError(primitive)


_PRIMITIVES = (
    "store",
    "exchange",
    "exchange_scatter",
    "shuffle",
    "scan",
    "reduce",
    "reduce_batched",
    "histogram",
    "merge_sort",
    "adjacent_difference",
    "discontinuity",
    "radix_sort",
    "radix_rank",
    "run_length",
    "topk",
)


def _convert(payload, form, destination):
    if cutlass.const_expr(form == "thread_data"):
        return payload
    if cutlass.const_expr(form == "tensor_ssa"):
        return payload.to_tensor_ssa()
    if cutlass.const_expr(form == "register_tensor"):
        return payload.to_register_tensor()
    if cutlass.const_expr(form == "global_tensor"):
        return cute.make_tensor(destination, cute.make_layout(2))
    if cutlass.const_expr(form == "structural"):
        return _Unread()
    if cutlass.const_expr(form == "tuple"):
        return tuple(payload)
    if cutlass.const_expr(form == "vector"):
        from cutlass import Vector

        return Vector.from_elements(list(payload), cutlass.Int32)
    raise AssertionError(form)


def _compile(primitive, form, *, in_loop=False):
    @cute.kernel
    def kernel(destination: cute.Pointer, trips: cutlass.Int32):
        block = coop.this_block()
        item = cutlass.Int32(cute.arch.thread_idx()[0])
        payload = coop.ThreadData.from_values(
            item, item + cutlass.Int32(1), dtype=cutlass.Int32
        )
        value = _convert(payload, form, destination)

        def convert(other):
            return _convert(other, form, destination)

        if cutlass.const_expr(in_loop):
            # The argument is made before the runtime loop and read inside.
            for _ in cutlass.range(trips):
                _call(primitive, block, destination, value, convert)
        else:
            _call(primitive, block, destination, value, convert)

    @cute.jit
    def launch(destination: cute.Pointer, trips: cutlass.Int32):
        kernel(destination, trips).launch(grid=1, block=64)

    pointer = make_ptr(cutlass.Int32, 0, cute.AddressSpace.gmem)
    cute.compile[(GPUArch("sm_80"),)](launch, pointer, cutlass.Int32(2))


@pytest.mark.parametrize(
    "form", ("thread_data", "tensor_ssa", "register_tensor")
)
@pytest.mark.parametrize("primitive", _PRIMITIVES)
def test_accepted_payload_forms(primitive, form):
    _compile(primitive, form)


@pytest.mark.parametrize("primitive", _PRIMITIVES)
def test_structural_payload_is_rejected_unread(primitive):
    with pytest.raises(TypeError, match="ThreadData.from_values"):
        _compile(primitive, "structural")


@pytest.mark.parametrize("primitive", ("merge_sort", "topk", "exchange"))
def test_tuple_of_items_is_rejected(primitive):
    with pytest.raises(TypeError, match="got tuple"):
        _compile(primitive, "tuple")


@pytest.mark.parametrize(
    "primitive", ("store", "scan", "reduce", "exchange", "merge_sort")
)
def test_cutlass_vector_is_rejected(primitive):
    with pytest.raises(TypeError, match="got Vector.*ThreadData.from_values"):
        _compile(primitive, "vector")


@pytest.mark.parametrize("primitive", ("store", "scan", "merge_sort"))
def test_global_tensor_asks_for_a_load(primitive):
    with pytest.raises(TypeError, match="group-first load"):
        _compile(primitive, "global_tensor")


@pytest.mark.parametrize(
    "form", ("thread_data", "tensor_ssa", "register_tensor")
)
@pytest.mark.parametrize(
    "primitive", ("scan", "exchange_scatter", "merge_sort", "run_length")
)
def test_argument_made_before_a_runtime_loop(primitive, form):
    _compile(primitive, form, in_loop=True)
