# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Strict consumer checks for reduce result types."""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any

import numpy as np
from cutlass import (
    Float32,
    Int32,
    Uint32,
)
from typing_extensions import assert_type

import cuda.coop.cutlass as coop


def check_compiled_operator(
    function: Callable[[Uint32, Uint32], Uint32], scalar: Uint32
) -> None:
    """Accept prepared callbacks without changing reduction result types."""
    compiled = coop.compile_operator(function, Uint32, arch="sm_80")
    assert_type(compiled, coop.DeviceOperator)
    assert_type(
        coop.reduce(coop.this_block(), scalar, binary_op=compiled), Uint32
    )
    assert_type(
        coop.reduce(coop.this_warp(), scalar, binary_op=compiled), Uint32
    )


def check_cutlass_reduce_surface(scalar: Uint32) -> None:
    """Preserve scalar result types for supported Reduce payloads."""
    block = coop.this_block()
    values = coop.ThreadData(items_per_thread=2, dtype=np.int32)
    assert_type(coop.reduce(block, values), np.int32)
    assert_type(coop.sum(block, values), np.int32)
    warp = coop.this_warp()
    logical_warp = warp.group_by(8)
    assert_type(coop.sum(warp, values), np.int32)
    assert_type(coop.reduce(logical_warp, values), np.int32)
    fragment = values.to_register_tensor()
    vector = values.to_tensor_ssa()
    assert_type(coop.sum(block, fragment), Any)
    assert_type(coop.reduce(block, vector), Any)
    assert_type(coop.sum(warp, vector), Any)
    assert_type(coop.reduce(logical_warp, fragment), Any)
    assert_type(coop.reduce(block, scalar, binary_op="max"), Uint32)
    assert_type(coop.sum(block, scalar), Uint32)
    assert_type(coop.reduce(block, scalar, binary_op=operator.add), Uint32)
    assert_type(coop.reduce(block, values, binary_op=np.maximum), np.int32)
    assert_type(coop.sum(block, scalar, valid_items=17), Uint32)
    assert_type(coop.reduce(block, values, algorithm="raking"), np.int32)
    assert_type(
        coop.sum(coop.this_warp().group_by(8), scalar, valid_items=7), Uint32
    )
    scratch = coop.TempStorage(auto_sync=True)
    assert_type(coop.sum(block, values, temp_storage=scratch), np.int32)
    assert_type(
        coop.sum(block, scalar, valid_items=17, temp_storage=scratch), Uint32
    )


def check_warp_pair_reductions(integer: Int32, floating: Float32) -> None:
    pair = coop.this_block().group_by(2, exhaustive=False, first_warp=1)
    ids = (3, 7)
    assert_type(coop.sum(pair, integer, barrier_ids=ids), Int32)
    assert_type(coop.sum(pair, 1.0, barrier_ids=ids), float)
    assert_type(coop.sum(pair, np.float32(1), barrier_ids=ids), np.float32)
    assert_type(
        coop.reduce(pair, integer, binary_op=operator.add, barrier_ids=ids),
        Int32,
    )
    assert_type(
        coop.reduce(pair, floating, binary_op=np.add, barrier_ids=ids),
        Float32,
    )
    assert_type(
        coop.reduce(pair, floating, binary_op=np.maximum, barrier_ids=ids),
        Float32,
    )
    assert_type(
        coop.reduce(pair, floating, binary_op="max", barrier_ids=ids),
        Float32,
    )


def check_thread_sums(integer: Int32, floating: Float32) -> None:
    thread = coop.this_thread()
    values = coop.ThreadData(items_per_thread=2, dtype=np.int32)
    assert_type(coop.sum(thread, values, initial_value=integer), np.int32)
    assert_type(
        coop.reduce(thread, integer, binary_op="sum", initial_value=4), Int32
    )
    assert_type(
        coop.sum(thread, floating, initial_value=np.float32(1)), Float32
    )
    assert_type(coop.reduce(thread, floating, binary_op=np.add), Float32)
    assert_type(coop.reduce(thread, integer, binary_op=operator.add), Int32)
    assert_type(coop.reduce(thread, values.to_tensor_ssa()), Any)
    assert_type(
        coop.sum(
            thread, values, valid_items=None, algorithm=None, temp_storage=None
        ),
        np.int32,
    )
    assert_type(
        coop.reduce(coop.this_block(), floating, initial_value=None), Float32
    )


def check_loaded_thread_sum(source: object, seed: Int32) -> None:
    values = coop.load(coop.this_block(), source, items_per_thread=4)
    assert_type(coop.sum(coop.this_thread(), values, initial_value=seed), Any)
    assert_type(coop.reduce(coop.this_thread(), values), Any)
