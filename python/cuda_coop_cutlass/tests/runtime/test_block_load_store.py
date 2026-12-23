# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check block movement against explicit indexing and host-side references.

Load and Store each have an independent direct-layout case: ordinary CuTe
indexing performs the opposite half of the copy. Partial tiles, runtime
controls and multidimensional blocks exercise address calculations. Final
linked-cubin checks require global loads and stores and reject out-of-line
calls, local or shared memory accesses, and barriers in this kernel.
"""

import importlib.util
import math
import re
import subprocess
from itertools import product

import cutlass
import ml_dtypes
import numpy as np
import pytest
from cuda.pathfinder import find_nvidia_binary_utility
from cutlass import cute
from cutlass.base_dsl.compiler import DumpDir, KeepCUBIN

import cuda.coop.cutlass as coop
from tests.runtime_support import (
    NUMPY_DTYPES,
    cutlass_dtype,
    device_array,
    parametrize_sweep,
    values_for,
)
from tests.support.paths import PACKAGE_ROOT

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]

_BLOCK = (8, 4, 1)
_THREADS = 32
_ITEMS = 2
_TILE = _THREADS * _ITEMS


def test_store_numpy_scalar_subclass():
    class Sample(np.int32):
        pass

    sample = Sample(-17)

    @cute.kernel
    def kernel(destination: cute.Pointer):
        coop.store(coop.this_block(), destination, sample)

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    output = np.zeros(32, dtype=np.int32)
    with device_array(output) as destination:
        launch(destination)
    np.testing.assert_array_equal(output, np.full_like(output, sample))


@pytest.mark.parametrize("items_per_thread", (1, 4))
@pytest.mark.parametrize("tiles", (1, 3), ids=("zero-trip", "sliding-window"))
def test_returned_payload_helpers_aliases_and_register_exports(
    items_per_thread, tiles
):
    """Keep prior loads across rebinding and independent register copies."""

    @cute.jit
    def load_tile(
        source: cute.Pointer,
        offset: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        return coop.load(
            coop.this_block(),
            source,
            items_per_thread=items_per_thread,
            alignment=128,
            offset=offset,
        )

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        destination: cute.Pointer,
        tiles: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        block = coop.this_block()
        tile_items = _THREADS * items_per_thread
        output = cute.make_tensor(destination, cute.make_layout(7 * tile_items))
        thread = cute.arch.thread_idx()[0]
        first = load_tile(source, cutlass.Int32(0), items_per_thread)
        values = first
        previous = first
        for tile in range(1, tiles):
            values = load_tile(source, tile * tile_items, items_per_thread)
            for item in cutlass.range_constexpr(items_per_thread):
                index = thread * items_per_thread + item
                output[(4 + tile) * tile_items + index] = (
                    values[item] - previous[item]
                )
            previous = values
        vector = values.to_tensor_ssa()
        registers = values.to_register_tensor()
        if cutlass.const_expr(
            values.alignment != 128 or "align<128>" not in str(registers.type)
        ):
            raise AssertionError("Load result lost its requested alignment")
        registers[0] = registers[0] + 100
        for item in cutlass.range_constexpr(items_per_thread):
            index = thread * items_per_thread + item
            output[index] = first[item]
            output[tile_items + index] = values[item]
            output[2 * tile_items + index] = vector[item]
            output[3 * tile_items + index] = registers[item]

        # Rebinding a later result leaves the earlier payload's values intact.
        reused = coop.load(block, source, items_per_thread=items_per_thread)
        alias = reused
        reused = coop.load(
            block, source, items_per_thread=items_per_thread, offset=tile_items
        )
        coop.store(block, destination, alias, offset=4 * tile_items)

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        tiles: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, destination, tiles, items_per_thread).launch(
            grid=1, block=_THREADS
        )

    tile_items = _THREADS * items_per_thread
    source = values_for(np.int32, 3 * tile_items)
    destination = np.zeros(7 * tile_items, dtype=np.int32)
    last = source[(tiles - 1) * tile_items : tiles * tile_items]
    changed = last.copy().reshape(_THREADS, items_per_thread)
    changed[:, 0] += 100
    differences = np.zeros((2, tile_items), dtype=np.int32)
    for tile in range(1, tiles):
        differences[tile - 1] = (
            source[tile * tile_items : (tile + 1) * tile_items]
            - source[(tile - 1) * tile_items : tile * tile_items]
        )
    expected = np.concatenate(
        (
            source[:tile_items],
            last,
            last,
            changed.ravel(),
            source[:tile_items],
            differences.ravel(),
        )
    )
    with device_array(source) as src, device_array(destination) as dst:
        launch(src, dst, cutlass.Int32(tiles), items_per_thread)
    np.testing.assert_array_equal(destination, expected)


@parametrize_sweep(
    "items_per_thread, operation, dtype",
    product((1, 4), ("load", "store"), NUMPY_DTYPES),
    pr_cases={
        (1, "load", np.int8),
        (4, "store", np.uint8),
        (1, "store", np.int16),
        (4, "load", np.uint16),
        (1, "load", np.int32),
        (4, "store", np.uint32),
        (1, "load", np.int64),
        (4, "store", np.uint64),
        (1, "load", np.float32),
        (4, "load", np.float16),
        (1, "store", ml_dtypes.bfloat16),
        (4, "store", np.float64),
    },
)
def test_direct_layout_matches_independent_oracle(
    dtype, operation, items_per_thread
):
    """Check each operation without using its inverse as the reference.

    Flatten the multidimensional block and use CuTe indexing on the other
    side. The host checks item placement with a 97-item repeating pattern.
    Unsigned cases use high-bit values and views that retain signedness.
    """

    value_type = cutlass_dtype(dtype)

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        tx, ty, tz = cute.arch.thread_idx()
        thread = tx + _BLOCK[0] * (ty + _BLOCK[1] * tz)
        # CuTe's signless tensor construction needs an explicit unsigned view.
        inputs = cute.recast_tensor(
            cute.make_tensor(
                source, cute.make_layout(_THREADS * items_per_thread)
            ),
            value_type,
        )
        outputs = cute.recast_tensor(
            cute.make_tensor(
                destination, cute.make_layout(_THREADS * items_per_thread)
            ),
            value_type,
        )
        if cutlass.const_expr(operation == "load"):
            payload = coop.load(
                coop.this_block(), inputs, items_per_thread=items_per_thread
            )
            for item in cutlass.range_constexpr(items_per_thread):
                outputs[thread * items_per_thread + item] = payload[item]
        else:
            payload = coop.ThreadData(items_per_thread)
            for item in cutlass.range_constexpr(items_per_thread):
                payload[item] = inputs[thread * items_per_thread + item]
            coop.store(coop.this_block(), outputs, payload)

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, destination, items_per_thread).launch(
            grid=1, block=_BLOCK
        )

    source = values_for(dtype, (_THREADS * items_per_thread), shift=13)
    destination = np.zeros_like(source)
    with device_array(source) as src, device_array(destination) as dst:
        launch(src, dst, items_per_thread)
    np.testing.assert_array_equal(destination, source)


@pytest.mark.parametrize("items_per_thread", (1, 4))
@pytest.mark.parametrize("operation", ("load", "store"))
@pytest.mark.parametrize("nested", (False, True), ids=("2d", "nested"))
def test_multimode_column_major_tensor_keeps_element_order(
    nested, operation, items_per_thread
):
    """Match item k of the flat tile with CuTe's element k of the tensor.

    The kernel computes element k's coordinate by hand. It reads the
    multimode tensor at that coordinate, after the store for ``store``, and
    writes the value to ``logical[k]``. The flat side of the copy goes to
    ``destination``. The host compares both arrays with the input.
    """

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        destination: cute.Pointer,
        logical: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        thread = cute.arch.thread_idx()[0]
        columns = 8 * items_per_thread
        if cutlass.const_expr(nested):
            layout = cute.make_layout(((2, 2), columns), stride=((1, 2), 4))
        else:
            layout = cute.make_layout((4, columns), stride=(1, 4))
        flat = cute.make_layout(_THREADS * items_per_thread)
        checks = cute.make_tensor(logical, flat)

        def coordinate(index):
            row, column = index % 4, index // 4
            if cutlass.const_expr(nested):
                return ((row % 2, row // 2), column)
            return (row, column)

        if cutlass.const_expr(operation == "load"):
            tensor = cute.make_tensor(source, layout)
            outputs = cute.make_tensor(destination, flat)
            payload = coop.load(
                coop.this_block(), tensor, items_per_thread=items_per_thread
            )
            for item in cutlass.range_constexpr(items_per_thread):
                index = thread * items_per_thread + item
                outputs[index] = payload[item]
                checks[index] = tensor[coordinate(index)]
        else:
            inputs = cute.make_tensor(source, flat)
            tensor = cute.make_tensor(destination, layout)
            payload = coop.ThreadData(items_per_thread)
            for item in cutlass.range_constexpr(items_per_thread):
                payload[item] = inputs[thread * items_per_thread + item]
            coop.store(coop.this_block(), tensor, payload)
            cute.arch.sync_threads()
            for item in cutlass.range_constexpr(items_per_thread):
                index = thread * items_per_thread + item
                checks[index] = tensor[coordinate(index)]

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        logical: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, destination, logical, items_per_thread).launch(
            grid=1, block=_THREADS
        )

    source = values_for(np.int32, _THREADS * items_per_thread, shift=5)
    destination = np.zeros_like(source)
    logical = np.zeros_like(source)
    with (
        device_array(source) as src,
        device_array(destination) as dst,
        device_array(logical) as checks,
    ):
        launch(src, dst, checks, items_per_thread)
    np.testing.assert_array_equal(destination, source)
    np.testing.assert_array_equal(logical, source)


def test_unsigned_row_major_tensor_in_address_order():
    """Load and store a flat view using the original tensor's unsigned type."""

    @cute.kernel
    def kernel(memory: cute.Pointer, widened: cute.Pointer):
        block = coop.this_block()
        thread = cute.arch.thread_idx()[0]
        row_major = cute.recast_tensor(
            cute.make_tensor(memory, cute.make_layout((4, 8), stride=(8, 1))),
            cutlass.Uint32,
        )
        flat = cute.make_tensor(
            row_major.iterator, cute.make_layout(cute.size(row_major))
        )
        payload = coop.load(
            block, flat, items_per_thread=1, dtype=row_major.element_type
        )
        output = cute.make_tensor(widened, cute.make_layout(_THREADS))
        output[thread] = cutlass.Int64(payload[0])
        block.sync()
        value = cutlass.Uint32(0xFFFF_FFFF) - cutlass.Uint32(thread)
        coop.store(block, flat, value, dtype=row_major.element_type)

    @cute.jit
    def launch(memory: cute.Pointer, widened: cute.Pointer):
        kernel(memory, widened).launch(grid=1, block=_THREADS)

    memory = values_for(np.uint32, _THREADS)
    expected_load = memory.astype(np.int64)
    widened = np.zeros_like(expected_load)
    with device_array(memory) as buf, device_array(widened) as out:
        launch(buf, out)
    np.testing.assert_array_equal(widened, expected_load)
    np.testing.assert_array_equal(
        memory, np.iinfo(np.uint32).max - np.arange(_THREADS, dtype=np.uint32)
    )


@pytest.mark.parametrize("dtype", (np.uint8, np.uint16, np.uint32, np.uint64))
@pytest.mark.parametrize(
    "spelling", ("declared", "typed-parameter", "kernel-pointer")
)
def test_unsigned_memory_behind_pointer_arguments(dtype, spelling):
    """Load and store unsigned values through pointers without a view.

    CuTe hands a ``cute.Pointer`` argument to the kernel as the signed type
    of its width. Each spelling restores the unsigned type: the ``dtype``
    declaration, ``cutlass.Pointer`` parameters on the launcher and the
    kernel, and a pointer made again in the kernel. The source mixes values
    below and above the sign bit, so the block maximum is right only for an
    unsigned payload.
    """

    value_type = cutlass_dtype(dtype)
    declared = value_type if spelling == "declared" else None
    parameter = (
        cutlass.Pointer if spelling == "typed-parameter" else cute.Pointer
    )

    @cute.kernel
    def kernel(source: parameter, destination: parameter):
        group = coop.this_block()
        if cutlass.const_expr(spelling == "kernel-pointer"):
            source = cute.make_ptr(
                value_type,
                source.toint(),
                source.memspace,
                assumed_align=source.alignment,
            )
            destination = cute.make_ptr(
                value_type,
                destination.toint(),
                destination.memspace,
                assumed_align=destination.alignment,
            )
        payload = coop.load(
            group, source, items_per_thread=_ITEMS, dtype=declared
        )
        assert payload.dtype is value_type
        largest = coop.reduce(group, payload, binary_op="max")
        coop.store(group, destination, payload, dtype=declared)
        if group.rank() == 0:
            output = cute.make_tensor(destination, cute.make_layout(_TILE + 1))
            output[_TILE] = largest

    @cute.jit
    def launch(source: parameter, destination: parameter):
        kernel(source, destination).launch(grid=1, block=_BLOCK)

    source = values_for(dtype, _TILE, shift=13)
    source[::2] &= dtype(np.iinfo(dtype).max >> 1)
    destination = np.zeros(_TILE + 1, dtype=dtype)
    with device_array(source) as src, device_array(destination) as dst:
        launch(src, dst)
    np.testing.assert_array_equal(destination[:_TILE], source)
    assert destination[_TILE] == source.max()


@pytest.mark.parametrize("valid", (0, 35, _TILE))
@pytest.mark.parametrize(
    "runtime_valid", (False, True), ids=("static", "runtime")
)
@pytest.mark.parametrize("default", (None, -7), ids=("no-default", "default"))
def test_partial_load_valid_items_and_explicit_default(
    valid, runtime_valid, default
):
    """Check defined Load results while avoiding reads of an unspecified tail.

    With no default, Store only the valid prefix and leave the destination's
    zero tail intact. With a default, Store the full tile and check its padded
    tail. Both paths load after a nonzero source offset and include empty,
    partial, and full valid counts.
    """

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        destination: cute.Pointer,
        count: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        if cutlass.const_expr(runtime_valid):
            payload = coop.load(
                coop.this_block(),
                source,
                items_per_thread=items_per_thread,
                valid_items=count,
                oob_default=default,
                offset=3,
            )
        else:
            payload = coop.load(
                coop.this_block(),
                source,
                items_per_thread=items_per_thread,
                valid_items=valid,
                oob_default=default,
                offset=3,
            )
        coop.store(
            coop.this_block(),
            destination,
            payload,
            valid_items=count if default is None else None,
        )

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        count: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, destination, count, items_per_thread).launch(
            grid=1, block=_BLOCK
        )

    source = values_for(np.int32, _TILE + 3)
    destination = np.zeros(_TILE, dtype=np.int32)
    expected = np.zeros(_TILE, dtype=np.int32)
    if default is not None:
        expected.fill(default)
    expected[:valid] = source[3 : 3 + valid]
    with device_array(source) as src, device_array(destination) as dst:
        launch(src, dst, valid, _ITEMS)
    np.testing.assert_array_equal(destination, expected)


@pytest.mark.parametrize("valid", (0, 35, _TILE))
@pytest.mark.parametrize(
    "runtime_valid", (False, True), ids=("static", "runtime")
)
def test_partial_store_respects_runtime_offsets_and_tail(valid, runtime_valid):
    """Detect writes outside the requested destination interval.

    A full Load supplies known payload values. The host reference changes only
    the valid range after the runtime offset, leaving sentinel values on both
    sides. Static and runtime counts must preserve the same untouched region.
    """

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        destination: cute.Pointer,
        count: cutlass.Int32,
        offset: cutlass.Int64,
        items_per_thread: cutlass.Constexpr,
    ):
        payload = coop.load(
            coop.this_block(), source, items_per_thread=items_per_thread
        )
        if cutlass.const_expr(runtime_valid):
            coop.store(
                coop.this_block(),
                destination,
                payload,
                valid_items=count,
                offset=offset,
            )
        else:
            coop.store(
                coop.this_block(),
                destination,
                payload,
                valid_items=valid,
                offset=offset,
            )

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        count: cutlass.Int32,
        offset: cutlass.Int64,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, destination, count, offset, items_per_thread).launch(
            grid=1, block=_BLOCK
        )

    source = values_for(np.int32, _TILE)
    destination = np.full(_TILE + 11, -101, dtype=np.int32)
    expected = destination.copy()
    expected[5 : 5 + valid] = source[:valid]
    with device_array(source) as src, device_array(destination) as dst:
        launch(src, dst, valid, 5, _ITEMS)
    np.testing.assert_array_equal(destination, expected)


def test_runtime_load_default_and_offset_change_between_launches():
    """Vary scalar controls while keeping the launcher's declared types fixed.

    The three calls use different valid counts, defaults, and offsets. The
    host reference uses each call's values to detect controls incorrectly
    captured from an earlier trace or treated as fixed specialization inputs.
    """

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        destination: cute.Pointer,
        count: cutlass.Int32,
        default: cutlass.Int32,
        offset: cutlass.Int64,
        items_per_thread: cutlass.Constexpr,
    ):
        payload = coop.load(
            coop.this_block(),
            source,
            items_per_thread=items_per_thread,
            valid_items=count,
            oob_default=default,
            offset=offset,
        )
        coop.store(coop.this_block(), destination, payload)

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        count: cutlass.Int32,
        default: cutlass.Int32,
        offset: cutlass.Int64,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(
            source, destination, count, default, offset, items_per_thread
        ).launch(grid=1, block=_BLOCK)

    source = values_for(np.int32, _TILE + 7)
    for count, default, offset in ((0, -17, 3), (27, -23, 5), (_TILE, -31, 7)):
        destination = np.zeros(_TILE, dtype=np.int32)
        expected = np.full(_TILE, default, dtype=np.int32)
        expected[:count] = source[offset : offset + count]
        with device_array(source) as src, device_array(destination) as dst:
            launch(src, dst, count, default, offset, _ITEMS)
        np.testing.assert_array_equal(destination, expected)


@pytest.mark.parametrize("block", ((32, 1, 1), (8, 4, 1), (4, 4, 2)))
@pytest.mark.parametrize("alignment", (1, 4, 16, 32))
def test_scalar_store_and_payload_alignment(block, alignment):
    @cute.kernel
    def kernel(destination: cute.Pointer, items_per_thread: cutlass.Constexpr):
        tx, ty, tz = cute.arch.thread_idx()
        thread = tx + block[0] * (ty + block[1] * tz)
        payload = coop.ThreadData(
            items_per_thread, dtype=cutlass.Int32, alignment=alignment
        )
        payload[0] = cutlass.Int32(thread * 3 + 1)
        coop.store(coop.this_block(), destination, payload)
        payload = coop.load(
            coop.this_block(),
            destination,
            items_per_thread=payload.items_per_thread,
            alignment=payload.alignment,
        )
        coop.store(
            coop.this_block(),
            destination,
            payload,
            offset=math.prod(block),
        )
        coop.store(
            coop.this_block(),
            destination,
            cutlass.Int32(thread + 7),
            offset=2 * math.prod(block),
        )

    @cute.jit
    def launch(destination: cute.Pointer, items_per_thread: cutlass.Constexpr):
        kernel(destination, items_per_thread).launch(grid=1, block=block)

    count = math.prod(block)
    destination = np.zeros(count * 3, dtype=np.int32)
    with device_array(destination) as dst:
        launch(dst, 1)
    np.testing.assert_array_equal(destination[:count], np.arange(count) * 3 + 1)
    np.testing.assert_array_equal(
        destination[count : 2 * count], np.arange(count) * 3 + 1
    )
    np.testing.assert_array_equal(
        destination[2 * count :], np.arange(count) + 7
    )


def test_final_cubin_eliminates_direct_providers_and_scratch(tmp_path):
    """Inspect instructions after external providers have been linked.

    Execute the copy first, then inspect each retained cubin rather than
    intermediate provider code. Require global loads/stores and reject native
    provider names, calls, local/shared accesses, and barriers for this direct
    movement case.
    """

    cuobjdump = find_nvidia_binary_utility("cuobjdump")
    if cuobjdump is None:
        pytest.skip(
            "cuobjdump is required to inspect final linked instructions"
        )

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        payload = coop.load(
            coop.this_block(), source, items_per_thread=items_per_thread
        )
        coop.store(coop.this_block(), destination, payload)

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, destination, items_per_thread).launch(
            grid=1, block=_BLOCK
        )

    source = values_for(np.int32, _TILE)
    destination = np.zeros_like(source)
    with device_array(source) as src, device_array(destination) as dst:
        compiled = cute.compile[(KeepCUBIN, DumpDir(str(tmp_path)))](
            launch, src, dst, _ITEMS
        )
        compiled(src, dst)
    np.testing.assert_array_equal(destination, source)
    cubins = list(tmp_path.rglob("*.cubin"))
    assert cubins, "CUTLASS did not retain the final linked cubin"
    for cubin in cubins:
        sass = subprocess.check_output(
            [cuobjdump, "--dump-sass", str(cubin)], text=True
        )
        cubin.with_suffix(".sass").write_text(sass)
        assert "cuda_coop_cutlass_load_" not in sass
        assert "cuda_coop_cutlass_store_" not in sass
        assert (
            re.search(
                r"\b(?:CALL|LDL|STL|LDS|STS|BAR)(?:\.[A-Z0-9_]+)*\b", sass
            )
            is None
        )
        assert "LDG" in sass and "STG" in sass


@pytest.mark.parametrize("items_per_thread", (1, 4))
def test_executable_example(items_per_thread):
    path = PACKAGE_ROOT / "examples/block_load_store.py"
    spec = importlib.util.spec_from_file_location(
        "cutlass_load_store_example", path
    )
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    example.run_example(items_per_thread=items_per_thread)
