# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check independent histogram types, striped bin ownership, and fresh counts.

A host bincount checks each block's last input tile. Output slots at or
beyond the bin count must be zero. Both algorithms must preserve the
original samples, including Sort, which uses a private mutable copy.
"""

import re
import subprocess
from itertools import product

import cutlass
import numpy as np
import pytest
from cuda.pathfinder import find_nvidia_binary_utility
from cutlass import cute
from cutlass.base_dsl.common import DSLRuntimeError
from cutlass.base_dsl.compiler import DumpDir, KeepCUBIN

import cuda.coop.cutlass as coop
from tests.runtime_support import (
    cutlass_dtype,
    device_array,
    parametrize_sweep,
)
from tests.runtime_support import (
    rebuilt as rebuilt_payload,
)

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


def _run(
    *,
    dtype=np.int32,
    counter_dtype=np.int64,
    algorithm="atomic",
    threads=64,
    bins=65,
    bins_per_thread=2,
    items_per_thread=3,
    reuse=False,
    sharing="shared",
    manual_sync=False,
    alignment=64,
    capacity=None,
    payload="thread_data",
    inferred=False,
    cute_selector=False,
    default_counter=False,
    compile_options=(),
):
    """Compare striped counters against each block's final input tile.

    Input items and output bins have independent extents and types. Plain CuTe
    stores bin slot i from thread t at t + i * threads, so the host sees bins
    in order. It also checks zero padding and every original sample.

    Reuse cases process four different tiles with the same scratch. Output
    must count only the last tile, which exposes counters left from earlier
    calls. Manual barriers protect reuse when automatic barriers are off.
    """

    value_type, counter_type = (
        cutlass_dtype(dtype),
        cutlass_dtype(counter_dtype),
    )
    blocks, repeats = 2, 4 if reuse else 1
    tile, projection = threads * items_per_thread, threads * bins_per_thread
    size = tile * blocks * repeats
    selector = (
        None
        if default_counter
        else counter_type
        if cute_selector
        else counter_dtype
    )

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        output: cute.Pointer,
        preserved: cute.Pointer,
        iterations: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        thread = cute.arch.thread_idx()[0]
        block_index = cute.arch.block_idx()[0]
        group = coop.this_block()
        inputs = cute.recast_tensor(
            cute.make_tensor(source, cute.make_layout(size)), value_type
        )
        outputs = cute.recast_tensor(
            cute.make_tensor(output, cute.make_layout(projection * blocks)),
            counter_type,
        )
        originals = cute.recast_tensor(
            cute.make_tensor(preserved, cute.make_layout(size)), value_type
        )
        samples = coop.ThreadData(
            items_per_thread,
            dtype=None if inferred else value_type,
            alignment=alignment,
        )
        for item in cutlass.range_constexpr(items_per_thread):
            samples[item] = value_type(0)
        if cutlass.const_expr(reuse):
            scratch = coop.TempStorage(
                size_in_bytes=capacity,
                sharing=sharing,
                alignment=alignment,
                auto_sync=not manual_sync,
            )
        else:
            scratch = None
        for iteration in range(iterations):
            start = (
                block_index * repeats + iteration
            ) * tile + thread * items_per_thread
            for item in cutlass.range_constexpr(items_per_thread):
                samples[item] = inputs[start + item]
            if cutlass.const_expr(payload == "rebuilt"):
                values = rebuilt_payload(samples)
            elif cutlass.const_expr(payload == "tensor"):
                values = samples.to_register_tensor()
            elif cutlass.const_expr(payload == "vector"):
                values = samples.to_tensor_ssa()
            else:
                values = samples
            counts = coop.histogram(
                group,
                values,
                bins=bins,
                bins_per_thread=bins_per_thread,
                counter_dtype=selector,
                algorithm=algorithm,
                temp_storage=scratch,
            )
            assert isinstance(counts[0], counter_type)
            for item in cutlass.range_constexpr(bins_per_thread):
                outputs[block_index * projection + thread + item * threads] = (
                    counts[item]
                )
            for item in cutlass.range_constexpr(items_per_thread):
                originals[start + item] = samples[item]
            if cutlass.const_expr(reuse and manual_sync):
                scratch.sync()

    @cute.jit
    def launch(
        source: cute.Pointer,
        output: cute.Pointer,
        preserved: cute.Pointer,
        iterations: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, output, preserved, iterations, items_per_thread).launch(
            grid=blocks, block=threads
        )

    source = ((np.arange(size) * 19 + np.arange(size) // tile) % bins).astype(
        dtype
    )
    source[:tile] = bins - 1
    output = np.full(projection * blocks, 99, dtype=counter_dtype)
    preserved = np.zeros_like(source)
    with (
        device_array(source) as src,
        device_array(output) as out,
        device_array(preserved) as keep,
    ):
        args = src, out, keep, cutlass.Int32(repeats)
        compiled = (
            cute.compile[compile_options](launch, *args, items_per_thread)
            if compile_options
            else cute.compile(launch, *args, items_per_thread)
        )
        compiled(*args)
    np.testing.assert_array_equal(preserved, source)
    for block in range(blocks):
        start = (block * repeats + repeats - 1) * tile
        expected = np.zeros(projection, dtype=counter_dtype)
        expected[:bins] = np.bincount(
            source[start : start + tile].astype(np.int64), minlength=bins
        )
        np.testing.assert_array_equal(
            output[block * projection : (block + 1) * projection], expected
        )


@parametrize_sweep(
    "items_per_thread, algorithm, counter_dtype, dtype",
    product(
        (1, 4),
        ("atomic", "sort"),
        (np.int32, np.uint32, np.int64, np.uint64),
        (np.uint8, np.int32, np.uint32, np.int64, np.uint64),
    ),
    pr_cases={
        (1, "atomic", np.int32, np.uint8),
        (4, "sort", np.uint32, np.int32),
        (1, "sort", np.int64, np.uint32),
        (4, "atomic", np.uint64, np.int64),
        (1, "atomic", np.uint32, np.uint64),
    },
)
def test_counts_types_and_preservation(
    dtype, counter_dtype, algorithm, items_per_thread
):
    _run(
        dtype=dtype,
        counter_dtype=counter_dtype,
        algorithm=algorithm,
        items_per_thread=items_per_thread,
    )


@pytest.mark.parametrize("algorithm", ("atomic", "sort"))
@pytest.mark.parametrize("threads,bins", ((1, 1), (7, 13), (32, 1), (64, 128)))
def test_bin_capacity(algorithm, threads, bins):
    _run(
        algorithm=algorithm,
        threads=threads,
        bins=bins,
        bins_per_thread=(bins + threads - 1) // threads,
    )


@pytest.mark.parametrize("sharing", ("shared", "exclusive"))
@pytest.mark.parametrize("manual_sync", (False, True))
@pytest.mark.parametrize("algorithm", ("atomic", "sort"))
def test_fresh_counters_on_scratch_reuse(sharing, manual_sync, algorithm):
    """Discard earlier counts while reusing scratch across four input tiles.

    Both algorithms and sharing policies use the same last-tile oracle. Manual
    barriers replace automatic reuse barriers when requested by the test.
    """

    _run(
        sharing=sharing,
        manual_sync=manual_sync,
        algorithm=algorithm,
        reuse=True,
        alignment=128,
    )


def test_rebuilt_inference():
    _run(payload="rebuilt", inferred=True)


@pytest.mark.parametrize("payload", ("tensor", "vector"))
def test_register_payloads(payload):
    _run(payload=payload, cute_selector=True)


def test_default_counter():
    _run(default_counter=True, counter_dtype=np.int32)


def test_numpy_dtype_counter():
    _run(counter_dtype=np.dtype(np.uint64))


def test_alignment_minimum():
    """Allow native scratch alignment to exceed a one-byte request.

    A large capacity isolates alignment from size while repeated histograms
    still check fresh counters and input preservation.
    """

    _run(reuse=True, alignment=1, capacity=8192)


def test_undersized_storage():
    with pytest.raises(
        (ValueError, DSLRuntimeError), match="size|capacity|bytes|storage"
    ):
        _run(reuse=True, capacity=1)


@pytest.mark.parametrize("algorithm", ("atomic", "sort"))
def test_final_cubin(tmp_path, algorithm):
    """Check that each generated histogram wrapper is fully inlined.

    Each algorithm first passes the host result checks. The final SASS must
    then contain no wrapper symbol, CALL instruction, or generic LD/ST.
    Register and shared-memory usage are not checked here.
    """

    tool = find_nvidia_binary_utility("cuobjdump")
    if tool is None:
        pytest.skip("cuobjdump is required for final linked code inspection")
    _run(
        algorithm=algorithm,
        compile_options=(KeepCUBIN(True), DumpDir(str(tmp_path))),
    )
    cubins = list(tmp_path.rglob("*.cubin"))
    assert cubins
    for cubin in cubins:
        sass = subprocess.check_output(
            [tool, "--dump-sass", str(cubin)], text=True
        )
        assert "cuda_coop_cutlass_histogram_" not in sass
        assert re.search(r"\bCALL\b", sass) is None
        assert re.search(r"\b(?:LD|ST)(?:\.[A-Z0-9_]+)*\b", sass) is None


@pytest.mark.parametrize("items_per_thread", (1, 4))
def test_documented_histogram(items_per_thread):
    """Execute the documented striped store of independently typed counters.

    The example maps 65 bins onto 128 output slots. The host checks each count
    and requires zero in every padding slot, for both input payload extents.
    """

    # docs: start cutlass-histogram
    @cute.kernel
    def count_samples(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        block = coop.this_block()
        samples = coop.load(block, source, items_per_thread=items_per_thread)
        counts = coop.histogram(
            block, samples, bins=65, bins_per_thread=2, counter_dtype=np.int64
        )
        coop.store(block, destination, counts, algorithm="striped")

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        count_samples(source, destination, items_per_thread).launch(
            grid=1, block=64
        )

    # docs: end cutlass-histogram

    source = (np.arange(64 * items_per_thread, dtype=np.int32) * 13) % 65
    output = np.full(128, -1, dtype=np.int64)
    with device_array(source) as src, device_array(output) as out:
        launch(src, out, items_per_thread)
    np.testing.assert_array_equal(
        output[:65], np.bincount(source, minlength=65)
    )
    np.testing.assert_array_equal(output[65:], 0)


@pytest.mark.parametrize(
    "algorithm,dtype,seed,bins,manual_sync",
    [
        ("atomic", np.uint32, 2**31 + 5, 70, False),
        ("sort", np.uint32, 2**31 + 5, 7, True),
        ("atomic", np.int32, -19, 7, False),
        ("sort", np.int32, -19, 70, False),
        ("atomic", np.int64, 2**32 - 1, 70, False),
        ("sort", np.int64, 2**32 - 1, 7, False),
        ("atomic", np.uint64, 2**63 + 2**32 - 1, 7, False),
        ("sort", np.uint64, 2**63 + 2**32 - 1, 70, True),
    ],
)
def test_histogram_composite(algorithm, dtype, seed, bins, manual_sync):
    """Accumulate several tiles, then reset the shared counters."""
    from cutlass.memory import SmemAllocator

    counter_type = cutlass_dtype(dtype)
    alignment = np.dtype(dtype).itemsize
    threads, items, tiles, blocks = 64, 4, 3, 2
    tile_size = threads * items
    extent = blocks * tiles * tile_size

    @cute.kernel
    def kernel(
        source: cute.Pointer, destination: cute.Pointer, copy: cute.Pointer
    ):
        block = coop.this_block()
        tid = block.rank()
        bid = cute.arch.block_idx()[0]
        output = cute.make_tensor(
            destination, cute.make_layout(2 * blocks * bins)
        )
        counters = SmemAllocator().allocate_tensor(
            counter_type, cute.make_layout(bins), byte_alignment=alignment
        )
        coop.histogram_init(block, counters)
        for slot in cutlass.range_constexpr((bins + threads - 1) // threads):
            b = tid + slot * threads
            if b < bins:
                counters[b] = counter_type(seed)
        block.sync()
        if cutlass.const_expr(manual_sync):
            scratch = coop.TempStorage(auto_sync=False)
        else:
            scratch = None
        for tile in cutlass.range(tiles):
            offset = (bid * tiles + tile) * tile_size
            samples = coop.load(
                block, source, items_per_thread=items, offset=offset
            )
            coop.histogram_composite(
                block,
                samples,
                counters,
                algorithm=algorithm,
                temp_storage=scratch,
            )
            if cutlass.const_expr(manual_sync):
                block.sync()
            coop.store(block, copy, samples, offset=offset)
        for slot in cutlass.range_constexpr((bins + threads - 1) // threads):
            b = tid + slot * threads
            if b < bins:
                output[bid * bins + b] = counters[b]
        block.sync()
        cleared = coop.histogram_init(block, counters)
        for slot in cutlass.range_constexpr((bins + threads - 1) // threads):
            b = tid + slot * threads
            if b < bins:
                output[(blocks + bid) * bins + b] = cleared[b]

    @cute.jit
    def launch(
        source: cute.Pointer, destination: cute.Pointer, copy: cute.Pointer
    ):
        kernel(source, destination, copy).launch(grid=blocks, block=threads)

    values = (
        (np.arange(extent) * 17 + np.arange(extent) // tile_size) % bins
    ).astype(np.int32)
    observed = np.full(2 * blocks * bins, 99, dtype=dtype)
    preserved = np.full_like(values, -1)
    with (
        device_array(values) as src,
        device_array(observed) as dst,
        device_array(preserved) as copy,
    ):
        launch(src, dst, copy)
    for bid, samples in enumerate(values.reshape(blocks, -1)):
        expected = np.bincount(samples, minlength=bins).astype(dtype) + dtype(
            seed
        )
        np.testing.assert_array_equal(
            observed[bid * bins : (bid + 1) * bins], expected
        )
    np.testing.assert_array_equal(observed[blocks * bins :], 0)
    np.testing.assert_array_equal(preserved, values)


@pytest.mark.parametrize(
    "sharing,same_storage,view",
    [
        ("shared", True, "direct"),
        ("shared", True, "rebuilt"),
        ("shared", True, "offset"),
        ("shared", True, "slice"),
        ("exclusive", True, "direct"),
        ("shared", False, "direct"),
        ("shared", False, "offset"),
        ("shared", False, "slice"),
    ],
)
def test_histogram_composite_reserved_counters(sharing, same_storage, view):
    """Keep reserved counters live while sort uses its scratch region."""
    bins = 70
    threads = 64

    @cute.kernel
    def kernel(source: cute.Pointer, destination: cute.Pointer):
        block = coop.this_block()
        tid = block.rank()
        storage = coop.TempStorage(sharing=sharing, auto_sync=False)
        if cutlass.const_expr(view == "offset"):
            reserved = storage.reserve(bins + 16, cutlass.Int32)
            counters = cute.make_tensor(
                reserved.iterator + 16, cute.make_layout(bins)
            )
        elif cutlass.const_expr(view == "slice"):
            reserved = storage.reserve(2 * bins, cutlass.Int32)
            table = cute.make_tensor(
                reserved.iterator, cute.make_layout((bins, 2))
            )
            counters = table[None, 1]
        else:
            counters = storage.reserve(bins, cutlass.Int32)
            if cutlass.const_expr(view == "rebuilt"):
                counters = cute.make_tensor(
                    counters.iterator, cute.make_layout(bins)
                )
        coop.histogram_init(block, counters)
        if cutlass.const_expr(same_storage):
            scratch = storage
        else:
            scratch = coop.TempStorage(auto_sync=False)
        samples = coop.load(block, source, items_per_thread=2)
        coop.histogram_composite(
            block, samples, counters, algorithm="sort", temp_storage=scratch
        )
        block.sync()
        output = cute.make_tensor(destination, cute.make_layout(bins))
        output[tid] = counters[tid]
        if tid + threads < bins:
            output[tid + threads] = counters[tid + threads]

    @cute.jit
    def launch(source: cute.Pointer, destination: cute.Pointer):
        kernel(source, destination).launch(grid=1, block=threads)

    values = (np.arange(2 * threads, dtype=np.int32) * 13) % bins
    observed = np.full(bins, -1, dtype=np.int32)
    with device_array(values) as src, device_array(observed) as dst:
        if same_storage and sharing == "shared":
            with pytest.raises(
                (ValueError, DSLRuntimeError), match="counters.*sort scratch"
            ):
                cute.compile(launch, src, dst)
            return
        launch(src, dst)
    np.testing.assert_array_equal(observed, np.bincount(values, minlength=bins))


def test_histogram_init_separate_allocations():
    """Allocate two independent counter arrays on an init-only launch."""

    @cute.kernel
    def kernel(destination: cute.Pointer, repeats: cutlass.Int32):
        block = coop.this_block()
        tid = block.rank()
        first = coop.histogram_init(block, bins=64, counter_dtype=int)
        first[tid] = tid + 10
        output = cute.make_tensor(destination, cute.make_layout(128))
        for iteration in cutlass.range(repeats):
            second = coop.histogram_init(block, bins=64, counter_dtype=np.int32)
            output[tid + 64] = second[(tid + 32) % 64]
            block.sync()
            second[tid] = iteration + 1
            block.sync()
        output[tid] = first[tid]

    @cute.jit
    def launch(destination: cute.Pointer, repeats: cutlass.Int32):
        kernel(destination, repeats).launch(grid=1, block=64, smem=1)

    observed = np.full(128, -1, dtype=np.int32)
    with device_array(observed) as dst:
        launch(dst, cutlass.Int32(2))
    np.testing.assert_array_equal(observed[:64], np.arange(64) + 10)
    np.testing.assert_array_equal(observed[64:], 0)


@pytest.mark.parametrize(
    "invalid,composite",
    [
        ("global", True),
        ("register", False),
        ("rank", True),
        ("stride", False),
        ("dynamic", True),
        ("dtype", False),
        ("block_shape", False),
        ("atomic_scratch", True),
    ],
)
def test_histogram_rejects_invalid_counter_tensor_or_scratch(
    invalid, composite
):
    """Check counter and scratch diagnostics while compiling a kernel."""
    from cutlass.memory import SmemAllocator

    @cute.kernel
    def kernel(source: cute.Pointer):
        block = coop.this_block()
        shared = SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_layout(64), byte_alignment=4
        )
        counters = shared
        if cutlass.const_expr(invalid == "global"):
            counters = cute.make_tensor(source, cute.make_layout(64))
        elif cutlass.const_expr(invalid == "register"):
            counters = cute.make_rmem_tensor(
                cute.make_layout(64), cutlass.Int32
            )
        elif cutlass.const_expr(invalid == "rank"):
            counters = cute.make_tensor(
                shared.iterator, cute.make_layout((8, 8))
            )
        elif cutlass.const_expr(invalid == "stride"):
            counters = cute.make_tensor(
                shared.iterator, cute.make_layout(32, stride=2)
            )
        elif cutlass.const_expr(invalid == "dynamic"):
            counters = cute.make_tensor(
                shared.iterator, cute.make_layout(block.rank() + 1)
            )
        elif cutlass.const_expr(invalid == "dtype"):
            counters = SmemAllocator().allocate_tensor(
                cutlass.Float32, cute.make_layout(64)
            )
        if cutlass.const_expr(composite):
            samples = coop.load(block, source, items_per_thread=1)
            scratch = (
                coop.TempStorage()
                if cutlass.const_expr(invalid == "atomic_scratch")
                else None
            )
            coop.histogram_composite(
                block, samples, counters, temp_storage=scratch
            )
        else:
            coop.histogram_init(block, counters)

    @cute.jit
    def launch(source: cute.Pointer):
        if cutlass.const_expr(invalid == "block_shape"):
            kernel(source).launch(grid=1, block=(8, 8, 1))
        else:
            kernel(source).launch(grid=1, block=64)

    with (
        device_array(np.zeros(64, dtype=np.int32)) as src,
        pytest.raises(
            (TypeError, ValueError, DSLRuntimeError),
            match='Omit temp_storage or select algorithm="sort"'
            if invalid == "atomic_scratch"
            else "counter|histogram",
        ),
    ):
        cute.compile(launch, src)


@pytest.mark.parametrize(
    "first,second", [("sort", "atomic"), ("atomic", "sort")]
)
def test_histogram_mixed_algorithms(first, second):
    """Read shared counters after both orders of atomic and sort updates."""

    sample_type = cutlass.Uint8 if first == "sort" else cutlass.Uint64
    sharing = "exclusive" if first == "sort" else "shared"

    @cute.kernel
    def kernel(destination: cute.Pointer):
        block = coop.this_block()
        tid = block.rank()
        counters = coop.histogram_init(
            block, bins=1, counter_dtype=cutlass.Uint64
        )
        samples = coop.ThreadData.from_values(sample_type(0))
        scratch = coop.TempStorage(sharing=sharing, auto_sync=True)
        coop.histogram_composite(
            block,
            samples,
            counters,
            algorithm=first,
            temp_storage=scratch
            if cutlass.const_expr(first == "sort")
            else None,
        )
        coop.histogram_composite(
            block,
            samples,
            counters,
            algorithm=second,
            temp_storage=scratch
            if cutlass.const_expr(second == "sort")
            else None,
        )
        output = cute.make_tensor(destination, cute.make_layout(64))
        output[tid] = counters[0]

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=64)

    observed = np.zeros(64, dtype=np.uint64)
    with device_array(observed) as dst:
        launch(dst)
    np.testing.assert_array_equal(observed, 128)
