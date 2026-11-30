# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run the kernels shown in the Guide for CUB C++ developers.

Each marked region is included in ``cub_cpp_developers.rst`` through
``literalinclude``. The tests execute every kernel on the GPU and check its
output against NumPy reference results.
"""

from contextlib import contextmanager

import cutlass
import numpy as np
import pytest
from cutlass import cute
from cutlass.cute.runtime import make_ptr

import cuda.bindings.driver as driver
import cuda.coop.cutlass as coop
from tests.runtime_support import check_cuda, device_array

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


# cutlass-cub-guide-opening-prefix-sum-begin
@cute.kernel
def prefix_sum(
    src: cute.Pointer,
    dst: cute.Pointer,
    items: cutlass.Constexpr,
):
    block = coop.this_block()
    vals = coop.load(block, src, items_per_thread=items)
    sums = coop.inclusive_sum(block, vals)
    coop.store(block, dst, sums)


@cute.jit
def launch(src: cute.Pointer, dst: cute.Pointer):
    prefix_sum(src, dst, 4).launch(grid=1, block=128)
    # cutlass-cub-guide-opening-prefix-sum-end


# cutlass-cub-guide-chunked-scan-begin
@cute.kernel
def chunked_scan_kernel(
    source: cute.Pointer,
    scale: cute.Pointer,
    destination: cute.Pointer,
    num_rows: cutlass.Int32,
    seq_len: cutlass.Int32,
    num_chunks: cutlass.Int32,
    block_threads: cutlass.Constexpr,
    items_per_thread: cutlass.Constexpr,
):
    block = coop.this_block()
    scratch = coop.TempStorage(auto_sync=True)
    row = cute.arch.block_idx()[0]
    chunk_items = block_threads * items_per_thread
    row_base = cutlass.Int64(row) * cutlass.Int64(seq_len)

    scales = cute.make_tensor(scale, cute.make_layout(num_rows))
    row_scale = scales[row]
    zero = type(row_scale)(0)
    running_prefix = zero

    for chunk in range(num_chunks):
        tile_offset = row_base + cutlass.Int64(chunk * chunk_items)
        remaining = seq_len - chunk * chunk_items
        valid = remaining if remaining < chunk_items else chunk_items

        vals = coop.load(
            block,
            source,
            items_per_thread=items_per_thread,
            algorithm="warp_transpose",
            offset=tile_offset,
            valid_items=valid,
            oob_default=zero,
            temp_storage=scratch,
        )
        scaled = coop.ThreadData.from_fn(
            items_per_thread, lambda i: vals[i] * row_scale
        )

        chunk_total = coop.ThreadData(1)
        prefixes = coop.exclusive_scan(
            block,
            scaled,
            initial_value=running_prefix,
            algorithm="warp_scans",
            aggregate_output=chunk_total,
            temp_storage=scratch,
        )
        inclusive = coop.ThreadData.from_fn(
            items_per_thread, lambda i: prefixes[i] + scaled[i]
        )
        running_prefix = running_prefix + chunk_total[0]

        coop.store(
            block,
            destination,
            inclusive,
            algorithm="warp_transpose",
            offset=tile_offset,
            valid_items=valid,
            temp_storage=scratch,
        )
    # cutlass-cub-guide-chunked-scan-end


# cutlass-cub-guide-jit-dispatch-begin
@cute.jit
def launch_chunked_scan(
    source: cute.Pointer,
    scale: cute.Pointer,
    destination: cute.Pointer,
    num_rows: cutlass.Int32,
    seq_len: cutlass.Int32,
    num_chunks: cutlass.Int32,
    block_threads: cutlass.Constexpr,
    items_per_thread: cutlass.Constexpr,
):
    chunked_scan_kernel(
        source,
        scale,
        destination,
        num_rows,
        seq_len,
        num_chunks,
        block_threads,
        items_per_thread,
    ).launch(grid=num_rows, block=block_threads)
    # cutlass-cub-guide-jit-dispatch-end


# cutlass-cub-guide-3d-block-begin
@cute.kernel
def reduce_3d_block(src: cute.Pointer, dst: cute.Pointer):
    block = coop.this_block()
    tid = block.rank()
    ins = cute.make_tensor(src, cute.make_layout(256))
    outs = cute.make_tensor(dst, cute.make_layout(1))

    total = coop.sum(block, ins[tid])
    if tid == 0:
        outs[0] = total


@cute.jit
def launch_reduce_3d(src: cute.Pointer, dst: cute.Pointer):
    reduce_3d_block(src, dst).launch(
        grid=1,
        block=(32, 4, 2),
    )
    # cutlass-cub-guide-3d-block-end


# cutlass-cub-guide-cudax-compare-begin
@cute.kernel
def sum_block_kernel(src: cute.Pointer, dst: cute.Pointer):
    # Zero args: block dims come from .launch(...)
    block = coop.this_block()
    ins = cute.make_tensor(src, cute.make_layout(128))
    outs = cute.make_tensor(dst, cute.make_layout(1))
    s = coop.sum(block, ins[block.rank()])
    if block.rank() == 0:
        outs[0] = s


@cute.jit
def launch_sum_block(src: cute.Pointer, dst: cute.Pointer):
    sum_block_kernel(src, dst).launch(grid=1, block=128)
    # cutlass-cub-guide-cudax-compare-end


# cutlass-cub-guide-smem-union-begin
@cute.kernel
def scan_and_reverse_in_union(
    src: cute.Pointer,
    dst: cute.Pointer,
    items: cutlass.Constexpr,
):
    block = coop.this_block()
    tid = block.rank()

    # Overlay Load, Scan, Store, and workspace at offset 0:
    scratch = coop.TempStorage()
    workspace = scratch.reserve(128, cutlass.Int32)

    vals = coop.load(
        block,
        src,
        items_per_thread=items,
        algorithm="transpose",
        temp_storage=scratch,
    )
    scratch.sync()

    sums = coop.inclusive_sum(
        block,
        vals,
        temp_storage=scratch,
    )
    scratch.sync()

    workspace[tid] = sums[items - 1]
    scratch.sync()
    tail = workspace[127 - tid]
    scratch.sync()

    shifted = coop.ThreadData.from_fn(
        items,
        lambda i: sums[i] + tail,
    )
    coop.store(
        block,
        dst,
        shifted,
        algorithm="transpose",
        temp_storage=scratch,
    )
    # cutlass-cub-guide-smem-union-end


# cutlass-cub-guide-custom-op-begin
@cute.jit
def compose_gain(lhs, rhs) -> cutlass.Int32:
    # Associative composition: (1 + lhs) * (1 + rhs) - 1
    return lhs + rhs + lhs * rhs


GAIN_OP = coop.compile_operator(compose_gain, cutlass.Int32)


@cute.kernel
def scan_gains(
    source: cute.Pointer,
    destination: cute.Pointer,
    items_per_thread: cutlass.Constexpr,
):
    block = coop.this_block()
    gains = coop.load(block, source, items_per_thread=items_per_thread)
    compounded = coop.inclusive_scan(block, gains, scan_op=GAIN_OP)
    coop.store(block, destination, compounded)
    # cutlass-cub-guide-custom-op-end


# cutlass-cub-guide-warp-ops-begin
@cute.kernel
def subwarp_scan_and_warp_max(
    source: cute.Pointer,
    scan_out: cute.Pointer,
    warp_max_out: cute.Pointer,
):
    block = coop.this_block()
    warp = coop.this_warp()
    lanes8 = warp.group_by(8)

    # Load advances each 8-lane group to its own 8-element slice of the block.
    # Compiler-managed per-warp scratch is sized and indexed automatically.
    item = coop.load(lanes8, source, items_per_thread=1, algorithm="transpose")
    prefix = coop.inclusive_sum(lanes8, item[0])

    out_payload = coop.ThreadData.from_values(prefix)
    coop.store(lanes8, scan_out, out_payload, algorithm="transpose")

    # Reduce across each full 32-lane hardware warp.
    warp_peak = coop.reduce(warp, prefix, binary_op="max")
    if warp.rank() == 0:
        peaks = cute.make_tensor(warp_max_out, cute.make_layout(4))
        peaks[block.rank("warp")] = warp_peak
    # cutlass-cub-guide-warp-ops-end


# cutlass-cub-guide-unsigned-begin
@cute.kernel
def sort_unsigned_keys(
    source: cute.Pointer,
    destination: cute.Pointer,
    items_per_thread: cutlass.Constexpr,
):
    block = coop.this_block()
    # CuTe Pointer arguments erase integer sign; dtype=cutlass.Uint32 restores
    # unsigned key ordering so 0x80000000 sorts above 0x7FFFFFFF.
    keys = coop.load(
        block,
        source,
        items_per_thread=items_per_thread,
        dtype=cutlass.Uint32,
    )
    sorted_keys = coop.radix_sort_keys(block, keys)
    coop.store(block, destination, sorted_keys, dtype=cutlass.Uint32)
    # cutlass-cub-guide-unsigned-end


# cutlass-cub-guide-fp16-promote-begin
@cute.kernel
def fp16_rms_sum_of_squares(
    source: cute.Pointer,
    destination: cute.Pointer,
    items_per_thread: cutlass.Constexpr,
):
    block = coop.this_block()
    rank = block.rank()

    # Load FP16 activations with native CuTe and promote to FP32 ThreadData.
    tile_layout = cute.make_layout(
        (128, items_per_thread), stride=(items_per_thread, 1)
    )
    fp16_tiles = cute.make_tensor(source, tile_layout)
    fp16_vec = fp16_tiles[(rank, None)].load()
    fp32_vals = coop.ThreadData.from_vector(fp16_vec, dtype=cutlass.Float32)

    squares = coop.ThreadData.from_fn(
        items_per_thread, lambda i: fp32_vals[i] * fp32_vals[i]
    )
    total_sq = coop.sum(block, squares)
    if rank == 0:
        out = cute.make_tensor(destination, cute.make_layout(1))
        out[0] = total_sq
    # cutlass-cub-guide-fp16-promote-end


def test_opening_prefix_sum():
    """Verify the opening side-by-side prefix_sum kernel and launcher."""

    values = (np.arange(128 * 4, dtype=np.int32) * 3) % 17 - 8
    observed = np.full_like(values, -999)
    with device_array(values) as src, device_array(observed) as dst:
        launch(src, dst)
    np.testing.assert_array_equal(observed, values.cumsum(dtype=np.int32))


@pytest.mark.parametrize(
    ("dtype", "block_threads", "items_per_thread", "seq_len"),
    (
        (np.float32, 64, 4, 256),
        (np.float32, 128, 4, 701),
        (np.float64, 64, 2, 303),
        (np.int32, 64, 4, 503),
    ),
)
def test_chunked_scan_on_demand_jit(
    dtype, block_threads, items_per_thread, seq_len
):
    """Launch one kernel across multiple dtypes, shapes, and lengths."""

    num_rows = 3
    chunk_items = block_threads * items_per_thread
    num_chunks = (seq_len + chunk_items - 1) // chunk_items

    raw = ((np.arange(num_rows * seq_len) * 7) % 19 - 9).astype(dtype)
    scales = np.array([2, -1, 3], dtype=dtype)
    observed = np.full_like(raw, -99)

    with (
        device_array(raw) as d_src,
        device_array(scales) as d_scale,
        device_array(observed) as d_dst,
    ):
        launch_chunked_scan(
            d_src,
            d_scale,
            d_dst,
            num_rows,
            seq_len,
            num_chunks,
            block_threads,
            items_per_thread,
        )

    expected = (raw.reshape(num_rows, seq_len) * scales[:, None]).cumsum(
        axis=1, dtype=dtype
    )
    np.testing.assert_allclose(observed.reshape(num_rows, seq_len), expected)


def test_chunked_scan_infinite_scale():
    """Verify typed zero initialization preserves +inf scale without NaN."""

    raw = np.ones((1, 130), dtype=np.float32)
    scales = np.array([np.inf], dtype=np.float32)
    observed = np.zeros_like(raw)

    with (
        device_array(raw) as d_src,
        device_array(scales) as d_scale,
        device_array(observed) as d_dst,
    ):
        launch_chunked_scan(d_src, d_scale, d_dst, 1, 130, 1, 64, 4)

    assert np.all(np.isposinf(observed))


def test_reduce_3d_block():
    """Verify automatic 3D block dimension inference on (32, 4, 2)."""

    values = (np.arange(256, dtype=np.float32) - 100.0) * 0.5
    observed = np.full(1, -1.0, dtype=np.float32)
    with device_array(values) as src, device_array(observed) as dst:
        launch_reduce_3d(src, dst)
    np.testing.assert_allclose(observed[0], values.sum())


def test_cudax_compare_sum_block():
    """Verify 1D block sum kernel shown alongside cudax::coop."""

    values = (np.arange(128, dtype=np.int32) * 3) - 50
    observed = np.full(1, -999, dtype=np.int32)
    with device_array(values) as src, device_array(observed) as dst:
        launch_sum_block(src, dst)
    assert observed[0] == values.sum()


def test_scan_and_reverse_in_union():
    """Verify shared TempStorage union between I/O, scan, and reserve."""

    @cute.jit
    def launch_union(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        scan_and_reverse_in_union(source, destination, items_per_thread).launch(
            grid=1, block=128
        )

    values = (np.arange(128 * 4, dtype=np.int32) * 5) % 23 - 11
    observed = np.full_like(values, -999)
    with device_array(values) as src, device_array(observed) as dst:
        launch_union(src, dst, 4)

    sums = values.cumsum(dtype=np.int32).reshape(128, 4)
    mirror_tails = sums[::-1, -1:]
    expected = (sums + mirror_tails).reshape(-1)
    np.testing.assert_array_equal(observed, expected)


def test_compiled_custom_operator():
    """Verify LTO-IR compiled custom associative scan operator."""

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        scan_gains(source, destination, items_per_thread).launch(
            grid=1, block=64
        )

    # Keep (1 + x) in {-1, 1} so 256 compounded steps do not overflow Int32.
    values = np.where(np.arange(64 * 4) % 3 == 0, -2, 0).astype(np.int32)
    observed = np.full_like(values, 99)
    with device_array(values) as src, device_array(observed) as dst:
        launch(src, dst, 4)

    expected = np.empty_like(values)
    acc = np.int32(0)
    for idx, val in enumerate(values):
        acc = np.int32(acc + val + acc * val)
        expected[idx] = acc
    np.testing.assert_array_equal(observed, expected)


def test_subwarp_scan_and_warp_max():
    """Verify sub-warp scan and full-warp max with automatic scratch."""

    @cute.jit
    def launch(
        source: cute.Pointer,
        scan_out: cute.Pointer,
        warp_max_out: cute.Pointer,
    ):
        subwarp_scan_and_warp_max(source, scan_out, warp_max_out).launch(
            grid=1, block=128
        )

    values = ((np.arange(128, dtype=np.int32) * 11) % 29) - 5
    observed_scan = np.full_like(values, -999)
    observed_peaks = np.full(4, -999, dtype=np.int32)
    with (
        device_array(values) as src,
        device_array(observed_scan) as dst_scan,
        device_array(observed_peaks) as dst_peaks,
    ):
        launch(src, dst_scan, dst_peaks)

    expected_scan = values.reshape(16, 8).cumsum(axis=1, dtype=np.int32)
    expected_peaks = expected_scan.reshape(4, 32).max(axis=1)
    np.testing.assert_array_equal(observed_scan, expected_scan.reshape(-1))
    np.testing.assert_array_equal(observed_peaks, expected_peaks)


def test_unsigned_radix_sort():
    """Verify unsigned 32-bit radix sort via explicit dtype=cutlass.Uint32."""

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        sort_unsigned_keys(source, destination, items_per_thread).launch(
            grid=1, block=64
        )

    rng = np.random.default_rng(42)
    keys = rng.integers(
        0, np.iinfo(np.uint32).max, size=64 * 4, dtype=np.uint32
    )
    keys[0] = np.uint32(0xFFFFFFFF)
    keys[1] = np.uint32(0x7FFFFFFF)
    keys[2] = np.uint32(0x80000000)
    keys[3] = np.uint32(0)
    observed = np.zeros_like(keys)

    with device_array(keys) as src, device_array(observed) as dst:
        launch(src, dst, 4)
    np.testing.assert_array_equal(observed, np.sort(keys))


def test_fp16_promote_reduce():
    """Verify native CuTe FP16 vector load promoted to FP32 ThreadData."""

    @contextmanager
    def fp16_device_array(host_values):
        cutlass.cuda.initialize_cuda_context()
        alloc = check_cuda(driver.cuMemAlloc(host_values.nbytes))
        try:
            check_cuda(
                driver.cuMemcpyHtoD(
                    alloc, host_values.ctypes.data, host_values.nbytes
                )
            )
            yield make_ptr(
                cutlass.Float16,
                int(alloc),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
        finally:
            check_cuda(driver.cuMemFree(alloc))

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        fp16_rms_sum_of_squares(source, destination, items_per_thread).launch(
            grid=1, block=128
        )

    values = ((np.arange(128 * 4) % 17) * 0.125 - 1.0).astype(np.float16)
    observed = np.full(1, -1.0, dtype=np.float32)
    with fp16_device_array(values) as src, device_array(observed) as dst:
        launch(src, dst, 4)

    expected = np.sum(values.astype(np.float32) ** 2, dtype=np.float32)
    np.testing.assert_allclose(observed[0], expected, rtol=1e-5)
