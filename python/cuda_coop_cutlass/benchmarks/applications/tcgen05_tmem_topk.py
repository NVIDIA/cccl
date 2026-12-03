# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Benchmark Blackwell tcgen05 Tensor Memory (TMEM) + cooperative Top-K fusion.

Measures the shipped ``examples/tensor_memory_topk.py`` pattern on SM 10.0 /
SM 10.3 GPUs (e.g. B200, GB200, GB300), comparing:
  - ``fused_tmem`` (default): keeps ``128 x 8`` FP32 ``tcgen05.mma``
    accumulators resident in ``TmemAllocator`` across dependent
    ``coop.topk_max_keys`` selection windows in a single kernel launch.
  - ``unfused_hbm``: writes each ``tcgen05`` window to HBM and launches a
    separate ``coop.topk_max_keys`` kernel per window before reloading TMEM.

Gracefully calls ``state.skip(...)`` on GPUs without ``tcgen05`` TMEM support.

Run A/B comparison on GB300 / B200 with nvbench-compare-robust:
  python applications/tcgen05_tmem_topk.py --impl unfused_hbm \\
    -d 0 --jsonbin hbm.json
  python applications/tcgen05_tmem_topk.py --impl fused_tmem \\
    -d 0 --jsonbin tmem.json
  nvbench-compare-robust hbm.json tmem.json
"""

import sys
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cuda.bench as bench
import cutlass
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import numpy as np
from _device_side import run_benchmark
from _frontier_common import (
    alloc_device_array,
    capture_graph,
    checked,
    copy_device_array,
    device_compute_capability,
    extract_option,
)
from cutlass import cute
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop
from cuda.bindings import driver

_M, _N, _K = 128, 8, 16
_ITEMS = _M * _N
IMPLS = ("fused_tmem", "unfused_hbm")


@cute.struct
class _TmemSharedStorage:
    barrier: cutlass.Int64
    tmem_address: cutlass.Int32


@cute.kernel
def _fused_tmem_topk_kernel(
    output: cute.Pointer,
    windows: cutlass.Int32,
    keep: cutlass.Int32,
    mma: cute.TiledMma,
    a_layout: cute.ComposedLayout,
    b_layout: cute.ComposedLayout,
):
    thread, _, _ = cute.arch.thread_idx()
    batch, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

    smem = cutlass.memory.SmemAllocator()
    storage = smem.allocate(_TmemSharedStorage)
    a = smem.allocate_tensor(
        cutlass.Float16, a_layout.outer, 128, a_layout.inner
    )
    b = smem.allocate_tensor(
        cutlass.Float16, b_layout.outer, 128, b_layout.inner
    )
    a_coords = mma.get_slice(0).partition_A(cute.make_identity_tensor((_M, _K)))
    b_coords = mma.get_slice(0).partition_B(cute.make_identity_tensor((_N, _K)))
    a_frag = mma.make_fragment_A(a)
    b_frag = mma.make_fragment_B(b)
    acc = mma.make_fragment_C(mma.partition_shape_C((_M, _N)))

    tmem = cutlass.memory.TmemAllocator(
        storage.tmem_address.ptr,
        barrier_for_retrieve=pipeline.NamedBarrier(1, _M),
    )
    tmem.allocate(32)
    if warp == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(storage.barrier.ptr, 1)
    cute.arch.mbarrier_init_fence()
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
    acc = cute.make_tensor(tmem_ptr, acc.layout)
    tmem.relinquish_alloc_permit()

    load_copy = tcgen05.make_tmem_copy(
        cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), cutlass.Float32
        ),
        acc[(None, None), 0, 0],
    )
    store_atom = cute.make_copy_atom(
        tcgen05.St32x32bOp(tcgen05.Repetition.x8), cutlass.Float32
    )
    source = load_copy.get_slice(thread).partition_S(acc[(None, None), 0, 0])
    coords = mma.get_slice(0).partition_C(cute.make_identity_tensor((_M, _N)))
    reg_shape = (
        load_copy.get_slice(thread)
        .partition_D(coords[(None, None), 0, 0])
        .shape
    )
    regs = cute.make_rmem_tensor(reg_shape, cutlass.Float32)

    group = coop.this_block()
    scratch = coop.TempStorage()
    phase = cutlass.Int32(0)

    for window in range(windows):
        for idx in cutlass.range_constexpr(_M * _K // _M):
            offset = thread + idx * _M
            r_idx, k_idx = a_coords[offset]
            val = cutlass.Float16((batch & 7) + window + 1)
            if window == 0:
                val = cutlass.Float16((r_idx % 17 - 8) + (k_idx % 3))
            a[offset] = val
        for idx in cutlass.range_constexpr(_N * _K // _M):
            offset = thread + idx * _M
            c_idx, _ = b_coords[offset]
            val = cutlass.Float16(1)
            if window == 0:
                val = cutlass.Float16(c_idx % 7 - 3 + (batch & 7))
            b[offset] = val
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        if warp == 0:
            mma.set(tcgen05.Field.ACCUMULATE, window > 0)
            cute.gemm(
                mma,
                acc,
                a_frag[None, None, None, 0],
                b_frag[None, None, None, 0],
                acc,
            )
            with cute.arch.elect_one():
                tcgen05.commit(storage.barrier.ptr)
        cute.arch.mbarrier_wait(storage.barrier.ptr, phase)
        phase ^= 1

        cute.copy(load_copy, source, regs)
        values = coop.ThreadData.from_register_tensor(regs)
        selected = coop.topk_max_keys(
            group, values, k=keep, temp_storage=scratch
        )
        for item in cutlass.range_constexpr(_N):
            slot = thread * _N + item
            values[item] = selected[item] if slot < keep else cutlass.Float32(0)

        if window + 1 < windows:
            regs.store(values.to_tensor_ssa(like=regs))
            cute.copy(store_atom, regs, source)
            cute.arch.fence_view_async_tmem_store()
            cute.arch.sync_threads()
        else:
            out_base = batch * _ITEMS + thread * _N
            for item in cutlass.range_constexpr(_N):
                output[out_base + item] = values[item]

    tmem.free(tmem_ptr)


@cute.kernel
def _unfused_mma_window_kernel(
    workspace: cute.Pointer,
    window: cutlass.Int32,
    mma: cute.TiledMma,
    a_layout: cute.ComposedLayout,
    b_layout: cute.ComposedLayout,
):
    thread, _, _ = cute.arch.thread_idx()
    batch, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

    smem = cutlass.memory.SmemAllocator()
    storage = smem.allocate(_TmemSharedStorage)
    a = smem.allocate_tensor(
        cutlass.Float16, a_layout.outer, 128, a_layout.inner
    )
    b = smem.allocate_tensor(
        cutlass.Float16, b_layout.outer, 128, b_layout.inner
    )
    a_coords = mma.get_slice(0).partition_A(cute.make_identity_tensor((_M, _K)))
    b_coords = mma.get_slice(0).partition_B(cute.make_identity_tensor((_N, _K)))
    a_frag = mma.make_fragment_A(a)
    b_frag = mma.make_fragment_B(b)
    acc = mma.make_fragment_C(mma.partition_shape_C((_M, _N)))

    tmem = cutlass.memory.TmemAllocator(
        storage.tmem_address.ptr,
        barrier_for_retrieve=pipeline.NamedBarrier(1, _M),
    )
    tmem.allocate(32)
    if warp == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(storage.barrier.ptr, 1)
    cute.arch.mbarrier_init_fence()
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
    acc = cute.make_tensor(tmem_ptr, acc.layout)
    tmem.relinquish_alloc_permit()

    load_copy = tcgen05.make_tmem_copy(
        cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), cutlass.Float32
        ),
        acc[(None, None), 0, 0],
    )
    store_atom = cute.make_copy_atom(
        tcgen05.St32x32bOp(tcgen05.Repetition.x8), cutlass.Float32
    )
    source = load_copy.get_slice(thread).partition_S(acc[(None, None), 0, 0])
    coords = mma.get_slice(0).partition_C(cute.make_identity_tensor((_M, _N)))
    reg_shape = (
        load_copy.get_slice(thread)
        .partition_D(coords[(None, None), 0, 0])
        .shape
    )
    regs = cute.make_rmem_tensor(reg_shape, cutlass.Float32)

    base = batch * _ITEMS + thread * _N
    if window > 0:
        prev = coop.ThreadData(_N)
        for item in cutlass.range_constexpr(_N):
            prev[item] = workspace[base + item]
        regs.store(prev.to_tensor_ssa(like=regs))
        cute.copy(store_atom, regs, source)
        cute.arch.fence_view_async_tmem_store()

    for idx in cutlass.range_constexpr(_M * _K // _M):
        offset = thread + idx * _M
        r_idx, k_idx = a_coords[offset]
        val = cutlass.Float16((batch & 7) + window + 1)
        if window == 0:
            val = cutlass.Float16((r_idx % 17 - 8) + (k_idx % 3))
        a[offset] = val
    for idx in cutlass.range_constexpr(_N * _K // _M):
        offset = thread + idx * _M
        c_idx, _ = b_coords[offset]
        val = cutlass.Float16(1)
        if window == 0:
            val = cutlass.Float16(c_idx % 7 - 3 + (batch & 7))
        b[offset] = val
    cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.sync_threads()

    if warp == 0:
        mma.set(tcgen05.Field.ACCUMULATE, window > 0)
        cute.gemm(
            mma,
            acc,
            a_frag[None, None, None, 0],
            b_frag[None, None, None, 0],
            acc,
        )
        with cute.arch.elect_one():
            tcgen05.commit(storage.barrier.ptr)
    cute.arch.mbarrier_wait(storage.barrier.ptr, 0)

    cute.copy(load_copy, source, regs)
    values = coop.ThreadData.from_register_tensor(regs)
    for item in cutlass.range_constexpr(_N):
        workspace[base + item] = values[item]
    cute.arch.fence_view_async_tmem_load()
    cute.arch.sync_threads()
    tmem.free(tmem_ptr)


@cute.kernel
def _unfused_topk_window_kernel(
    workspace: cute.Pointer, output: cute.Pointer, keep: cutlass.Int32
):
    thread, _, _ = cute.arch.thread_idx()
    batch, _, _ = cute.arch.block_idx()
    block = coop.this_block()
    scratch = coop.TempStorage()
    tile_base = batch * _ITEMS
    vals = coop.load(block, workspace + tile_base, items_per_thread=_N)
    selected = coop.topk_max_keys(block, vals, k=keep, temp_storage=scratch)
    out_base = tile_base + thread * _N
    for item in cutlass.range_constexpr(_N):
        slot = thread * _N + item
        v = selected[item] if slot < keep else cutlass.Float32(0)
        workspace[out_base + item] = v
        output[out_base + item] = v


@cute.jit
def _launch_fused(
    output: cute.Pointer,
    windows: cutlass.Int32,
    keep: cutlass.Int32,
    batches: cutlass.Int32,
    stream: driver.CUstream,
):
    mma = cute.make_tiled_mma(
        tcgen05.MmaF16BF16Op(
            cutlass.Float16,
            cutlass.Float32,
            (_M, _N, _K),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
    )
    a_lay = sm100_utils.make_smem_layout_a(
        mma, (_M, _N, _K), cutlass.Float16, 1
    )
    b_lay = sm100_utils.make_smem_layout_b(
        mma, (_M, _N, _K), cutlass.Float16, 1
    )
    _fused_tmem_topk_kernel(output, windows, keep, mma, a_lay, b_lay).launch(
        grid=batches, block=_M, stream=stream
    )


@cute.jit
def _launch_unfused_step(
    workspace: cute.Pointer,
    output: cute.Pointer,
    window: cutlass.Int32,
    keep: cutlass.Int32,
    batches: cutlass.Int32,
    stream: driver.CUstream,
):
    mma = cute.make_tiled_mma(
        tcgen05.MmaF16BF16Op(
            cutlass.Float16,
            cutlass.Float32,
            (_M, _N, _K),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
    )
    a_lay = sm100_utils.make_smem_layout_a(
        mma, (_M, _N, _K), cutlass.Float16, 1
    )
    b_lay = sm100_utils.make_smem_layout_b(
        mma, (_M, _N, _K), cutlass.Float16, 1
    )
    _unfused_mma_window_kernel(workspace, window, mma, a_lay, b_lay).launch(
        grid=batches, block=_M, stream=stream
    )
    _unfused_topk_window_kernel(workspace, output, keep).launch(
        grid=batches, block=_M, stream=stream
    )


def _verify_tmem_output(observed: np.ndarray, windows: int, keep: int) -> None:
    """Validate final multiset against an independent NumPy reference."""
    batches = observed.shape[0]
    rows = np.arange(_M)[:, None]
    cols = np.arange(_N)[:, None]
    k_idx = np.arange(_K)[None, :]
    a_mat = (rows % 17 - 8 + k_idx % 3).astype(np.float32)

    expected_by_mod = {}
    for mod_batch in range(min(batches, 8)):
        b_mat = np.broadcast_to(cols % 7 - 3 + mod_batch, (_N, _K)).astype(
            np.float32
        )
        cur = np.sort((a_mat @ b_mat.T).ravel())
        for w in range(windows):
            if w > 0:
                cur = np.sort(cur + _K * (mod_batch + w + 1))
            cur = np.sort(
                np.concatenate(
                    (cur[-keep:], np.zeros(_ITEMS - keep, dtype=np.float32))
                )
            )
        expected_by_mod[mod_batch] = cur

    for batch in range(batches):
        np.testing.assert_array_equal(
            np.sort(observed[batch]),
            expected_by_mod[batch & 7],
            err_msg=f"TMEM Top-K mismatch at batch={batch}",
        )


_COMPILED_CACHE: dict[tuple, object] = {}


def make_callback(selected_impl: str):
    def bench_tcgen05_tmem_topk(state: bench.State):
        device_id = int(state.get_device())
        if device_compute_capability(device_id) not in {(10, 0), (10, 3)}:
            state.skip("Skipping: tcgen05 TMEM requires SM 10.0 or SM 10.3.")
            return

        impl = (
            state.get_string("Impl")
            if selected_impl == "all"
            else selected_impl
        )
        batches = int(state.get_int64("Batches"))
        windows = int(state.get_int64("Windows"))
        keep = int(state.get_int64("Keep"))
        launches = int(state.get_int64("Launches"))

        stream = driver.CUstream(state.get_stream().addressof())
        host_out = np.zeros((batches, _ITEMS), dtype=np.float32)

        with ExitStack() as stack:
            d_out = alloc_device_array(stack, host_out)
            d_ws = alloc_device_array(stack, host_out)
            p_out = make_ptr(
                cutlass.Float32,
                int(d_out),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            p_ws = make_ptr(
                cutlass.Float32,
                int(d_ws),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )

            cache_key = (device_id, impl)
            compiled = _COMPILED_CACHE.get(cache_key)
            if compiled is None:
                if impl == "fused_tmem":
                    compiled = cute.compile(
                        _launch_fused,
                        p_out,
                        cutlass.Int32(windows),
                        cutlass.Int32(keep),
                        cutlass.Int32(batches),
                        stream,
                    )
                else:
                    compiled = cute.compile(
                        _launch_unfused_step,
                        p_ws,
                        p_out,
                        cutlass.Int32(0),
                        cutlass.Int32(keep),
                        cutlass.Int32(batches),
                        stream,
                    )
                _COMPILED_CACHE[cache_key] = compiled

            b_arg = cutlass.Int32(batches)
            w_arg = cutlass.Int32(windows)
            k_arg = cutlass.Int32(keep)
            w_steps = [cutlass.Int32(w) for w in range(windows)]

            if impl == "fused_tmem":

                def step_fn():
                    compiled(p_out, w_arg, k_arg, b_arg, stream)

            else:

                def step_fn():
                    for w_idx in w_steps:
                        compiled(p_ws, p_out, w_idx, k_arg, b_arg, stream)

            step_fn()
            checked(driver.cuStreamSynchronize(stream))
            _verify_tmem_output(
                copy_device_array(d_out, host_out), windows, keep
            )

            if launches > 1:
                graph_exec = capture_graph(stack, stream, step_fn, launches)

                def run_timed(_: bench.Launch):
                    checked(driver.cuGraphLaunch(graph_exec, stream))

            else:

                def run_timed(_: bench.Launch):
                    step_fn()

            state.add_element_count(batches * windows * _ITEMS * launches)
            state.exec(run_timed, batched=False)

    return bench_tcgen05_tmem_topk


def make_configure(selected_impl: str):
    def configure(benchmark):
        benchmark.set_name("base")
        if selected_impl == "all":
            benchmark.add_string_axis("Impl", list(IMPLS))
        benchmark.add_int64_axis("Batches", [4, 152, 608])
        benchmark.add_int64_axis("Windows", [4, 8])
        benchmark.add_int64_axis("Keep", [16, 128])
        benchmark.add_int64_axis("Launches", [1, 16])

    return configure


if __name__ == "__main__":
    chosen_impl, nvbench_argv = extract_option(
        sys.argv, "--impl", (*IMPLS, "all"), "fused_tmem"
    )
    run_benchmark(
        make_callback(chosen_impl), make_configure(chosen_impl), nvbench_argv
    )
