# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Time a device-side workload using CUB's occupancy-sized grid and cold timing.

Each workload supplies its per-thread result. As in CUB's device-side harness,
the sink only writes when the SM identifier equals 0xFFFFFFFF.
"""

import sys

import cuda.bench as bench
import cutlass
from cutlass import cute
from cutlass.cute.runtime import make_ptr

from cuda.bindings import driver

_SINK_BYTES = 64


def _checked(result):
    if int(result[0]):
        raise RuntimeError(f"CUDA Driver call failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


@cute.jit
def generate_per_thread_data(value_type: cutlass.Constexpr):
    """Generate a non-uniform per-thread seed matching NVBench C++ helpers.

    Mix ``thread_idx`` into ``clock()`` so the compiler cannot prove warp
    uniformity and fold shuffle collectives. Floating-point exponents are
    clamped into ``[bias - 1, bias]`` (magnitudes in ``[0.5, 2.0)``) to avoid
    NaN or overflow in chained reductions.
    """
    tid = cutlass.Uint32(cute.arch.thread_idx()[0])
    word0 = cutlass.Uint32(cute.arch.clock()) ^ tid
    if cutlass.const_expr(value_type is cutlass.Float32):
        clamped = (word0 & cutlass.Uint32(0xBFFFFFFF)) | cutlass.Uint32(
            0x3F000000
        )
        buf = cute.make_rmem_tensor((1,), cutlass.Uint32)
        buf[0] = clamped
        return cute.recast_tensor(buf, cutlass.Float32)[0]
    if cutlass.const_expr(value_type is cutlass.Float64):
        word1 = cutlass.Uint32(cute.arch.clock()) ^ tid
        clamped_hi = (word1 & cutlass.Uint32(0xBFFFFFFF)) | cutlass.Uint32(
            0x3FE00000
        )
        packed = (
            cutlass.Uint64(clamped_hi) << cutlass.Uint64(32)
        ) | cutlass.Uint64(word0)
        buf = cute.make_rmem_tensor((1,), cutlass.Uint64)
        buf[0] = packed
        return cute.recast_tensor(buf, cutlass.Float64)[0]
    if cutlass.const_expr(value_type is cutlass.Int64):
        word1 = cutlass.Uint32(cute.arch.clock()) ^ tid
        packed = (cutlass.Uint64(word1) << cutlass.Uint64(32)) | cutlass.Uint64(
            word0
        )
        return cutlass.Int64(packed)
    return value_type(word0)


def _make_launcher(workload, value_type, block_size, rounds, bound_threads):
    # With a static block size CuTe emits .reqntid; max_number_threads emits
    # .maxntid instead, as nvcc does for CUB's __launch_bounds__ kernels.
    bound = {"max_number_threads": [block_size, 1, 1]} if bound_threads else {}

    @cute.kernel
    def kernel(sink: cute.Pointer):
        data = workload(value_type, rounds)
        if cute.arch.smid() == cutlass.Int32(-1):
            cute.make_tensor(sink, cute.make_layout(1))[0] = data

    @cute.jit
    def launcher(
        sink: cute.Pointer, grid: cutlass.Int32, stream: driver.CUstream
    ):
        kernel(sink).launch(
            grid=(grid, 1, 1), block=(block_size, 1, 1), stream=stream, **bound
        )

    return launcher


def _kernel_launch_parameters(stream, launch):
    """Return the function and dynamic shared memory of the captured launch."""
    _checked(
        driver.cuStreamBeginCapture(
            stream,
            driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
    )
    try:
        launch()
    except BaseException:
        ended = driver.cuStreamEndCapture(stream)
        if int(ended[0]) == 0 and int(ended[1]) != 0:
            _checked(driver.cuGraphDestroy(ended[1]))
        raise
    graph = _checked(driver.cuStreamEndCapture(stream))
    try:
        _, count = _checked(driver.cuGraphGetNodes(graph, 0))
        if count != 1:
            raise RuntimeError(f"Expected one kernel node, found {count}")
        nodes, _ = _checked(driver.cuGraphGetNodes(graph, count))
        parameters = _checked(driver.cuGraphKernelNodeGetParams(nodes[0]))
        return parameters.func, parameters.sharedMemBytes
    finally:
        _checked(driver.cuGraphDestroy(graph))


def run_device_side_benchmark(
    state: bench.State,
    workload,
    value_type,
    *,
    block_size,
    rounds,
    grid_size=None,
    bound_threads=False,
):
    """Compile, size the grid, and time one device-side kernel per state.

    ``workload(value_type, rounds)`` supplies the device code for each thread.
    ``grid_size=None`` uses the occupancy-sized grid. ``bound_threads=True``
    declares the block size as a maximum (``.maxntid``) rather than an exact
    size (``.reqntid``).
    """
    stream = driver.CUstream(state.get_stream().addressof())
    sink = _checked(driver.cuMemAlloc(_SINK_BYTES))
    try:
        sink_ptr = make_ptr(
            value_type, int(sink), cute.AddressSpace.gmem, assumed_align=16
        )
        launcher = _make_launcher(
            workload, value_type, block_size, rounds, bound_threads
        )
        compiled = cute.compile(launcher, sink_ptr, cutlass.Int32(1), stream)

        # Module loading must finish before the capture below.
        compiled(sink_ptr, cutlass.Int32(1), stream)
        _checked(driver.cuStreamSynchronize(stream))
        function, shared_bytes = _kernel_launch_parameters(
            stream, lambda: compiled(sink_ptr, cutlass.Int32(1), stream)
        )

        if grid_size is None:
            blocks_per_sm = _checked(
                driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    function, block_size, shared_bytes
                )
            )
            if blocks_per_sm == 0:
                state.skip(
                    "Skipping: no resident blocks for this type on this device."
                )
                return
            num_sms = _checked(
                driver.cuDeviceGetAttribute(
                    driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    state.get_device(),
                )
            )
            grid_size = blocks_per_sm * num_sms
        grid = cutlass.Int32(grid_size)

        def launcher_fn(_: bench.Launch):
            compiled(sink_ptr, grid, stream)

        state.exec(launcher_fn, batched=False)
    finally:
        _checked(driver.cuStreamSynchronize(stream))
        _checked(driver.cuMemFree(sink))


def run_benchmark(callback, configure, argv):
    """Run a mirror and propagate failures after NVBench reports its results."""
    errors = []

    def run_state(state):
        try:
            callback(state)
        except Exception as error:
            # NVBench logs this exception and continues with the other states.
            errors.append(f"{state.get_axis_values_as_string()}: {error}")
            raise

    configure(bench.register(run_state))

    # The DSL parses sys.argv during compilation, and argparse would read
    # NVBench's "-d" as an abbreviation of the DSL's "-diagnostic" option.
    saved = sys.argv
    sys.argv = argv[:1]
    try:
        bench.run_all_benchmarks(argv)
    finally:
        sys.argv = saved
    if errors:
        raise RuntimeError("Benchmark states failed:\n" + "\n".join(errors))
