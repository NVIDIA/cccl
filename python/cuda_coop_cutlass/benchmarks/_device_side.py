# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Time a device-side workload using CUB's occupancy-sized grid and cold timing.

Each workload supplies its per-thread result. As in CUB's device-side harness,
the sink only writes when the SM identifier equals 0xFFFFFFFF.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import cutlass
from cutlass import cute
from cutlass.base_dsl.compiler import GPUArch
from cutlass.cute.runtime import make_ptr

from cuda.bindings import driver

if TYPE_CHECKING:
    import cuda.bench as bench

_SINK_BYTES = 64

_INTEGER_TYPES = (
    cutlass.Int8,
    cutlass.Int16,
    cutlass.Int32,
    cutlass.Int64,
    cutlass.Uint8,
    cutlass.Uint16,
    cutlass.Uint32,
    cutlass.Uint64,
)

# Biased exponent widths of the IEEE-754 types in the mirrors' type lists.
_EXPONENT_BITS = {cutlass.Float32: 8, cutlass.Float64: 11}


def generate_per_thread_data(value_type):
    """Return a seed that differs between threads, as CUB's helper does.

    This mirrors ``generate_per_thread_data<T>()`` in
    ``nvbench_helper/device_side_benchmark.cuh``: every 32-bit word is a clock
    read XORed with ``threadIdx.x * 0x9e3779b9``, and floating-point exponents
    are clamped to ``[bias - 1, bias]``, so magnitudes lie in ``[0.5, 2.0)``.
    """
    exp_bits = _EXPONENT_BITS.get(value_type)
    if value_type not in _INTEGER_TYPES and exp_bits is None:
        raise TypeError(f"Unsupported device-side seed type: {value_type}")
    tid_hash = cutlass.Uint32(cute.arch.thread_idx()[0]) * cutlass.Uint32(
        0x9E3779B9
    )
    count = max(value_type.width // 32, 1)
    words = cute.make_rmem_tensor(count, cutlass.Uint32)
    for i in range(count):
        words[i] = cutlass.Uint32(cute.arch.clock()) ^ tid_hash
    if exp_bits is not None:
        clear_msb = ~(1 << 30) & 0xFFFFFFFF
        set_low = ((1 << (exp_bits - 2)) - 1) << (32 - exp_bits)
        words[count - 1] = (words[count - 1] & cutlass.Uint32(clear_msb)) | (
            cutlass.Uint32(set_low)
        )
    # Narrow integers take the low bytes of the word, as memcpy does in CUB.
    return cute.recast_tensor(words, value_type)[0]


def _checked(result):
    if int(result[0]):
        raise RuntimeError(f"CUDA Driver call failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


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
    device = _checked(driver.cuCtxGetDevice())
    if state.get_device() is None or int(device) != int(state.get_device()):
        raise RuntimeError("Current CUDA context differs from NVBench's device")
    major = _checked(
        driver.cuDeviceGetAttribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            device,
        )
    )
    minor = _checked(
        driver.cuDeviceGetAttribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            device,
        )
    )
    arch = f"sm_{major}{minor}"
    stream = driver.CUstream(state.get_stream().addressof())
    sink = _checked(driver.cuMemAlloc(_SINK_BYTES))
    try:
        sink_ptr = make_ptr(
            value_type, int(sink), cute.AddressSpace.gmem, assumed_align=16
        )
        launcher = _make_launcher(
            workload, value_type, block_size, rounds, bound_threads
        )
        compiled = cute.compile[(GPUArch(arch),)](
            launcher, sink_ptr, cutlass.Int32(1), stream
        )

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
                    device,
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
    import cuda.bench as bench

    errors = []
    executed = 0

    def run_state(state):
        nonlocal executed
        executed += 1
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
    listing = any(
        flag in argv[1:]
        for flag in (
            "--help",
            "-h",
            "--help-axis",
            "--help-axes",
            "--list",
            "-l",
            "--version",
        )
    )
    if not executed and not listing:
        raise RuntimeError("NVBench executed no benchmark states")
