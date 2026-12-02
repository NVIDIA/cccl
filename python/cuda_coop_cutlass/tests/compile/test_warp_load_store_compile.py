# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile physical-warp operations and reject invalid launches or arguments.

Typed null pointers and an explicit SM80 target supply compilation inputs
without a kernel launch. A separate C++ layout probe measures CUB transpose
scratch for one and two warps. These cases cover compilation and layout
facts; the runtime tests check device results and linked instructions.
"""

import cutlass
import pytest
from cutlass import cute
from cutlass.base_dsl.compiler import GPUArch
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop
from cuda.coop.cutlass._compiler import _bundle, _rendering
from cuda.coop.cutlass._lowering._load_store import _CubLoadStoreRequest
from cuda.coop.cutlass._planning import this_warp
from tests._group_planning import _load_store, _plan

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]


def _pointer():
    return make_ptr(cutlass.Int32, 0, cute.AddressSpace.gmem, assumed_align=16)


def test_exact_per_group_scratch():
    """Measure how CUB transpose scratch grows with the warp count.

    Both requests use the same value type and algorithm. Only the number of
    physical warps changes, so two warps must require twice the storage with
    the same alignment. The layout comes from the compiled C++ type.
    """

    operation = _load_store(dtype=cutlass.Int32, algorithm="transpose")
    requests = [
        _CubLoadStoreRequest(
            _plan(this_warp(), operation, launch=block), cutlass.Int32
        )
        for block in ((32, 1, 1), (8, 4, 2))
    ]
    probes = _rendering.bundle_scratch_layout_probes(requests)
    compilation = _bundle.compile_bundle_source_with_layouts(
        _rendering.render_bundle_source(requests),
        arch="compute_80",
        required_headers=tuple(_rendering.registered_bundle_headers().values()),
        layout_probes=tuple(probes.values()),
    )
    one, two = [
        compilation.layouts[request.scratch_requirement_key]
        for request in requests
    ]
    assert one.size_in_bytes > 0
    assert two.size_in_bytes == 2 * one.size_in_bytes
    assert one.alignment == two.alignment


@pytest.mark.parametrize("logical", (False, True))
@pytest.mark.parametrize("algorithm", ("direct", "transpose"))
def test_declared_memory_dtype(logical, algorithm):
    """Declare unsigned memory behind a pointer for warp groups."""

    @cute.kernel
    def kernel(memory: cute.Pointer):
        if cutlass.const_expr(logical):
            group = coop.this_warp().group_by(8)
        else:
            group = coop.this_warp()
        payload = coop.load(
            group,
            memory,
            items_per_thread=2,
            dtype=cutlass.Uint32,
            algorithm=algorithm,
        )
        assert payload.dtype is cutlass.Uint32
        coop.store(
            group, memory, payload, dtype=cutlass.Uint32, algorithm=algorithm
        )

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=1, block=64)

    pointer = make_ptr(
        cutlass.Uint32, 0, cute.AddressSpace.gmem, assumed_align=16
    )
    assert cute.compile[(GPUArch("sm_80"),)](launch, pointer) is not None


@pytest.mark.parametrize(
    "algorithm", ("direct", "striped", "vectorize", "transpose")
)
@pytest.mark.parametrize("items_per_thread", (1, 4))
def test_physical_warp_compile(algorithm, items_per_thread):
    @cute.kernel
    def kernel(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        payload = coop.load(
            coop.this_warp(),
            source,
            items_per_thread=items_per_thread,
            algorithm=algorithm,
            valid_items=32 * items_per_thread - 17,
            oob_default=-13,
            offset=5,
        )
        coop.store(
            coop.this_warp(),
            destination,
            payload,
            algorithm=algorithm,
            valid_items=32 * items_per_thread - 17,
            offset=9,
        )

    @cute.jit
    def launch(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(source, destination, items_per_thread).launch(
            grid=1, block=(8, 4, 2)
        )

    result = cute.compile[(GPUArch("sm_80"),)](
        launch, _pointer(), _pointer(), items_per_thread
    )
    assert result is not None


@pytest.mark.parametrize("block", (1, 31, 33, 48))
def test_incomplete_warps_fail(block):
    @cute.kernel
    def kernel(memory: cute.Pointer):
        coop.load(coop.this_warp(), memory, items_per_thread=2)

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=1, block=block)

    with pytest.raises(Exception, match="complete"):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer())


def test_dynamic_dimensions_fail():
    @cute.kernel
    def kernel(memory: cute.Pointer):
        coop.load(coop.this_warp(), memory, items_per_thread=2)

    @cute.jit
    def launch(memory: cute.Pointer, block_size: cutlass.Int32):
        kernel(memory).launch(grid=1, block=(block_size, 1, 1))

    with pytest.raises(Exception, match="exact block dimensions"):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer(), 64)


@pytest.mark.parametrize(
    "algorithm", ("warp_transpose", "warp_transpose_timesliced")
)
def test_block_algorithms_fail(algorithm):
    @cute.kernel
    def kernel(memory: cute.Pointer):
        coop.load(
            coop.this_warp(), memory, algorithm=algorithm, items_per_thread=2
        )

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=1, block=64)

    with pytest.raises(Exception, match="algorithm"):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer())


@pytest.mark.parametrize(
    "algorithm", ("direct", "striped", "vectorize", "transpose")
)
def test_warp_storage_descriptor_fails(algorithm):
    @cute.kernel
    def kernel(memory: cute.Pointer):
        coop.load(
            coop.this_warp(),
            memory,
            algorithm=algorithm,
            temp_storage=coop.TempStorage(1024),
            items_per_thread=2,
        )

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=1, block=64)

    with pytest.raises(Exception, match="(?i)temp_?storage"):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer())


@pytest.mark.parametrize("valid", (-1, 65, 128))
def test_count_excludes_other_warps(valid):
    """Limit each valid count to one warp's tile, even in a larger block.

    Each warp has 32 lanes with two items per lane, so a count must be between
    0 and 64. A negative count fails, and the block's 128 items cannot let a
    count above 64 borrow capacity from the neighboring warp.
    """

    @cute.kernel
    def kernel(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        coop.load(
            coop.this_warp(),
            memory,
            valid_items=valid,
            items_per_thread=items_per_thread,
        )

    @cute.jit
    def launch(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        kernel(memory, items_per_thread).launch(grid=1, block=64)

    with pytest.raises(Exception, match="valid_items"):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer(), 2)


def test_extent_includes_second_warp():
    """Include every warp's tile when checking a shaped input's extent.

    The tensor fits two complete tiles at offset zero. An offset of one moves
    the second warp past the end, although the first warp still fits.
    """

    @cute.kernel
    def kernel(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        inputs = cute.make_tensor(memory, cute.make_layout(128))
        coop.load(
            coop.this_warp(),
            inputs,
            offset=1,
            items_per_thread=items_per_thread,
        )

    @cute.jit
    def launch(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        kernel(memory, items_per_thread).launch(grid=1, block=64)

    with pytest.raises(Exception, match="(?i)(extent|elements|size)"):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer(), 2)


def test_permuted_layout_fails():
    """Reject a row-major tensor, whose elements CUB would read out of order.

    Each of the two warps reads a 32-item tile from the same 64-element
    tensor. Its strides are compact, but in row-major order.
    """

    @cute.kernel
    def kernel(memory: cute.Pointer):
        layout = cute.make_layout((8, 8), stride=(8, 1))
        coop.load(
            coop.this_warp(),
            cute.make_tensor(memory, layout),
            items_per_thread=1,
        )

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=1, block=64)

    with pytest.raises(Exception, match="other than column-major"):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer())
