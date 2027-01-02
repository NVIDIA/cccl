# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile logical-warp layouts and reject unsupported group contracts.

Typed null pointers and an explicit SM80 target permit compilation without
a kernel launch. Native C++ layout probes measure scratch for every group
in the block. Other cases distinguish supported warp subdivisions from
incomplete mappings, partial physical warps, and unknown launch dimensions.
"""

import cutlass
import pytest
from cutlass import cute
from cutlass.base_dsl.compiler import GPUArch
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop
from cuda.coop.cutlass._compiler import _bundle, _rendering
from cuda.coop.cutlass._compiler._types import ScratchLayoutProbe
from cuda.coop.cutlass._lowering import _load_store
from cuda.coop.cutlass._planning import (
    ArgumentBinding,
    GroupLoadStoreKind,
    LaunchFacts,
    this_warp,
)

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]

_WIDTHS = (1, 2, 4, 8, 16, 32)
_ALGORITHMS = ("direct", "striped", "vectorize", "transpose")


def _pointer():
    return make_ptr(cutlass.Int32, 0, cute.AddressSpace.gmem, assumed_align=16)


@pytest.mark.parametrize("width", _WIDTHS)
def test_exact_subgroup_scratch(width):
    """Compare total scratch with the native size of one logical group's slot.

    Probe Load and Store independently because their native storage types may
    differ. For each width, the block allocation must hold one slot per group
    and retain the native alignment. Check blocks with one and two warps.
    """

    requests = [
        _load_store._make_request(
            group=this_warp().group_by(width),
            launch=LaunchFacts(exact_block_dim=block),
            kind=GroupLoadStoreKind(kind),
            value_type=cutlass.Int32,
            items_per_thread=2,
            algorithm="transpose",
            valid_items_binding=ArgumentBinding.omitted(),
            oob_default_binding=ArgumentBinding.omitted(),
            offset_binding=ArgumentBinding.omitted(),
        )
        for kind in ("load", "store")
        for block in ((32, 1, 1), (8, 4, 2))
    ]
    probes = list(_rendering.bundle_scratch_layout_probes(requests).values())
    for request in requests[::2]:
        probes.append(
            ScratchLayoutProbe(
                requirement_key=("single_group", request.operation.kind),
                size_expression=(
                    f"sizeof(typename {request.cpp_type}::TempStorage)"
                ),
                alignment_expression=(
                    f"alignof(typename {request.cpp_type}::TempStorage)"
                ),
            )
        )
    compilation = _bundle.compile_bundle_source_with_layouts(
        _rendering.render_bundle_source(requests),
        arch="compute_80",
        required_headers=tuple(_rendering.registered_bundle_headers().values()),
        layout_probes=tuple(probes),
    )
    for index, request in enumerate(requests):
        single = compilation.layouts[("single_group", request.operation.kind)]
        block_threads = 32 if index % 2 == 0 else 64
        actual = compilation.layouts[request.scratch_requirement_key]
        assert single.size_in_bytes > 0
        assert actual.size_in_bytes == single.size_in_bytes * (
            block_threads // width
        )
        assert actual.alignment == single.alignment


@pytest.mark.parametrize("width", _WIDTHS)
@pytest.mark.parametrize("algorithm", _ALGORITHMS)
@pytest.mark.parametrize("items_per_thread", (1, 4))
def test_logical_warp_compile(width, algorithm, items_per_thread):
    @cute.kernel
    def kernel(
        source: cute.Pointer,
        destination: cute.Pointer,
        items_per_thread: cutlass.Constexpr,
    ):
        group = coop.this_warp().group_by(width)
        payload = coop.load(
            group,
            source,
            items_per_thread=items_per_thread,
            algorithm=algorithm,
            valid_items=items_per_thread * width - 1,
            oob_default=-13,
            offset=5,
        )
        coop.store(
            group,
            destination,
            payload,
            algorithm=algorithm,
            valid_items=items_per_thread * width - 1,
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

    assert (
        cute.compile[(GPUArch("sm_80"),)](
            launch, _pointer(), _pointer(), items_per_thread
        )
        is not None
    )


@pytest.mark.parametrize("width", _WIDTHS)
def test_nonexhaustive_divisor_compile(width):
    """Accept a supported divisor with nonexhaustive grouping.

    Every tested width divides 32, so each logical group still has complete
    membership. ``exhaustive=False`` permits incomplete coverage in the group
    model but does not make these particular subdivisions incomplete.
    """

    @cute.kernel
    def kernel(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        coop.load(
            coop.this_warp().group_by(width, exhaustive=False),
            memory,
            algorithm="transpose",
            items_per_thread=items_per_thread,
        )

    @cute.jit
    def launch(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        kernel(memory, items_per_thread).launch(grid=1, block=64)

    assert cute.compile[(GPUArch("sm_80"),)](launch, _pointer(), 2) is not None


@pytest.mark.parametrize("algorithm", _ALGORITHMS)
def test_explicit_storage_rejected(algorithm):
    @cute.kernel
    def kernel(memory: cute.Pointer):
        coop.load(
            coop.this_warp().group_by(8),
            memory,
            algorithm=algorithm,
            temp_storage=coop.TempStorage(1024),
            items_per_thread=2,
        )

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=1, block=64)

    with pytest.raises(
        Exception,
        match=(
            "temp_storage is not supported|"
            "explicit TempStorage is supported only"
        ),
    ):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer())


@pytest.mark.parametrize("case", ("width_three", "nested", "mapped_warps"))
def test_unsupported_mapping(case):
    @cute.kernel
    def kernel(memory: cute.Pointer):
        if cutlass.const_expr(case == "width_three"):
            group = coop.this_warp().group_by(3, exhaustive=False)
        elif cutlass.const_expr(case == "nested"):
            parent = coop.this_warp().group_by(24, exhaustive=False)
            group = parent.group_by(4)
        else:
            group = coop.this_block().group_by(1)
        coop.load(group, memory, items_per_thread=2)

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=1, block=64)

    expected = {
        "width_three": "power-of-two group width",
        "nested": "complete membership across all lane splits",
        "mapped_warps": (
            "does not support group kind|"
            "requires a block, physical warp, or logical warp group"
        ),
    }[case]
    with pytest.raises(Exception, match=expected):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer())


def test_partial_physical_warp_fails():
    @cute.kernel
    def kernel(memory: cute.Pointer):
        coop.load(coop.this_warp().group_by(8), memory, items_per_thread=2)

    @cute.jit
    def launch(memory: cute.Pointer):
        kernel(memory).launch(grid=1, block=(8, 3, 1))

    with pytest.raises(Exception, match="complete"):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer())


def test_dynamic_dimensions_fail():
    @cute.kernel
    def kernel(memory: cute.Pointer):
        coop.load(coop.this_warp().group_by(8), memory, items_per_thread=2)

    @cute.jit
    def launch(memory: cute.Pointer, block_size: cutlass.Int32):
        kernel(memory).launch(grid=1, block=(block_size, 1, 1))

    with pytest.raises(Exception, match="exact block dimensions"):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer(), 64)


def test_extent_includes_last_group():
    """Check the shaped input against the final logical group's tile.

    The tensor holds all 128 items at offset zero. An offset of one puts the
    last group past the end even though the earlier groups still fit.
    """

    @cute.kernel
    def kernel(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        inputs = cute.make_tensor(memory, cute.make_layout(128))
        coop.load(
            coop.this_warp().group_by(8),
            inputs,
            offset=1,
            items_per_thread=items_per_thread,
        )

    @cute.jit
    def launch(memory: cute.Pointer, items_per_thread: cutlass.Constexpr):
        kernel(memory, items_per_thread).launch(grid=1, block=(8, 4, 2))

    with pytest.raises(Exception, match="(?i)(extent|elements|size)"):
        cute.compile[(GPUArch("sm_80"),)](launch, _pointer(), 2)
