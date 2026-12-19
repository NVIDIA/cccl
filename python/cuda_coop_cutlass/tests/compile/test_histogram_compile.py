# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check histogram diagnostics that need a compile but no launch.

Each case traces a kernel for SM80 and expects the diagnostic of one invalid
counter tensor, scratch choice or host sample. No GPU is needed.
"""

import cutlass
import pytest
from cutlass import cute
from cutlass.base_dsl.compiler import GPUArch
from cutlass.cute.runtime import make_ptr
from cutlass.memory import SmemAllocator

import cuda.coop.cutlass as coop

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]

_COUNTERS = "histogram counters must be a contiguous, naturally aligned"


def _compile(kernel, *, block=64):
    @cute.jit
    def launch(source: cute.Pointer):
        kernel(source).launch(grid=1, block=block)

    pointer = make_ptr(cutlass.Int32, 0, cute.AddressSpace.gmem)
    cute.compile[(GPUArch("sm_80"),)](launch, pointer)


@pytest.mark.parametrize(
    "invalid,composite,error,match",
    [
        ("global", True, TypeError, _COUNTERS),
        ("register", False, TypeError, _COUNTERS),
        ("rank", True, TypeError, _COUNTERS),
        ("stride", False, TypeError, _COUNTERS),
        ("dynamic", True, ValueError, _COUNTERS),
        ("dtype", False, TypeError, _COUNTERS),
        ("nested", False, ValueError, _COUNTERS),
        ("unaligned", True, TypeError, _COUNTERS),
        ("block_shape", False, ValueError, "one-dimensional blocks"),
        (
            "block_shape_composite",
            True,
            ValueError,
            "one-dimensional blocks",
        ),
        (
            "atomic_scratch",
            True,
            ValueError,
            'Omit temp_storage or select algorithm="sort"',
        ),
    ],
)
def test_invalid_counter_tensor_or_scratch(invalid, composite, error, match):
    @cute.kernel
    def kernel(source: cute.Pointer):
        block = coop.this_block()
        shared = SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_layout(64), byte_alignment=16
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
        elif cutlass.const_expr(invalid == "nested"):
            counters = cute.make_tensor(
                shared.iterator, cute.make_layout(((64,),))
            )
        elif cutlass.const_expr(invalid == "unaligned"):
            counters = cute.make_tensor(
                cute.recast_ptr(shared.iterator + 1, dtype=cutlass.Int64),
                cute.make_layout(4),
            )
        if cutlass.const_expr(composite):
            samples = coop.ThreadData.from_values(cutlass.Int32(0))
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

    with pytest.raises(error, match=match):
        _compile(
            kernel,
            block=(8, 8, 1) if invalid.startswith("block_shape") else 64,
        )


@pytest.mark.parametrize("primitive", ("histogram", "histogram_composite"))
@pytest.mark.parametrize(
    "value,dtype,ignore_oob,error,match",
    [
        (
            -1,
            None,
            False,
            ValueError,
            r"sample 0=-1 must be at least 0 and less than bins=8",
        ),
        (
            8,
            None,
            False,
            ValueError,
            r"sample 0=8 must be at least 0 and less than bins=8",
        ),
        (-1, None, True, None, None),
        (8, None, True, None, None),
        (1 << 40, None, False, ValueError, "not representable in Int32"),
        (1 << 40, None, True, ValueError, "not representable in Int32"),
        (300, cutlass.Uint8, False, ValueError, "not representable in Uint8"),
        (300, cutlass.Uint8, True, ValueError, "not representable in Uint8"),
        (7, None, False, None, None),
        (0, cutlass.Uint8, False, None, None),
    ],
)
def test_host_sample_range(primitive, value, dtype, ignore_oob, error, match):
    @cute.kernel
    def kernel(source: cute.Pointer):
        block = coop.this_block()
        samples = coop.ThreadData.from_values(value, dtype=dtype)
        if cutlass.const_expr(primitive == "histogram"):
            coop.histogram(block, samples, bins=8, ignore_oob=ignore_oob)
        else:
            counters = coop.histogram_init(block, bins=8)
            coop.histogram_composite(
                block, samples, counters, ignore_oob=ignore_oob
            )

    if error is None:
        _compile(kernel)
    else:
        with pytest.raises(error, match=match):
            _compile(kernel)


@pytest.mark.parametrize("primitive", ("histogram", "histogram_composite"))
@pytest.mark.parametrize("algorithm", ("atomic", "sort"))
def test_ignore_oob_compiles_both_algorithms(primitive, algorithm):
    @cute.kernel
    def kernel(source: cute.Pointer):
        block = coop.this_block()
        samples = coop.ThreadData.from_values(cutlass.Int32(-1))
        if cutlass.const_expr(primitive == "histogram"):
            coop.histogram(
                block, samples, bins=8, algorithm=algorithm, ignore_oob=True
            )
        else:
            counters = coop.histogram_init(block, bins=8)
            coop.histogram_composite(
                block, samples, counters, algorithm=algorithm, ignore_oob=True
            )

    _compile(kernel)


@pytest.mark.parametrize("primitive", ("histogram", "histogram_composite"))
@pytest.mark.parametrize("bad_flag", (1, "true", None))
def test_ignore_oob_requires_bool(primitive, bad_flag):
    @cute.kernel
    def kernel(source: cute.Pointer):
        block = coop.this_block()
        samples = coop.ThreadData.from_values(cutlass.Int32(0))
        if cutlass.const_expr(primitive == "histogram"):
            coop.histogram(block, samples, bins=8, ignore_oob=bad_flag)
        else:
            counters = coop.histogram_init(block, bins=8)
            coop.histogram_composite(
                block, samples, counters, ignore_oob=bad_flag
            )

    with pytest.raises(TypeError, match="ignore_oob must be a bool"):
        _compile(kernel)
