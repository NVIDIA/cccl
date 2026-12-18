# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile ordered-key conversions across floating-point widths on SM80."""

import cutlass
import pytest
from cutlass import cute
from cutlass.base_dsl.compiler import GPUArch
from cutlass.cute.runtime import make_ptr

import cuda.coop.cutlass as coop

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.compile]


@pytest.mark.parametrize(
    "float_type,uint_type",
    (
        (cutlass.Float16, cutlass.Uint16),
        (cutlass.BFloat16, cutlass.Uint16),
        (cutlass.Float32, cutlass.Uint32),
        (cutlass.Float64, cutlass.Uint64),
    ),
)
@pytest.mark.parametrize("signed_zero", (True, False))
def test_compile_scalar_and_payload_ordered_keys(
    float_type, uint_type, signed_zero
):
    needs_dtype = uint_type is cutlass.Uint16

    @cute.kernel
    def kernel(out: cute.Pointer):
        scalar_ord = coop.to_ordered_key(
            float_type(-0.0), signed_zero=signed_zero
        )
        if cutlass.const_expr(needs_dtype):
            scalar_back = coop.from_ordered_key(scalar_ord, float_type)
        else:
            scalar_back = coop.from_ordered_key(scalar_ord)

        td = coop.ThreadData(2, dtype=float_type)
        td[0], td[1] = scalar_back, float_type(1.25)
        ord_td = coop.to_ordered_key(td, signed_zero=signed_zero)

        reg = cute.make_rmem_tensor(2, float_type)
        reg.fill(float_type(-2.5))
        ord_reg = coop.to_ordered_key(reg, signed_zero=signed_zero)
        ord_ssa = coop.to_ordered_key(reg.load(), signed_zero=signed_zero)

        if cutlass.const_expr(needs_dtype):
            back_td = coop.from_ordered_key(ord_td, dtype=float_type)
            back_reg = coop.from_ordered_key(
                ord_reg.to_register_tensor(), float_type
            )
            back_ssa = coop.from_ordered_key(
                ord_ssa.to_tensor_ssa(), dtype=float_type
            )
        else:
            back_td = coop.from_ordered_key(ord_td)
            back_reg = coop.from_ordered_key(ord_reg.to_register_tensor())
            back_ssa = coop.from_ordered_key(ord_ssa.to_tensor_ssa())

        tensor = cute.make_tensor(out, cute.make_layout(4))
        tensor[0] = uint_type(ord_td[0])
        tensor[1] = uint_type(
            coop.to_ordered_key(back_td[0], signed_zero=signed_zero)
        )
        tensor[2] = uint_type(
            coop.to_ordered_key(back_reg[0], signed_zero=signed_zero)
        )
        tensor[3] = uint_type(
            coop.to_ordered_key(back_ssa[0], signed_zero=signed_zero)
        )

    @cute.jit
    def launch(out: cute.Pointer):
        kernel(out).launch(grid=1, block=32)

    pointer = make_ptr(
        uint_type, 0, cutlass.AddressSpace.gmem, assumed_align=16
    )
    compiled = cute.compile[(GPUArch("sm_80"),)](launch, pointer)
    assert compiled is not None
