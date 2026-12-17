# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Validate shared histogram counters and emit cooperative initialization."""

from numbers import Integral

import cutlass
from cutlass import cute

from .._compiler._launch import current_kernel_launch_facts
from .._planning.group import resolve_thread_group
from .._temp_storage import TempStorage
from ._histogram import _COUNTERS, _counter_type


def _check_sort_scratch(pointer, temp_storage):
    from cutlass._mlir import ir
    from cutlass.base_dsl import extract_mlir_values

    from .._compiler._state import active_bundle_session

    reservations = [
        event.smem_addr_placeholder
        for event in active_bundle_session().deferred_temp_storage_event_list()
        if event.temp_storage is temp_storage._identity_owner
        and event.reservation_layout is not None
    ]
    if not reservations:
        return

    # In these CuTe operations operand zero supplies the underlying storage.
    # The remaining operands describe layouts, coordinates or offsets.
    value = pointer.value
    while True:
        owner = value.owner
        name = getattr(owner, "name", None)
        if name in ("arith.addi", "arith.subi", "arith.andi"):
            # Pointer.align adjusts the integer address with constant offsets
            # and a mask. Stop if a second runtime value enters the address.
            if (
                getattr(owner.operands[1].owner, "name", None)
                != "arith.constant"
            ):
                break
        elif name not in (
            "cute.add_offset",
            "cute.coalesce",
            "cute.composition",
            "cute.dice",
            "cute.filter",
            "cute.filter_zeros",
            "cute.flat_divide",
            "cute.get_iter",
            "cute.group_modes",
            "cute.local_partition",
            "cute.local_tile",
            "cute.logical_divide",
            "cute.make_view",
            "cute.recast_iter",
            "cute.slice",
            "cute.tiled_divide",
            "cute.zipped_divide",
            "cute.inttoptr",
            "cute.ptrtoint",
            "cute.assume",
            "arith.extsi",
            "arith.extui",
            "arith.trunci",
        ):
            break
        value = extract_mlir_values(owner.operands[0])[0]
    if any(ir.Value.__eq__(value, address) for address in reservations):
        raise ValueError(
            "histogram_composite counters and sort scratch use the same "
            'shared TempStorage. Use TempStorage(sharing="exclusive") or '
            "reserve the counters from a separate TempStorage."
        )


def counter_extent(counters, temp_storage=None):
    """Return the static bin count for a directly addressable C++ array."""

    message = (
        "histogram counters must be a contiguous, naturally aligned, "
        "one-dimensional shared-memory tensor with a positive static size "
        "and 32- or 64-bit integer elements"
    )
    if not isinstance(counters, cute.Tensor) or not isinstance(
        counters.layout, cute.Layout
    ):
        raise TypeError(message)
    pointer = counters.iterator
    if (
        not isinstance(pointer, cute.Pointer)
        or pointer.memspace != cute.AddressSpace.smem
        or pointer.type.is_swizzled
        or counters.element_type not in _COUNTERS
        or pointer.alignment < counters.element_type.width // 8
    ):
        raise TypeError(message)
    shape, stride = counters.shape, counters.stride
    if isinstance(shape, tuple):
        if len(shape) != 1:
            raise TypeError(message)
        shape, stride = shape[0], stride[0]
    if not isinstance(shape, Integral) or not 0 < shape <= (1 << 31) - 1:
        raise ValueError(message)
    # CuTe canonicalizes a singleton stride to zero.
    if not isinstance(stride, Integral) or not (
        stride == 1 or (shape == 1 and stride == 0)
    ):
        raise TypeError(message)
    if temp_storage is not None and temp_storage.sharing == "shared":
        _check_sort_scratch(pointer, temp_storage)
    return int(shape)


@cute.jit
def _clear(
    counters: cute.Tensor, bins: cutlass.Constexpr, width: cutlass.Constexpr
):
    rank = cute.arch.thread_idx()[0]
    for i in cutlass.range(rank, bins, width):
        counters[i] = counters.element_type(0)
    cute.arch.sync_threads()


def initialize_counters(group, counters, bins, counter_dtype):
    """Clear caller-owned counters or reserve a typed private slice first."""

    launch = current_kernel_launch_facts()
    resolve_thread_group(group, launch).require_supported()
    width, y, z = launch.exact_block_dim
    if y != 1 or z != 1:
        raise ValueError("histogram_init supports only one-dimensional blocks")
    if counters is None:
        if bins > (1 << 31) - 1:
            raise ValueError("histogram_init bins must fit a positive int32")
        dtype = _counter_type(counter_dtype)
        counters = TempStorage(sharing="exclusive", auto_sync=False).reserve(
            bins, dtype
        )
    else:
        bins = counter_extent(counters)
    _clear(counters, bins, width)
    return counters
