# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Reject invalid hierarchy, payload, and storage calls through public stubs."""

import numpy as np
from cutlass import Float32, Int32

import cuda.coop.cutlass as coop

block = coop.this_block()
logical = coop.this_warp().group_by(8)
mapped = block.group_by(2)
block.rank_as(Float32)  # expected-error: [arg-type]
block.count_as(np.bool_)  # expected-error: [arg-type]
block.rank_as(bool)  # expected-error: [arg-type]
logical.count("block")  # expected-error: [call-overload]
mapped.rank("grid")  # expected-error: [call-overload]
coop.block.rank(coop.warp)  # expected-error: [arg-type]
block.rank(coop.warp)  # expected-error: [arg-type]
coop.this_grid().count(coop.cluster)  # expected-error: [arg-type]
coop.this_cluster().rank_as(Int32, coop.block)  # expected-error: [arg-type]
block.count_as(int, coop.gpu_thread)  # expected-error: [arg-type]
coop.warp.count(logical)  # expected-error: [arg-type]
coop.gpu_thread.rank_as(Float32, block)  # expected-error: [arg-type]
logical.rank(block)  # expected-error: [arg-type]
mapped.count(coop.warp)  # expected-error: [arg-type]
coop.warp.group_by(8)  # expected-error: [attr-defined]
mapped.sync()  # expected-error: [misc]
coop.this_grid().sync_aligned()  # expected-error: [misc]
coop.TempStorage(sharing="invalid")  # expected-error: [arg-type]
coop.ThreadData(items_per_thread="two")  # expected-error: [call-overload]
coop.ThreadData.from_values(first=1)  # expected-error: [call-arg]
selector = np.dtype(np.uint8)
existing = coop.ThreadData(1, dtype=selector, values=[1])
adapted = coop.ThreadData.from_payload(existing, dtype=selector)
adapted[0].item()  # expected-error: [union-attr]
coop.ThreadData.from_payload(  # expected-error: [call-overload]
    existing, dtype=np.uint8(1)
)


def reject_numpy_only_methods(value: Int32) -> None:
    item = coop.ThreadData.from_fn(
        1, lambda _: value, dtype=np.dtype(np.int32)
    )[0]
    item.tobytes()  # expected-error: [union-attr]


existing.to_tensor_ssa(dtype=1)  # expected-error: [arg-type]
existing.to_register_tensor(dtype=1)  # expected-error: [arg-type]
