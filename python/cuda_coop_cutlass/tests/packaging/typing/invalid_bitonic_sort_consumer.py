# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check diagnostics for unsupported bitonic sort operands and groups."""

import numpy as np
from cutlass import Float32, Uint64

import cuda.coop.cutlass as coop

warp = coop.this_warp()
keys = coop.ThreadData(2, dtype=np.float32)
coop.bitonic_sort_keys(coop.this_block(), keys)  # expected-error: [arg-type]
coop.bitonic_sort_pairs(
    coop.this_block().group_by(2),  # expected-error: [arg-type]
    keys,
    keys,
)
coop.bitonic_sort_pairs(  # expected-error: [call-overload]
    warp, keys, Float32(1)
)
coop.bitonic_sort_keys(  # expected-error: [call-overload]
    warp, keys, valid_items=Uint64(3)
)
coop.bitonic_sort_keys(  # expected-error: [call-overload]
    warp, keys, temp_storage=coop.TempStorage()
)
coop.bitonic_sort_pairs(  # expected-error: [call-overload]
    warp, keys, keys, oob_default=100
)
