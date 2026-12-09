# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check warp group and payload types for both bitonic sorts."""

from typing import Any

import numpy as np
from cutlass import Uint32
from typing_extensions import assert_type

import cuda.coop.cutlass as coop


def check_bitonic_sort(warp_count: Uint32) -> None:
    warp = coop.this_warp()
    group = warp.group_by(16)
    keys = coop.ThreadData(2, dtype=np.uint64)
    values = coop.ThreadData(2, dtype=np.float32)
    assert_type(
        coop.bitonic_sort_keys(warp, keys, valid_items=warp_count),
        coop.ThreadData[np.uint64],
    )
    assert_type(
        coop.bitonic_sort_keys(group, keys.to_register_tensor()),
        coop.ThreadData[Any],
    )
    assert_type(
        coop.bitonic_sort_pairs(group, keys, values, descending=True),
        tuple[coop.ThreadData[np.uint64], coop.ThreadData[np.float32]],
    )
    assert_type(
        coop.bitonic_sort_pairs(warp, keys.to_tensor_ssa(), values),
        tuple[coop.ThreadData[Any], coop.ThreadData[np.float32]],
    )
    assert_type(
        coop.bitonic_sort_pairs(group, keys, values.to_register_tensor()),
        tuple[coop.ThreadData[np.uint64], coop.ThreadData[Any]],
    )
    assert_type(
        coop.bitonic_sort_pairs(
            warp,
            keys.to_register_tensor(),
            values.to_tensor_ssa(),
            valid_items=np.uint64(3),
        ),
        tuple[coop.ThreadData[Any], coop.ThreadData[Any]],
    )
