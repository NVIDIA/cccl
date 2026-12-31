# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Keep dispatch views out of collective and barrier calls."""

from cutlass import Int32

import cuda.coop.cutlass as coop

groups = coop.this_block().group_as(1, 1, 3)
coop.WarpPartition()  # expected-error: [call-arg]
coop.this_block().group_as()  # expected-error: [call-arg]
coop.this_warp().group_as(1)  # expected-error: [misc]
groups.sync()  # expected-error: [attr-defined]
groups.rank("grid")  # expected-error: [arg-type]
coop.sum(groups, Int32(1))  # expected-error: [call-overload]
groups.dispatch("warp", lambda view: None)  # expected-error: [arg-type]
