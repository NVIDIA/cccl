# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Reject unsupported runtime availability and caching calls through stubs."""

from __future__ import annotations

import cuda.coop.cutlass as coop

coop.is_available("cuda:0")  # expected-error: [arg-type]
coop.availability_reason("0")  # expected-error: [arg-type]
coop.resolve_target_arch(1.5)  # expected-error: [arg-type]
coop.is_available(device_id=0)  # expected-error: [call-arg]
coop.cache_fingerprint(0)  # expected-error: [call-arg]
