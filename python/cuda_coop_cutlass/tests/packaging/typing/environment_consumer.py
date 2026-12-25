# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Strict consumer checks for runtime availability and caching helpers."""

from __future__ import annotations

from typing_extensions import assert_type

import cuda.coop.cutlass as coop


def check_environment_helpers(device: int | None) -> None:
    """Preserve exact return types for default, explicit and optional calls."""
    assert_type(coop.is_available(), bool)
    assert_type(coop.is_available(0), bool)
    assert_type(coop.is_available(device=device), bool)
    assert_type(coop.availability_reason(), str | None)
    assert_type(coop.availability_reason(1), str | None)
    assert_type(coop.availability_reason(device=device), str | None)
    assert_type(coop.resolve_target_arch(), str)
    assert_type(coop.resolve_target_arch(0), str)
    assert_type(coop.resolve_target_arch(device=device), str)
    assert_type(coop.cache_fingerprint(), str)
