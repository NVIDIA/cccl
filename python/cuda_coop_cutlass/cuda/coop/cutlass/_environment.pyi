# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Type runtime readiness, target selection, and cache fingerprinting."""

def is_available(device: int | None = None) -> bool:
    """Check the prerequisites for compiling and running kernels on a GPU."""

def availability_reason(device: int | None = None) -> str | None:
    """Explain why cooperative kernels cannot run on a GPU, or return None."""

def resolve_target_arch(device: int | None = None) -> str:
    """Return the highest target architecture token for device and NVRTC."""

def cache_fingerprint() -> str:
    """Return a SHA-256 digest of the package, headers and compiler versions."""
