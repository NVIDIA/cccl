# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Verify that every histogram call resolves to the permitted helper."""

import re


def check_histogram_calls(algorithm, nvrtc_version, call_count, disassembly):
    calls = re.findall(r"\bCALL\b[^\n]*", disassembly)
    # Match _CCCL_IS_SHARED_WORKAROUND_12_9_TO_13_1_ENABLED in
    # cuda/__memory/address_space.h. It keeps the shared-address check
    # in BlockHistogramAtomic out of line to avoid an LLVM verifier failure.
    if algorithm != "atomic" or not (12, 9) <= nvrtc_version < (13, 2):
        raise AssertionError(
            f"Unexpected histogram calls for {algorithm} "
            f"with NVRTC {nvrtc_version}: {calls}"
        )
    if len(calls) != call_count:
        raise AssertionError(
            f"cuobjdump reported {call_count} calls, "
            f"nvdisasm reported {len(calls)}: {calls}"
        )
    for call in calls:
        if not re.fullmatch(
            r"CALL\.REL\.NOINC\s+`\(\$[^$\s]+\$_ZN4cuda6device3__\d"
            r"32__is_shared_cuda_12_9_workaroundIvEEbPKv\)\s*;\s*",
            call,
        ):
            raise AssertionError(f"Unexpected histogram call: {call}")
