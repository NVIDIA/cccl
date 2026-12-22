# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the narrow exception for libcudacxx's shared-address helper."""

import pytest

from tests.support.histogram import check_histogram_calls

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.unit]

_CALL = (
    "/*0230*/ CALL.REL.NOINC `($kernel$_ZN4cuda6device3__4"
    "32__is_shared_cuda_12_9_workaroundIvEEbPKv) ;"
)


@pytest.mark.parametrize("version", [(12, 9), (13, 0), (13, 1)])
def test_atomic_workaround(version):
    check_histogram_calls("atomic", version, 2, f"{_CALL}  \n{_CALL}")


@pytest.mark.parametrize(
    "algorithm, version, count, code",
    [
        ("sort", (13, 0), 1, _CALL),
        ("atomic", (12, 8), 1, _CALL),
        ("atomic", (13, 2), 1, _CALL),
        ("atomic", (13, 0), 2, _CALL),
        ("atomic", (13, 0), 2, f"{_CALL}\nCALL.REL.NOINC 0xb40 ;"),
        ("atomic", (13, 0), 1, _CALL.replace("3__4", "3__44")),
        ("atomic", (13, 0), 1, _CALL.replace("IvEE", "IvEE_other")),
    ],
)
def test_unexpected_histogram_call(algorithm, version, count, code):
    with pytest.raises(AssertionError):
        check_histogram_calls(algorithm, version, count, code)
