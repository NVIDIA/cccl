# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest

from ..support.e2e import checkout_frontend


@pytest.fixture(scope="module", autouse=True)
def _use_checkout_frontend():
    # Keep the real cuTile extension loaded. Restore the previous Python
    # frontend when installed-artifact tests share this pytest process.
    with pytest.MonkeyPatch.context() as patch, checkout_frontend(patch):
        yield
