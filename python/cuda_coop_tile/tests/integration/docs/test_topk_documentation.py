# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run the TopK call that only the API reference shows and check its result.

The docstring of ``cuda.coop.tile.topk_min_pairs`` quotes a line from the
kernel in this file. ``test_tile_docs_sources.py`` checks that the quoted
line is still here. The other TopK docstrings quote ``examples/topk.py``.
"""

import pytest

from ...backends.tile_python.support.e2e import (
    configure_e2e_environment,
    import_e2e_modules,
)

pytestmark = [
    pytest.mark.backend_tile_python,
    pytest.mark.runtime,
    pytest.mark.gpu,
]


def test_topk_min_pairs_keeps_each_id_with_its_distance(monkeypatch):
    configure_e2e_environment(monkeypatch)
    torch, ct, coop = import_e2e_modules()

    @ct.kernel
    def nearest_kernel(distance_array, id_array, nearest_out, ids_out):
        distances = ct.load(distance_array, index=(0,), shape=(256,))
        ids = ct.load(id_array, index=(0,), shape=(256,))
        nearest, nearest_ids = coop.topk_min_pairs(distances, ids, k=4)
        ct.store(nearest_out, index=(0,), tile=nearest)
        ct.store(ids_out, index=(0,), tile=nearest_ids)

    ids = torch.arange(256, device="cuda", dtype=torch.int32)
    # 256 different distances, the four smallest at ids 7, 60, 113 and 166.
    distances = ((ids * 29 + 53) % 256).to(torch.float32) / 4
    nearest = torch.empty_like(distances)
    nearest_ids = torch.empty_like(ids)
    ct.launch(
        torch.cuda.current_stream(),
        (1, 1, 1),
        nearest_kernel,
        (distances, ids, nearest, nearest_ids),
    )
    torch.cuda.synchronize()

    # The four results come in no particular order, each with its own id.
    selected = nearest_ids[:4].long()
    assert sorted(selected.tolist()) == [7, 60, 113, 166]
    assert torch.equal(nearest[:4], distances[selected])
