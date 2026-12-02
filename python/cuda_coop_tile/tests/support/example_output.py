# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The last line each example program prints once its own checks pass.

The example tests compare what a program prints with these lines, and the
documentation tests check that a page which quotes a program's output quotes
the same line.
"""

# python/cuda_coop_tile/examples/<name>.py
PYTHON = {
    "block_scan": "[[0, 0, 1, 3], [0, 256, 513, 771]]",
    "exchange_shuffle": "[0, 128, 1, 129, 2, 130]",
    "mma_topk": "Checked 8 scores and column indices for each of 16 rows.",
    "partial_tile": "2 [0, 1, 3, 6, 10, 10]",
    "reduce": "[0, 1, 2, 3] 27776 [626, 642, 647]",
    "run_ids": "[1, 1, 1, 1, 2, 2] 64",
    "scan": "[0, 0, 1, 3, 6, 10]",
    "topk": "[240, 241, 242, 243] [251, 252, 253, 254, 255] [255, 254, 253]",
}

# tile/cpp/examples/**/<name>.cu
CPP = {
    "block_scan": "PASS: offsets begin 0 0 1 3 and 0 256 513 771",
    "exchange_shuffle": "PASS: blocked begins 0 128 1 129 2 130",
    "partial_tile": (
        "PASS: 2 blocks, the last tile's offsets begin 0 1 3 6 10 10"
    ),
    "reduce": (
        "PASS: shifted begins 0 1 2 3, total 27776, row sums begin 626 642 647"
    ),
    "run_ids": "PASS: run ids begin 1 1 1 1 2 2 and end at 64",
    "scan": "PASS: offsets begin 0 0 1 3 6 10",
    "topk": (
        "PASS: best begin 240 241 242 243, "
        "largest of the first 193 251 252 253 254 255, "
        "ranked begin 255 254 253"
    ),
}

# Text on a page under docs/tile that shows what a program printed. The Scan
# and Reduce pages give the first numbers of their programs in prose, and the
# TopK page the first numbers of the sorted selection.
QUOTED = [
    ("python/index.rst", PYTHON["block_scan"]),
    ("cpp/index.rst", CPP["block_scan"]),
    ("primitives/scan.rst", "``" + PYTHON["scan"].strip("[]") + "``"),
    (
        "primitives/reduce.rst",
        "``" + PYTHON["reduce"].partition("]")[0].strip("[") + "``",
    ),
    (
        "primitives/topk.rst",
        "``" + PYTHON["topk"].rpartition("[")[2].strip("]") + "``",
    ),
]
