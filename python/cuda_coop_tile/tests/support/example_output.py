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
    "adjacent_discontinuity": "[[10, 0, 0, 2], [10, 0, 2, 0]] [86, 86]",
    "algorithms": "[0, -1, 0, 1] [7, -7, -7, -7] 84 1",
    "block_scan": "[[0, 0, 1, 3], [0, 256, 513, 771]]",
    "exchange_shuffle": (
        "[0, 128, 1, 129, 2, 130] [0, 2, 4, 6] "
        "[127, 125, 126, 127] [126, 127, 0, 1]"
    ),
    "histogram": "[18, 16] 34 56 [4, 4, 0, 0, 8]",
    "merge_sort": "[0, 37, 38, 39] [0, 253, 246, 239] [510, 511, 2147483647]",
    "mma_topk": "Checked 8 scores and column indices for each of 16 rows.",
    "partial_tile": "2 [0, 1, 3, 6, 10, 10]",
    "radix_sort_rank": (
        "[-256, -219, -218, -217] [83, 211, 38, 166] "
        "[0, 80, 160, 240] [112, 192, 16, 96]"
    ),
    "reduce": "[0, 1, 2, 3] 27776 [626, 770, 903]",
    "run_ids": "[1, 1, 1, 1, 2, 2] 64",
    "run_length_decode": (
        "[1, 2, 2, 3, 3, 3] [102, 103, 103, 103, 103, 104] [2, 0, 1, 2, 3, 0]"
    ),
    "scan": "[0, 0, 1, 3, 6, 10]",
    "topk": "[240, 241, 242, 243] [242, 243, 244, 245, 246] [255, 254, 253]",
    "whole_array_scan": "[0, 510, 1021, 1533] [510, 511, 513, 516]",
    "worker_hint": "[0, 0, 1, 3] [0, 1, 3, 6] [0, 64, 128] [0, 256, 1]",
}

# tile/cpp/examples/**/<name>.cu
CPP = {
    "adjacent_discontinuity": (
        "PASS: differences begin 10 0 0 2 and 10 0 2 0, runs 86 and 86"
    ),
    "algorithms": (
        "PASS: sums begin 0 -1 0 1, products begin 7 -7 -7 -7, "
        "total 84, largest 1"
    ),
    "block_scan": "PASS: offsets begin 0 0 1 3 and 0 256 513 771",
    "exchange_shuffle": (
        "PASS: blocked begins 0 128 1 129 2 130, striped begins 0 2 4 6, "
        "shifted ends 127 125 126 127, rotated ends 126 127 0 1"
    ),
    "histogram": (
        "PASS: e occurs 18 and 16 times, 34 in both tiles, "
        "56 padded positions, small counts begin 4 4 0 0 8"
    ),
    "merge_sort": (
        "PASS: sorted scores begin 0 37 38 39, their ids 0 253 246 239, "
        "the first 193 sorted end 510 511 before 2147483647"
    ),
    "partial_tile": (
        "PASS: 2 blocks, the last tile's offsets begin 0 1 3 6 10 10"
    ),
    "radix_sort_rank": (
        "PASS: sorted begins -256 -219 -218 -217, "
        "best ids begin 83 211 38 166, "
        "by column begins 0 80 160 240, "
        "column ranks begin 112 192 16 96"
    ),
    "reduce": (
        "PASS: shifted begins 0 1 2 3, total 27776, row sums begin 626 770 903"
    ),
    "run_ids": "PASS: run ids begin 1 1 1 1 2 2 and end at 64",
    "run_length_decode": (
        "PASS: decoded begins 1 2 2 3 3 3, "
        "the window at 500 begins 102 103 103 103 103 104 "
        "with offsets 2 0 1 2 3 0"
    ),
    "scan": "PASS: offsets begin 0 0 1 3 6 10",
    "topk": (
        "PASS: best begin 240 241 242 243, "
        "largest of the first 193 242 243 244 245 246, "
        "ranked begin 255 254 253"
    ),
    "whole_array_scan": (
        "PASS: tiles start at 0 510 1021 1533, "
        "the second tile's offsets begin 510 511 513 516"
    ),
    "worker_hint": (
        "PASS: offsets begin 0 0 1 3 and 0 1 3 6, "
        "regrouped for 64 threads 0 64 128, for 256 threads 0 256 1"
    ),
}

# The first six run ids, which both guides quote. The first four values of
# the blocked tile, which Concepts, the FAQ, the glossary, the Exchange and
# shuffle page and the C++ reference quote, and the first four of the striped
# tile, which the C++ reference quotes. The first four offsets of each tile
# of the first program, which both guides give in prose. The landing page
# gives those of the first tile.
_RUN_IDS = "``" + PYTHON["run_ids"].partition("]")[0].strip("[") + "``"
_BLOCKED = (
    "``"
    + ", ".join(PYTHON["exchange_shuffle"].strip("[]").split(", ")[:4])
    + "``"
)
_STRIPED = "``" + PYTHON["exchange_shuffle"].split("] [")[1] + "``"
_FIRST_OFFSETS, _SECOND_OFFSETS = (
    "``" + numbers + "``"
    for numbers in PYTHON["block_scan"].strip("[]").split("], [")
)

# Text on a page under docs/tile that shows what a program printed. A family
# page gives the first numbers of its program in prose, and some give more:
# Run-length decode the offsets of the window at 500, Exchange and shuffle
# each of the four lists, Adjacent difference and discontinuity the first
# differences of both tiles. The page on composing gives the line of the
# matrix program and how each regrouped tile begins, and the FAQ where each
# tile of the whole-array scan starts and how the second tile's offsets
# begin. The Examples page gives the line of the scan program in each
# language.
QUOTED = [
    ("python/index.rst", PYTHON["block_scan"]),
    ("cpp/index.rst", CPP["block_scan"]),
    ("examples.rst", "$ python scan.py\n   " + PYTHON["scan"] + "\n"),
    ("examples.rst", CPP["scan"]),
    ("composition.rst", PYTHON["mma_topk"]),
    ("composition.rst", "``" + PYTHON["worker_hint"].split("] [")[2] + "``"),
    (
        "composition.rst",
        "``" + PYTHON["worker_hint"].split("] [")[3].strip("]") + "``",
    ),
    (
        "faq.rst",
        "``" + PYTHON["whole_array_scan"].partition("]")[0].strip("[") + "``",
    ),
    (
        "faq.rst",
        "``" + PYTHON["whole_array_scan"].rpartition("[")[2].strip("]") + "``",
    ),
    ("python/index.rst", _RUN_IDS),
    ("cpp/index.rst", _RUN_IDS),
    ("concepts.rst", _BLOCKED),
    ("faq.rst", _BLOCKED),
    ("glossary.rst", _BLOCKED),
    ("primitives/exchange_shuffle.rst", _BLOCKED),
    ("cpp/api.rst", _BLOCKED),
    ("cpp/api.rst", _STRIPED),
    ("index.rst", _FIRST_OFFSETS),
    ("python/index.rst", _FIRST_OFFSETS),
    ("python/index.rst", _SECOND_OFFSETS),
    ("cpp/index.rst", _FIRST_OFFSETS),
    ("cpp/index.rst", _SECOND_OFFSETS),
    ("primitives/scan.rst", "``" + PYTHON["scan"].strip("[]") + "``"),
    (
        "primitives/reduce.rst",
        "``" + PYTHON["reduce"].partition("]")[0].strip("[") + "``",
    ),
    (
        "primitives/merge_sort.rst",
        "``" + PYTHON["merge_sort"].partition("]")[0].strip("[") + "``",
    ),
    (
        "primitives/merge_sort.rst",
        "``" + PYTHON["merge_sort"].split("] [")[1] + "``",
    ),
    (
        "primitives/run_length_decode.rst",
        "``" + PYTHON["run_length_decode"].partition("]")[0].strip("[") + "``",
    ),
    (
        "primitives/run_length_decode.rst",
        "``" + PYTHON["run_length_decode"].rpartition("[")[2].strip("]") + "``",
    ),
    (
        "primitives/topk.rst",
        "``" + PYTHON["topk"].rpartition("[")[2].strip("]") + "``",
    ),
    *(
        ("primitives/adjacent_discontinuity.rst", "``" + first + "``")
        for first in PYTHON["adjacent_discontinuity"]
        .partition("]]")[0]
        .strip("[")
        .split("], [")
    ),
]

# The Histogram page gives every number its program prints: how often ``e``
# occurs in each of two tiles and in both, the zeros of a partly filled
# tile, and the first counts of the small kernel.
_E_COUNTS, _E_TOTAL, _ZEROS, _SMALL_COUNTS = (
    PYTHON["histogram"].replace(", ", ",").split()
)
_E_FIRST, _E_SECOND = _E_COUNTS.strip("[]").split(",")
QUOTED += [
    (
        "primitives/histogram.rst",
        f"occurs {_E_FIRST} times in the first tile and {_E_SECOND} times "
        "in the second",
    ),
    ("primitives/histogram.rst", f"has a count of {_E_TOTAL}"),
    ("primitives/histogram.rst", f"and {_ZEROS} zeros"),
    (
        "primitives/histogram.rst",
        "``" + _SMALL_COUNTS.strip("[]").replace(",", ", ") + "``",
    ),
    *(
        ("primitives/exchange_shuffle.rst", "``" + numbers + "``")
        for numbers in PYTHON["exchange_shuffle"].strip("[]").split("] [")
    ),
    (
        "primitives/radix_sort_rank.rst",
        "``" + PYTHON["radix_sort_rank"].partition("]")[0].strip("[") + "``",
    ),
]

# Both guides give the whole line of their second and third programs.
QUOTED += [
    ("python/index.rst", "``" + PYTHON["partial_tile"] + "``"),
    ("python/index.rst", "``" + PYTHON["run_ids"] + "``"),
    ("cpp/index.rst", CPP["partial_tile"]),
    ("cpp/index.rst", "``" + CPP["run_ids"] + "``"),
]
