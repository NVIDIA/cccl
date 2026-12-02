.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-examples:

Examples
========

Each program under ``python/cuda_coop_tile/examples/`` and
``tile/cpp/examples/`` is complete and checks its own results. The
:ref:`table <tile-examples-programs>` at the end of this page links every
program.

Run a Python program
--------------------

After :doc:`installation <python/installation>`, download a program and run
it with PyTorch on a GPU:

.. code-block:: console

   $ python scan.py
   [0, 0, 1, 3, 6, 10]

Each program prints one line once every check has passed. ``scan.py``
prints the first six offsets it computed. A failed check raises
``AssertionError``, and the program ends before it prints the line.

Build the C++ programs
----------------------

The C++ programs are in three CMake projects:

* ``tile/cpp/examples`` builds ``block_scan``.
* ``tile/cpp/examples/guide`` builds ``partial_tile``, ``run_ids``,
  ``worker_hint``, ``algorithms`` and ``whole_array_scan``.
* ``tile/cpp/examples/primitives`` builds the nine programs named after the
  families, such as ``scan`` and ``topk``.

After :doc:`installation <cpp/installation>`, run these commands from the
repository root on Linux. They build the third project and run one of its
programs:

.. code-block:: bash

   cmake -S tile/cpp/examples/primitives -B build/tile-primitives -G Ninja \
       -DCMAKE_PREFIX_PATH=/path/to/tile-install \
       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
       -DCMAKE_CUDA_ARCHITECTURES=120
   cmake --build build/tile-primitives
   ./build/tile-primitives/scan

For another project, change the directory after ``-S`` and give ``-B`` a new
build directory. :ref:`Build and run <tile-cpp-build>` in the C++ guide
explains the options.

Each program prints one line that begins with ``PASS:`` once every check
has passed:

.. code-block:: text

   PASS: offsets begin 0 0 1 3 6 10

After a failed check the program reports it on the error stream, prints no
``PASS`` line and exits with a failure status.

.. _tile-examples-programs:

Every program
-------------

The rows follow the pages that explain the kernels: the
:doc:`Python <python/index>` and :doc:`C++ <cpp/index>` guides,
:doc:`Composing Tile operations <composition>`, the :doc:`FAQ <faq>`, then
the nine :doc:`families <primitives/index>`. The last row is the matrix
product of the Composing page, a Python program with no C++ twin.

Each row ends with the primitives its program calls. Each name links its
entry in the Python reference, and the :doc:`C++ reference <cpp/api>`
documents the same names.

.. list-table::
   :header-rows: 1

   * - Program
   * - :download:`block_scan.py
       <../../python/cuda_coop_tile/examples/block_scan.py>`,
       :download:`block_scan.cu
       <../../tile/cpp/examples/block_scan.cu>`

       Starting offsets from the counts in two tiles

       :func:`~cuda.coop.tile.exclusive_sum`
   * - :download:`partial_tile.py
       <../../python/cuda_coop_tile/examples/partial_tile.py>`,
       :download:`partial_tile.cu
       <../../tile/cpp/examples/guide/partial_tile.cu>`

       A partly filled last tile

       :func:`~cuda.coop.tile.exclusive_sum`
   * - :download:`run_ids.py
       <../../python/cuda_coop_tile/examples/run_ids.py>`,
       :download:`run_ids.cu
       <../../tile/cpp/examples/guide/run_ids.cu>`

       Two calls that number the runs of equal values

       :func:`~cuda.coop.tile.discontinuity_flag_heads`,
       :func:`~cuda.coop.tile.inclusive_sum`
   * - :download:`worker_hint.py
       <../../python/cuda_coop_tile/examples/worker_hint.py>`,
       :download:`worker_hint.cu
       <../../tile/cpp/examples/guide/worker_hint.cu>`

       A worker hint, and a kernel for each thread count

       :func:`~cuda.coop.tile.exclusive_sum`,
       :func:`~cuda.coop.tile.exchange_striped_to_blocked`,
       :func:`~cuda.coop.tile.exchange_blocked_to_striped`
   * - :download:`algorithms.py
       <../../python/cuda_coop_tile/examples/algorithms.py>`,
       :download:`algorithms.cu
       <../../tile/cpp/examples/guide/algorithms.cu>`

       Scans and reductions that name their algorithm

       :func:`~cuda.coop.tile.exclusive_sum`,
       :func:`~cuda.coop.tile.exclusive_scan`,
       :func:`~cuda.coop.tile.sum`,
       :func:`~cuda.coop.tile.reduce`
   * - :download:`whole_array_scan.py
       <../../python/cuda_coop_tile/examples/whole_array_scan.py>`,
       :download:`whole_array_scan.cu
       <../../tile/cpp/examples/guide/whole_array_scan.cu>`

       Offsets that run through an array of four tiles

       :func:`~cuda.coop.tile.sum`,
       :func:`~cuda.coop.tile.exclusive_sum`
   * - :download:`scan.py
       <../../python/cuda_coop_tile/examples/scan.py>`,
       :download:`scan.cu
       <../../tile/cpp/examples/primitives/scan.cu>`

       Offsets from counts, four other scans, and a tile of 32 values

       :func:`~cuda.coop.tile.exclusive_sum`,
       :func:`~cuda.coop.tile.inclusive_sum`,
       :func:`~cuda.coop.tile.inclusive_scan`,
       :func:`~cuda.coop.tile.exclusive_scan`
   * - :download:`reduce.py
       <../../python/cuda_coop_tile/examples/reduce.py>`,
       :download:`reduce.cu
       <../../tile/cpp/examples/primitives/reduce.cu>`

       The smallest value of a tile, its total, and a sum for each row of a
       matrix

       :func:`~cuda.coop.tile.reduce`,
       :func:`~cuda.coop.tile.sum`
   * - :download:`exchange_shuffle.py
       <../../python/cuda_coop_tile/examples/exchange_shuffle.py>`,
       :download:`exchange_shuffle.cu
       <../../tile/cpp/examples/primitives/exchange_shuffle.cu>`

       A tile regrouped, shifted and rotated

       :func:`~cuda.coop.tile.exchange_striped_to_blocked`,
       :func:`~cuda.coop.tile.exchange_blocked_to_striped`,
       :func:`~cuda.coop.tile.shuffle_up`,
       :func:`~cuda.coop.tile.shuffle_down`,
       :func:`~cuda.coop.tile.shuffle_offset`,
       :func:`~cuda.coop.tile.shuffle_rotate`
   * - :download:`adjacent_discontinuity.py
       <../../python/cuda_coop_tile/examples/adjacent_discontinuity.py>`,
       :download:`adjacent_discontinuity.cu
       <../../tile/cpp/examples/primitives/adjacent_discontinuity.cu>`

       Differences between neighbors, and flags where runs begin and end

       :func:`~cuda.coop.tile.adjacent_difference_subtract_left`,
       :func:`~cuda.coop.tile.adjacent_difference_subtract_right`,
       :func:`~cuda.coop.tile.discontinuity_flag_heads`,
       :func:`~cuda.coop.tile.discontinuity_flag_tails`,
       :func:`~cuda.coop.tile.discontinuity_flag_heads_and_tails`
   * - :download:`histogram.py
       <../../python/cuda_coop_tile/examples/histogram.py>`,
       :download:`histogram.cu
       <../../tile/cpp/examples/primitives/histogram.cu>`

       The characters of a text counted in each tile

       :func:`~cuda.coop.tile.histogram`,
       :func:`~cuda.coop.tile.histogram_256`
   * - :download:`run_length_decode.py
       <../../python/cuda_coop_tile/examples/run_length_decode.py>`,
       :download:`run_length_decode.cu
       <../../tile/cpp/examples/primitives/run_length_decode.cu>`

       128 runs decoded in windows of 256 values

       :func:`~cuda.coop.tile.run_length_decode`,
       :func:`~cuda.coop.tile.run_length_decode_with_offsets`
   * - :download:`merge_sort.py
       <../../python/cuda_coop_tile/examples/merge_sort.py>`,
       :download:`merge_sort.cu
       <../../tile/cpp/examples/primitives/merge_sort.cu>`

       Scores sorted with their ids, in both directions, and over the first
       part of a tile

       :func:`~cuda.coop.tile.merge_sort_pairs`,
       :func:`~cuda.coop.tile.merge_sort_keys`
   * - :download:`radix_sort_rank.py
       <../../python/cuda_coop_tile/examples/radix_sort_rank.py>`,
       :download:`radix_sort_rank.cu
       <../../tile/cpp/examples/primitives/radix_sort_rank.cu>`

       Keys sorted and ranked, by all of their bits and by some

       :func:`~cuda.coop.tile.radix_sort_keys`,
       :func:`~cuda.coop.tile.radix_sort_pairs`,
       :func:`~cuda.coop.tile.radix_rank_keys`
   * - :download:`topk.py
       <../../python/cuda_coop_tile/examples/topk.py>`,
       :download:`topk.cu
       <../../tile/cpp/examples/primitives/topk.cu>`

       The 16 largest scores of a tile with their ids, and a selection put
       in order

       :func:`~cuda.coop.tile.topk_max_pairs`,
       :func:`~cuda.coop.tile.topk_min_keys`,
       :func:`~cuda.coop.tile.topk_max_keys`,
       :func:`~cuda.coop.tile.merge_sort_keys`
   * - :download:`mma_topk.py
       <../../python/cuda_coop_tile/examples/mma_topk.py>`

       The eight largest scores in each row of a matrix product

       :func:`~cuda.coop.tile.topk_max_pairs`
