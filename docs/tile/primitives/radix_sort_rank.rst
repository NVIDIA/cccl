.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-radix-sort-rank:

Radix sort and rank
===================

A radix sort returns the keys of a tile in order, and a radix rank returns
the position each key has in that order. The keys
``[7, 2, 5, 6, 2, 12, 9, 13]`` sort to ``[2, 2, 5, 6, 7, 9, 12, 13]``, and
their ranks are ``[4, 0, 2, 3, 1, 6, 5, 7]``.

.. coop-visualization:: tile-radix-sort-rank

   .. only:: html

      .. figure:: radix_sort_rank.svg
         :alt: A tile holds the keys 7, 2, 5, 6, 2, 12, 9, 13. A sort returns
               2, 2, 5, 6, 7, 9, 12, 13, with the key 2 of position 1 before
               the key 2 of position 4. A rank leaves the keys in place and
               returns 4, 0, 2, 3, 1, 6, 5, 7: under each key, the position
               that key has in the sort.
         :width: 100%

         A sort returns the keys in order. A rank returns, under each key,
         the position of that key in the order.

   The first call in the figure is ``result = coop.radix_sort_keys(keys)``
   in Python, or ``auto result = coop::radix_sort_keys(keys);`` in C++, on
   eight keys. The row ``bits`` writes the four lowest bits of each key:

   .. code-block:: text

      position     0     1     2     3     4     5     6     7
      keys         7     2     5     6     2    12     9    13
      bits      0111  0010  0101  0110  0010  1100  1001  1101
      result       2     2     5     6     7     9    12    13

Sort the keys of each tile
--------------------------

This kernel sorts every tile of 256 keys:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/radix_sort_rank.py
         :language: python
         :start-after: # tile-radix_sort_rank-kernel-begin
         :end-before: # tile-radix_sort_rank-kernel-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/radix_sort_rank.cu
         :language: cpp
         :start-after: // tile-radix_sort_rank-kernel-begin
         :end-before: // tile-radix_sort_rank-kernel-end
         :prepend: #include <cuda/coop/tile.cuh>

Each block loads one tile, and ``radix_sort_keys`` returns its keys from the
smallest to the largest. Every tile is sorted on its own. The keys here are
signed integers, and the negative keys of a tile come first. When two tiles
hold the keys -256 to 255 in a scattered order, the result of the first tile
begins ``-256, -219, -218, -217``.

:download:`radix_sort_rank.py <../../../python/cuda_coop_tile/examples/radix_sort_rank.py>`
and
:download:`radix_sort_rank.cu <../../../tile/cpp/examples/primitives/radix_sort_rank.cu>`
are the complete programs, and :doc:`Examples </tile/examples>` shows how to
build and run them. Each runs the kernels on this page and checks their
results.

Values, bits and direction
--------------------------

The next three calls sort scores with their ids, then the cells of a grid.
``keys`` holds the scores and ``values`` the id of each. ``packed`` holds the
cells, each written as ``row * 16 + column``, so bits 0 to 3 of a cell are
its column and the bits from 4 up are its row. ``row_bit`` is an integer the
kernel receives as an argument, here 4:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/radix_sort_rank.py
         :language: python
         :start-after: # tile-radix_sort_rank-calls-begin
         :end-before: # tile-radix_sort_rank-calls-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/radix_sort_rank.cu
         :language: cpp
         :start-after: // tile-radix_sort_rank-calls-begin
         :end-before: // tile-radix_sort_rank-calls-end
         :dedent: 2

* ``best`` holds the scores from the largest down, and ``best_ids`` holds the
  id of each score at the same position.
* ``by_column`` holds the cells in the order of their columns. The sort
  compares bits 0 to 3. A range starts at ``begin_bit`` and stops before
  ``end_bit``.
* ``by_row`` holds the cells in the order of their rows, which are the bits
  from ``row_bit`` up. A C++ sort takes both bounds or neither, so the call
  passes 32, the width of an ``int`` key, for ``end_bit``.

A sort that compares some of the bits still returns whole keys. Keys that are
equal in the compared bits, such as the cells of one column, keep the order
they have in the tile. That holds in a sort from the smallest up and in one
from the largest down.

A bound that the kernel receives is checked when the kernel runs. A
``begin_bit`` below 0 or above ``end_bit``, or an ``end_bit`` above the width
of the key, stops the kernel. The program sees ``unspecified launch failure``
when it next waits for the kernel, and every later launch in the same process
fails too. Check a bound on the host before the launch.

Rank the keys
-------------

``radix_rank_keys`` moves no key. It returns a tile of 32-bit integers that
holds, for each key, the position that a sort by the same bits in the same
direction would give it. A rank compares at most four bits of a key unless
the call names another number:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/radix_sort_rank.py
         :language: python
         :start-after: # tile-radix_sort_rank-rank-begin
         :end-before: # tile-radix_sort_rank-rank-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/radix_sort_rank.cu
         :language: cpp
         :start-after: // tile-radix_sort_rank-rank-begin
         :end-before: // tile-radix_sort_rank-rank-end
         :dedent: 2

* ``column_ranks[i]`` is the position of ``packed[i]`` in ``by_column``, so
  ``by_column[column_ranks[i]]`` is ``packed[i]``.
* ``row_ranks[i]`` is the position of ``packed[i]`` when the cells are sorted
  by row from the last row down.

The number of bits a rank can compare is ``radix_bits`` in Python and the
first argument of ``radix_rank_policy`` in C++. With no ``end_bit`` the range
is that many bits from ``begin_bit`` up and stops at the top of the key, so
``column_ranks`` compares bits 0 to 3 and ``row_ranks`` compares bits 4 to 7.
With a bound that the kernel receives, a range that is empty or wider than
that number of bits stops the kernel too. To order keys by more bits than a
rank compares, sort them.

The result
----------

A sort returns a new tile for each tile it takes, with the same shape and
element type. Each value comes out at the position of its key. A rank
returns one tile of 32-bit integers with the shape of the keys. The inputs
of both keep their values.

Integer and floating-point keys sort by value. A rank takes integer keys.
The API reference says where a sort puts NaN and the two zeros.

Shorter tiles
-------------

With CUDA 13.5 a sort of fewer than 128 keys needs
:ref:`a worker hint on the kernel <tile-scan-shorter-tile>`. This kernel
carries a hint of 1 and sorts a tile of 32 keys:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/radix_sort_rank.py
         :language: python
         :start-after: # tile-radix_sort_rank-small-begin
         :end-before: # tile-radix_sort_rank-small-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/radix_sort_rank.cu
         :language: cpp
         :start-after: // tile-radix_sort_rank-small-begin
         :end-before: // tile-radix_sort_rank-small-end
         :force:

A rank of 32 or 64 keys needs no hint.

Python and C++
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Python
     - C++
   * - The bits a sort compares
     - ``begin_bit`` and ``end_bit``, together or one alone
     - ``begin_bit`` and ``end_bit`` together: ``radix_sort_keys(keys, 0,
       4)``
   * - A sort from the largest down
     - ``descending=True``
     - ``cuda::std::greater<>{}`` after the tiles
   * - A rank from the largest down
     - ``descending=True``
     - The second argument of the policy: ``radix_rank_policy<4, true>{}``
   * - A bound out of range, written in the source
     - Rejected when the kernel is compiled
     - Compiles, and stops the kernel when it runs
   * - Two results
     - A tuple: ``best, best_ids = ...``
     - A structured binding: ``auto [best, best_ids] = ...``

Every argument and rule is in the API reference:
:ref:`Radix sort and rank in Python <tile-python-radix-sort-rank>` and
:ref:`Radix sort and rank in C++ <tile-cpp-radix-sort-rank>`.
