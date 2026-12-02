.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-merge-sort:

Merge sort
==========

A merge sort returns the keys of a tile in order. It can carry a value with
each key, such as the key's id. ``[5, 2, 8, 1, 9, 3, 7, 4]`` sorts to
``[1, 2, 3, 4, 5, 7, 8, 9]``.

.. coop-visualization:: tile-merge-sort

   .. only:: html

      .. figure:: merge_sort.svg
         :alt: The keys 5, 2, 8, 1, 9, 3, 7, 4 have the values 10 to 80. One
               result holds the keys in order: 1, 2, 3, 4, 5, 7, 8, 9. A
               second result holds the value of each key at the position of
               that key: 40, 20, 60, 80, 10, 70, 30, 50.
         :width: 100%

         The keys of a tile in order, each with its value.

   ``result, result_values = coop.merge_sort_pairs(keys, values)`` in
   Python, or
   ``auto [result, result_values] = coop::merge_sort_pairs(keys, values);``
   in C++, on eight keys:

   .. code-block:: text

      position         0   1   2   3   4   5   6   7
      keys             5   2   8   1   9   3   7   4
      values          10  20  30  40  50  60  70  80
      result           1   2   3   4   5   7   8   9
      result_values   40  20  60  80  10  70  30  50

Sort scores with their ids
--------------------------

This kernel sorts each tile of 256 scores from the smallest to the largest
and keeps the id of each score with it:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/merge_sort.py
         :language: python
         :start-after: # tile-merge_sort-kernel-begin
         :end-before: # tile-merge_sort-kernel-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/merge_sort.cu
         :language: cpp
         :start-after: // tile-merge_sort-kernel-begin
         :end-before: // tile-merge_sort-kernel-end
         :prepend: #include <cuda/coop/tile.cuh>

The kernel loads a tile of scores and a tile of their ids.
``merge_sort_pairs`` returns two tiles of 256. One holds the scores in
order, and the other holds the id of each score at the position of that
score. The complete programs run the kernel on 512 ids in two tiles and
give id ``i`` the score ``i * 73 % 512``. Every score from 0 to 511 occurs
once, in a scattered order. The first tile holds ids 0 to 255, so it holds
half of those scores. Its sorted scores begin ``0, 37, 38, 39``, and their
ids begin ``0, 253, 246, 239``.

:download:`merge_sort.py <../../../python/cuda_coop_tile/examples/merge_sort.py>`
and
:download:`merge_sort.cu <../../../tile/cpp/examples/primitives/merge_sort.cu>`
are the complete programs, and :doc:`Examples </tile/examples>` shows how to
build and run them. Each runs the kernels on this page and checks their
results.

Sort keys alone
---------------

``merge_sort_keys`` sorts a tile of keys that have no values. These two
calls sort the same tile:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/merge_sort.py
         :language: python
         :start-after: # tile-merge_sort-calls-begin
         :end-before: # tile-merge_sort-calls-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/merge_sort.cu
         :language: cpp
         :start-after: // tile-merge_sort-calls-begin
         :end-before: // tile-merge_sort-calls-end
         :dedent: 2

* ``smallest_first`` holds the keys from the smallest to the largest.
* ``largest_first`` holds them from the largest to the smallest.

``merge_sort_pairs`` takes the same argument for the order, which is fixed
when the kernel is compiled.

Sort the first keys of a tile
-----------------------------

When only the first positions of a tile hold data, pass their number as
``valid_items`` and a key for the other positions as ``oob_default``. A call
passes both or neither. ``count`` is an integer the kernel receives as an
argument:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/merge_sort.py
         :language: python
         :start-after: # tile-merge_sort-partial-begin
         :end-before: # tile-merge_sort-partial-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/merge_sort.cu
         :language: cpp
         :start-after: // tile-merge_sort-partial-begin
         :end-before: // tile-merge_sort-partial-end
         :dedent: 2

Each sort reads the first ``count`` keys, reads ``oob_default`` at every
later position, and returns all 256 in order. With a ``count`` of 193:

* ``first`` holds the 193 scores from the smallest to the largest, then
  2147483647 at its last 63 positions.
* ``ranked`` holds the 193 scores from the largest to the smallest, then -1
  at its last 63 positions. ``ranked_ids`` holds the id of each score, then 0
  at its last 63 positions. The sort gives each ``oob_default`` key the
  value 0.

Both calls pass an ``oob_default`` that sorts after every score. 2147483647
is larger than every score, so it comes last in a sort from the smallest,
and -1 is smaller than every score, so it comes last in a sort from the
largest. The scores then fill the first ``count`` positions. An
``oob_default`` that sorts before a key comes before it in the result, as
the explorer shows. The :doc:`TopK page <topk>` uses the two arguments to
sort the keys that a selection kept.

``count`` can be anything from 0 to 256, the length of the tile. A value
outside that range stops the kernel. The program sees
``unspecified launch failure`` when it next waits for the kernel, and every
later launch in the same process fails too. Check a count on the host before
the launch.

The result
----------

A merge sort returns a new tile for each tile it takes, with the same shape
and element type, and its inputs keep their values. Every position of a
result is defined.

Each key comes with its own value. Keys that are equal can come with their
values in any order, and the explorer draws them in the order of their
positions. An ``oob_default`` equal to a key counts as one more copy of that
key, so its value of 0 can come before or after the value that the key
came with. Pass an ``oob_default`` that no key equals to keep the zeros
apart from the values that came with keys.

Shorter tiles
-------------

A tile of 32 keys sorts in any kernel. A sort of more than 32 keys takes the
tile lengths that a scan takes: with CUDA 13.5 a tile of 64 keys needs
:ref:`a worker hint on the kernel <tile-scan-shorter-tile>`. The lengths a
sort takes are under ``keys`` in the
:ref:`Python reference <tile-python-merge-sort>` and the
:ref:`C++ reference <tile-cpp-merge-sort>`.

Several tiles
-------------

A sort covers one tile. The first kernel on this page runs once for each
tile of its arrays, so an array of two tiles comes back as two sorted runs.
The second run starts again from its own smallest score, and nothing is
ordered across tiles.

Python and C++
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Python
     - C++
   * - From the largest to the smallest
     - ``descending=True``
     - ``cuda::std::greater<>{}`` after the tiles
   * - ``valid_items`` and ``oob_default``
     - Keywords. ``valid_items`` is an integer and ``oob_default`` a
       number. Each is written in the source, received by the kernel, or
       held in a tile of one element
     - Two arguments after the tiles and the order:
       ``merge_sort_keys(keys, count, 2147483647)``
   * - A ``valid_items`` out of range, written in the source
     - Rejected when the kernel is compiled
     - Compiles, and stops the kernel when it runs
   * - An ``oob_default`` outside the range of the key type, or a
       floating-point number for integer keys, written in the source
     - Rejected when the kernel is compiled
     - Converted to the key type as C++ converts it
   * - Two results
     - A tuple: ``ordered_keys, ordered_values = ...``
     - A structured binding: ``auto [ordered_keys, ordered_values] = ...``

Every argument and rule is in the API reference:
:ref:`Merge sort in Python <tile-python-merge-sort>` and
:ref:`Merge sort in C++ <tile-cpp-merge-sort>`.
