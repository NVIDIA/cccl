.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-concepts:

Concepts
========

A Tile kernel loads tiles of its arrays, calls primitives on them and stores
the tiles that come back. This page introduces the ideas behind such a
kernel, each with an example and a picture. The :doc:`Python <python/api>`
and :doc:`C++ <cpp/api>` references have the complete rules.

.. _tile-concepts-tiles:

Tiles
-----

A tile is one block's piece of an array. The kernel picks the piece by its
tile coordinate, and the tile's shape and element type are fixed when the
kernel is compiled.

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../python/cuda_coop_tile/examples/block_scan.py
         :language: python
         :start-at: import cuda.tile as ct
         :end-at: ct.store(offsets

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../tile/cpp/examples/block_scan.cu
         :language: cpp
         :start-at: namespace ct
         :end-before: bool check
         :prepend: #include <cuda/coop/tile.cuh>

.. figure:: visualizations/concept-tiles.svg
   :alt: An array named counts with 512 cells in two groups of 256. An arrow
         leads from each group to a card for one block, block 0 and block 1,
         and from each card to the matching group of an array named offsets.
         The offsets of the first group begin 0, 0, 1, 3 and those of the
         second begin 0, 256, 513, 771.
   :width: 100%

   The kernel launched with two blocks over 512 counts.

* The shape, 256, is the length of one tile. Each extent of a shape, the
  length along one axis, is a power of two: a tile of 100 values is rejected
  in both languages.
* The coordinate counts tiles. Block 1 loads coordinate 1, which is elements
  256 to 511.
* The element type comes from the array. These counts are ``int32``, so the
  tile and the sums are ``int32``.

A primitive works on the tile it is given. Block 1's sums start again from
zero because ``exclusive_sum`` sees tile 1 and nothing of tile 0.

.. _tile-concepts-calls:

Calls
-----

A primitive is one call that takes tiles and returns new ones, so the result
of one call goes straight into the next. This kernel numbers the runs of
equal values in a tile with two calls:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../python/cuda_coop_tile/examples/run_ids.py
         :language: python
         :start-at: @ct.kernel
         :end-at: ct.store(ids

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../tile/cpp/examples/guide/run_ids.cu
         :language: cpp
         :start-at: __tile_global__ void run_ids_kernel
         :end-before: bool check

.. figure:: visualizations/concept-calls.svg
   :alt: Three rows of 256 cells. The first, values, holds labels in runs of
         four: 7, 7, 7, 7, 8, 8, 8, 8. An arrow named
         discontinuity_flag_heads leads to the second row, heads, with a 1
         under the first label of each run and 0 elsewhere. An arrow named
         inclusive_sum leads to the third row, run_ids: 1, 1, 1, 1, 2, 2, 2,
         2, up to 64 in the last cell.
   :width: 100%

   Labels in runs of four, the flag at the start of each run, and the
   running sum of the flags.

* ``discontinuity_flag_heads`` returns a tile of flags: 1 where a run begins
  and 0 elsewhere.
* ``inclusive_sum`` takes that tile as it would take one loaded from an
  array, and its running sum numbers the runs from 1 to 64.
* The kernel declares no scratch space and places no barrier between the two
  calls. The compiler provides what each call needs.

.. _tile-concepts-workers:

Workers
-------

The compiler chooses the threads that run a kernel, and a call leaves them
unnamed. An exchange is the exception. It regroups a tile for a number of
threads, so the call states that number:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../python/cuda_coop_tile/examples/exchange_shuffle.py
         :language: python
         :start-after: # tile-exchange-kernel-begin
         :end-before: # tile-exchange-kernel-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../tile/cpp/examples/primitives/exchange_shuffle.cu
         :language: cpp
         :start-after: // tile-exchange-kernel-begin
         :end-before: // tile-exchange-kernel-end

.. figure:: visualizations/concept-exchange-width.svg
   :alt: A row named values with cells 0 to 255, the first 128 in one color
         and the last 128 in another. Below it a row named blocked, grouped
         in pairs under the labels thread 0, thread 1, thread 2 and thread
         127. Lines join values 0 and 128 to thread 0, 1 and 129 to thread 1,
         and 2 and 130 to thread 2. Thread 127 holds 127 and 255.
   :width: 100%

   256 values regrouped for 128 threads.

* With 128 threads and 256 values, each thread owns two values. Thread 0
  takes positions 0 and 128, thread 1 takes 1 and 129, so ``blocked`` begins
  ``0, 128, 1, 129``.
* ``exchange_blocked_to_striped`` with the same number puts the values back.
* The number is the kernel's thread count, the number of threads that run
  each block. With CUDA 13.5 that count is 128 unless the kernel carries a
  worker hint.

The :doc:`programming model <programming_model>` covers results, partial
tiles and worker hints.
