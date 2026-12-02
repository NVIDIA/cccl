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

The :doc:`programming model <programming_model>` covers results, partial
tiles and the threads behind a kernel.
