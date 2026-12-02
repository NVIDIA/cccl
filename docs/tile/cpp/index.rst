.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-cpp-guide:

Tile for C++
============

``cuda::coop::tile`` is called inside a ``__tile_global__`` kernel. This
program turns the counts in two tiles into starting offsets and checks every
one:

.. literalinclude:: ../../../tile/cpp/examples/block_scan.cu
   :language: cpp
   :start-at: #include <cuda/coop/tile.cuh>

The kernel
----------

* ``__tile_global__`` marks a Tile kernel.
* Each ``tensor_span`` describes a whole array of 512 ``int``, and each
  ``partition_view`` splits one into tiles of 256.
* ``ct::bid().x`` is the index of the block that is running, 0 or 1 here.
* ``input.load(tile_index)`` reads one tile of ``counts``. ``tile_index`` is
  the tile coordinate, so block 1 reads elements 256 to 511.
* ``coop::exclusive_sum`` returns a new tile of the same shape and element
  type. Each position holds the sum of the values before it in this tile.
* ``output.store(sums, tile_index)`` writes that tile to ``offsets`` at the
  same tile coordinate.

The launch
----------

``offsets_kernel<<<tile_count, 1>>>(counts, offsets)`` starts two blocks, one
for each tile. The second launch argument of a Tile kernel is always ``1``.
The compiler chooses the threads that run each block.

The first tile's counts begin ``0, 1, 2, 3`` and its offsets begin
``0, 0, 1, 3``. The second tile's counts begin ``256, 257, 258, 259``, and
its offsets start again from zero: ``0, 256, 513, 771``.

A longer array takes a larger ``tile_count``, which sets both ``size`` and the
number of blocks.

Build and run
-------------

After :doc:`installation`, run these commands from the repository root on
Linux. ``/path/to/tile-install`` is the install prefix from the installation
page, and ``120`` is the compute capability of the GPU, 12.0 here. To build
outside the checkout, download
:download:`block_scan.cu <../../../tile/cpp/examples/block_scan.cu>` and
:download:`CMakeLists.txt <../../../tile/cpp/examples/CMakeLists.txt>` into
one directory and pass it to ``cmake -S``.

.. code-block:: bash

   cmake -S tile/cpp/examples -B build/block-scan -G Ninja \
       -DCMAKE_PREFIX_PATH=/path/to/tile-install \
       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
       -DCMAKE_CUDA_ARCHITECTURES=120
   cmake --build build/block-scan
   ./build/block-scan/block_scan

The program checks all 512 offsets and prints the first four of each tile:

.. code-block:: text

   PASS: offsets begin 0 0 1 3 and 0 256 513 771

The CMake project:

.. literalinclude:: ../../../tile/cpp/examples/CMakeLists.txt
   :language: cmake
   :start-at: cmake_minimum_required

``cuda_coop_tile_link`` gives the target the include paths, C++20 and the two
``nvcc`` options a Tile kernel needs, ``--enable-tile --tile-preview=simt``.
It also points the compiler at the installed TileLib, the file
``cuda_coop_tile.tilelib`` that holds the primitives, and rebuilds the program
when that file changes.

:ref:`Tiles <tile-concepts-tiles>` on the Concepts page draws this program.
From here, the :doc:`programming guide <programming>` introduces the other
primitives, the :doc:`API reference <api>` documents every function, and
:doc:`C++ algorithms and worker warps <advanced>` covers policies and worker
hints.

.. toctree::
   :hidden:

   programming
   installation
   api
   advanced
