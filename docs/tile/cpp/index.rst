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

:ref:`Build and run <tile-cpp-build>` shows how to build the program and
what it prints.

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
number of blocks. :ref:`Tiles <tile-concepts-tiles>` on the Concepts page
draws this program.

.. _tile-cpp-build:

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

.. _tile-cpp-partial-tile:

A partly filled last tile
-------------------------

An array of 456 counts fills one tile of 256 and 200 positions of a second.
This kernel also takes the array's length when it runs:

.. literalinclude:: ../../../tile/cpp/examples/guide/partial_tile.cu
   :language: cpp
   :start-at: __tile_global__ void offsets_kernel
   :end-before: bool check

* ``ct::extents<int, ct::dynamic_extent>{size}`` describes an array whose
  length is known when the kernel runs. The shape of a tile stays a
  ``ct::shape``, fixed when the kernel is compiled.
* ``load_masked`` fills the positions past the end of ``counts`` with zeros,
  which leave a sum as it is.
* ``store_masked`` writes the 200 positions that lie inside ``offsets`` and
  nothing past its end.
* The launch takes two blocks. The partly filled tile needs one too.

:download:`partial_tile.cu <../../../tile/cpp/examples/guide/partial_tile.cu>`
runs this kernel and checks both tiles. Build it from the repository root
with the
:download:`CMakeLists.txt <../../../tile/cpp/examples/guide/CMakeLists.txt>`
of its directory:

.. code-block:: bash

   cmake -S tile/cpp/examples/guide -B build/guide -G Ninja \
       -DCMAKE_PREFIX_PATH=/path/to/tile-install \
       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
       -DCMAKE_CUDA_ARCHITECTURES=120
   cmake --build build/guide
   ./build/guide/partial_tile

The program prints the number of blocks and the first six offsets of the
last tile:

.. code-block:: text

   PASS: 2 blocks, the last tile's offsets begin 0 1 3 6 10 10

The same build makes ``run_ids``, the program of the next section. To build
outside the checkout, download ``CMakeLists.txt`` and the sources you want
into one directory and pass it to ``cmake -S``.

For another primitive, choose padding that leaves its result right. A tile
of floating-point values can also be padded with negative zero, an infinity
or NaN: ``input.load_masked<ct::view_padding::positive_inf>(tile_index)``.
A tile of integers takes zero only. TopK takes a count of the positions that
hold data, and merge sort takes that count with a key for the other
positions.

Two calls in one kernel
-----------------------

The result of a primitive is a tile, so it can be the input of the next one.
This kernel numbers the runs of equal values in a tile:

.. literalinclude:: ../../../tile/cpp/examples/guide/run_ids.cu
   :language: cpp
   :start-at: __tile_global__ void run_ids_kernel
   :end-before: bool check

``heads`` holds a 1 where a run begins, and the running sum of those flags
numbers the runs. Labels ``7, 7, 7, 7, 8, 8`` give ``1, 1, 1, 1, 2, 2``.
:download:`run_ids.cu <../../../tile/cpp/examples/guide/run_ids.cu>` numbers
256 labels in runs of four, checks all 64 runs and prints
``PASS: run ids begin 1 1 1 1 2 2 and end at 64``.
:ref:`Calls <tile-concepts-calls>` on the Concepts page draws the runs.

Checking a result
-----------------

Each program computes the same result on the host and compares the two, as
``offsets_match`` does in ``block_scan.cu``. Integer results match exactly. A
floating-point sum can differ from a sequential loop in its last bits, so
compare those with a tolerance.

From here, :doc:`Concepts </tile/concepts>` explains results and workers,
the :doc:`primitives table </tile/primitives/index>` lists the nine
families, the :doc:`API reference <api>` documents every function, and
:doc:`Composing primitives </tile/composition>` covers worker hints
and algorithms.
:doc:`Examples </tile/examples>` lists every program and links each file.

.. toctree::
   :hidden:

   installation
   api
