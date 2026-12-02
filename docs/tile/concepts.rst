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
   :figclass: tile-wide-figure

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
   :figclass: tile-wide-figure

   Labels in runs of four, the flag at the start of each run, and the
   running sum of the flags.

* ``discontinuity_flag_heads`` returns a tile of flags: 1 where a run begins
  and 0 elsewhere.
* ``inclusive_sum`` takes that tile as it would take one loaded from an
  array, and its running sum numbers the runs from 1 to 64.
* The kernel declares no scratch space and synchronizes nothing between the
  two calls. The compiler provides what each call needs.

.. _tile-concepts-results:

Results
-------

Every result is a new tile, and the primitive decides its shape. A scan
returns a value for each position of its input. A reduction computes one
value, which this kernel subtracts from the tile it came from:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../python/cuda_coop_tile/examples/reduce.py
         :language: python
         :start-at: def shift_kernel
         :end-before: # tile-reduce-kernel-end
         :prepend: @ct.kernel

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../tile/cpp/examples/primitives/reduce.cu
         :language: cpp
         :start-at: __tile_global__ void shift_kernel
         :end-before: // tile-reduce-kernel-end

.. figure:: visualizations/concept-results.svg
   :alt: A row named values counts up from -19 to 236. An arrow named reduce
         leads to minimum, drawn twice. For Python it is one cell holding
         -19. For C++ it is a row of 256 cells that each hold -19. An arrow
         named values - minimum leads to a row named shifted that counts
         from 0 to 255.
   :width: 100%
   :figclass: tile-wide-figure

   A tile that counts up from -19, its smallest value and the difference.

* In Python ``minimum`` is a tile of shape ``()``, which holds one value,
  and the subtraction applies it at every position.
* In C++ ``coop::reduce(values, cuda::minimum<>{})`` returns a tile of 256
  with the minimum at every position.
* ``values`` keeps its values, so the kernel uses it again after the call.

A result has one of four shapes:

* The shape of the input: scans, exchanges and shuffles, differences and
  flags, sorts, ranks and TopK, and a reduction that repeats its result at
  every position.
* One value for the tile, or one for each row or column of a matrix: the
  other reductions.
* One count for each bin: histograms.
* A length that the call names: run-length decode.

Some calls return two tiles. A sort of keys and values returns both in the
new order, with each value at the position of its key. Every position of a
result is defined, with one exception: a TopK puts the keys it selects in the
first positions and leaves the rest undefined. The
:doc:`primitives table <primitives/index>` leads to each family.

.. _tile-concepts-workers:

Workers
-------

The compiler chooses the threads that run a kernel, its workers, and a call
says nothing about them. An exchange is the exception. It regroups a tile for
a number of threads, so the call states that number:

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
   :figclass: tile-wide-figure

   256 values regrouped for 128 threads.

* With 128 threads and 256 values, each thread owns two values. Thread 0
  takes positions 0 and 128, thread 1 takes 1 and 129, so ``blocked`` begins
  ``0, 128, 1, 129``.
* ``exchange_blocked_to_striped`` with the same number puts the values back.
* The number is the kernel's thread count, the number of threads that run
  each block. With CUDA 13.5 that count is 128 by default, which is four
  worker warps of 32 threads each.

A worker hint on the kernel sets the count.
:ref:`A shorter tile <tile-scan-shorter-tile>` on the Scan page shows one,
and :doc:`Composing primitives <composition>` covers kernels with several
calls.

.. _tile-concepts-rules:

Rules every kernel follows
--------------------------

Some choices are made when the kernel is compiled and others when it runs:

* The shape and element type of every tile are fixed at compile time. So is
  each option that picks what a call does: the operation of a scan, the
  number of bins of a histogram, the thread count of an exchange.
* A value that a call computes with can be set at each launch: the value a
  scan starts from, or the number of keys a TopK selects. The kernel
  receives it as an argument or computes it.

The reductions take tiles with one axis or more. Every other primitive takes
a one-dimensional tile whose length is a multiple of 32. Most of them also
need a length that is a multiple of the kernel's thread count, so with CUDA
13.5 a scan or a TopK of 32 or 64 values needs a worker hint. Each entry of
the API reference gives the lengths it takes.

The last tile of an array can be partly filled. Load it with padding that
leaves the result right. Zeros leave a sum as it is. In a histogram they add
to the count of bin 0, so subtract the number of padded positions from that
count. TopK takes ``valid_items``, the number of positions that hold data,
and merge sort takes it together with ``oob_default``, the key for the other
positions. Each guide has a program with a partly filled tile and names the
other paddings: :ref:`Python <tile-python-partial-tile>` and
:ref:`C++ <tile-cpp-partial-tile>`.

.. _tile-concepts-languages:

Python and C++
--------------

Python and C++ differ in how a call is written, in the shape a reduction
returns and in whether a sum takes a tile of ``bool``:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Python
     - C++
   * - The operation of a scan or a reduction
     - A name: ``scan_op="max"`` for a scan, ``binary_op="max"`` for a
       reduction
     - A function object: ``cuda::maximum<>{}``
   * - A value set at each launch
     - A keyword after the tiles: ``k=count``
     - An argument after the tiles: ``topk_max_keys(keys, count)``
   * - An option fixed at compile time
     - Also a keyword: ``bins=128``, ``block_threads=128``
     - A template argument, as in ``histogram<128>(samples)``, or a policy
       object passed last, as in ``exchange_policy<128>{}``
   * - The reduction of a whole tile
     - One value, a tile of shape ``()``
     - ``sum<0>(values)`` keeps the axis with extent one, and
       ``sum(values)`` repeats the value at every position
   * - A tile of ``bool``
     - ``sum`` counts the true values
     - Rejected
   * - Two results
     - A tuple: ``keys, values = ...``
     - A structured binding: ``auto [keys, values] = ...``

Each family page has a table of its own differences, and the
:doc:`Python <python/api>` and :doc:`C++ <cpp/api>` references have every
rule.
