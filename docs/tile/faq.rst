.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

FAQs and troubleshooting
========================

Arrays and tiles
----------------

Does scanning each tile scan the whole array?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No, each block scans the tile it loads and sees nothing of the others, so
the running result starts again in every tile.
:ref:`Tiles <tile-concepts-tiles>` on the Concepts page draws two tiles
scanned this way.

How do I scan a whole array?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use two kernels. The first stores the total of each tile, the exclusive sum
of those totals says where each tile starts, and the second scans each tile
from its start:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../python/cuda_coop_tile/examples/whole_array_scan.py
         :language: python
         :start-after: # tile-whole-array-kernels-begin
         :end-before: # tile-whole-array-kernels-end

      .. literalinclude:: ../../python/cuda_coop_tile/examples/whole_array_scan.py
         :language: python
         :start-after: # tile-whole-array-launches-begin
         :end-before: # tile-whole-array-launches-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../tile/cpp/examples/guide/whole_array_scan.cu
         :language: cpp
         :start-after: // tile-whole-array-kernels-begin
         :end-before: // tile-whole-array-kernels-end
         :prepend: #include <cuda/coop/tile.cuh>

      .. literalinclude:: ../../tile/cpp/examples/guide/whole_array_scan.cu
         :language: cpp
         :start-after: // tile-whole-array-launches-begin
         :end-before: // tile-whole-array-launches-end
         :dedent: 2

* ``totals_kernel`` stores one sum for each tile of 256 counts.
* The lines between the two launches take the exclusive sum of the totals.
  When ``counts`` repeats ``0, 1, 2, 3, 4`` over four tiles, the tiles start
  at ``0, 510, 1021, 1533``. In C++, ``launched`` waits for the first
  kernel, and the host then reads ``totals``.
* ``offsets_kernel`` loads its tile's start as a tile of one element and
  passes it as the value the scan starts from. The second tile's offsets
  begin ``510, 511, 513, 516``.
* The totals and the starts have the element type of the array, so that
  type has to hold the sum of the whole array.

:download:`whole_array_scan.py <../../python/cuda_coop_tile/examples/whole_array_scan.py>`
and :download:`whole_array_scan.cu <../../tile/cpp/examples/guide/whole_array_scan.cu>`
are the complete programs, and :doc:`Examples </tile/examples>` shows how to
build and run them. Each checks every offset against one scan of the whole
array.

Does sorting each tile sort the array?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No, each block sorts its own tile. An array of several tiles comes back with
each tile sorted and nothing ordered across tiles. This holds for
:doc:`merge sort </tile/primitives/merge_sort>` and
:doc:`radix sort </tile/primitives/radix_sort_rank>` alike.

How do I handle a partly filled last tile?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Load it with padding and launch a block for it. Python passes
``padding_mode=ct.PaddingMode.ZERO`` to ``ct.load``, and C++ calls
``load_masked`` and ``store_masked``. Each guide has a program that scans
456 counts in tiles of 256: :ref:`Python <tile-python-partial-tile>` and
:ref:`C++ <tile-cpp-partial-tile>`.

Zeros leave a sum as it is.
:ref:`Rules every kernel follows <tile-concepts-rules>` on the Concepts page
says what the other primitives need.

Does a tile of 256 values need 256 threads?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No, a thread can own several values. With CUDA 13.5 a kernel has 128
threads unless it carries a worker hint, so a scan of 256 values gives each
thread two. ``shuffle_offset`` and ``shuffle_rotate`` are the exception.
They take one value for each thread, so a tile of 256 values needs a hint
of 8, which gives the kernel 256 threads.
:doc:`Composing primitives </tile/composition>` lists the thread counts that
each family accepts.

Primitives
----------

When should I call ``ct.sum`` and when ``coop.sum``?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Call the one that returns the result the next step needs. When both do,
time the whole kernel with each. ``coop.sum`` and ``coop.reduce`` can repeat
the result at every position and take a choice of algorithm. cuTile's own
reductions, such as ``ct.sum`` and ``ct.min``, take rounding and NaN
options. The :doc:`Reduce page </tile/primitives/reduce>` writes one kernel
both ways.

Which sort should I call?
~~~~~~~~~~~~~~~~~~~~~~~~~

Both sorts return the keys of a tile in order, alone or each with its value.
A :doc:`radix sort </tile/primitives/radix_sort_rank>` keeps the values of
equal keys in tile order, can sort by a range of bits, and gives a NaN a
place. A :doc:`merge sort </tile/primitives/merge_sort>` takes
``valid_items`` for a tile that is partly filled. When either fits, time the
whole kernel with each.

Does a histogram keep its counts between calls?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No, each call counts one tile, starting from zero. To count several tiles,
add the results, which are tiles of counts. A histogram counts every
position of its tile, so each zero that pads a partly filled tile adds one
to bin 0. The :doc:`Histogram page </tile/primitives/histogram>` shows both.

Why does an exchange take a thread count?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Because the count decides where each value goes. An exchange regroups a tile
for the threads of the kernel. On a tile that counts from 0 to 255,
``exchange_striped_to_blocked`` for 128 threads begins ``0, 128, 1, 129``,
and for 256 threads it returns the tile unchanged. Python passes the count
as ``block_threads`` and C++ as ``coop::exchange_policy<128>{}``, and
neither has a default.

The count has to equal the kernel's thread count, which is 128 with CUDA
13.5 unless the kernel carries a worker hint. A kernel whose exchange passes
256 needs a hint of 8. :ref:`Workers <tile-concepts-workers>` on the
Concepts page draws the 128-thread case, and
:doc:`Exchange and shuffle </tile/primitives/exchange_shuffle>` shows a
kernel with a hint.

Does TopK sort its result or make it shorter?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Neither: the result has the shape of the input. Its first
``min(k, valid_items)`` positions hold the selected keys in no particular
order, and the other positions are undefined. To get the keys in order, sort
them, as "Sort the selection" on the :doc:`TopK page </tile/primitives/topk>`
does.

Why does Python TopK fail with ``k must be a scalar or rank-zero tile``?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Because ``k`` was a tile with an axis, such as one of shape ``(1,)``. ``k``
takes a Python integer, an integer the kernel receives as an argument, or a
tile of rank zero. Load the value with ``shape=()``, as in
``ct.load(k_arr, (0,), shape=())``. ``valid_items``, ``begin_bit`` and
``end_bit`` take the same forms, and the
:ref:`TopK reference <tile-python-topk>` gives the range of each.

In C++ the four are ``int`` values, and the
:ref:`C++ TopK reference <tile-cpp-topk>` shows how to pass one that a tile
holds.

How long is the result of a run-length decode?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

As long as the call says.
``coop.run_length_decode(run_values, run_lengths, decoded_items=256)`` in
Python and ``coop::run_length_decode<256>(run_values, run_lengths)`` in C++
return the first 256 items of the sequence that the runs stand for, and
``run_length_decode_with_offsets`` also returns the place of each item in
its run. :doc:`Run-length decode </tile/primitives/run_length_decode>` shows
a window that starts later in the sequence.

How do the primitives compare with CUB's block primitives?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A Tile primitive takes a whole tile and returns a new one. In CUB, every
thread of the block calls the primitive with its own items, and the kernel
declares the primitive's ``TempStorage``. In a Tile kernel the compiler
provides the threads and the scratch space.

Sizes differ in the same way. ``cub::BlockRunLengthDecode`` takes the number
of decoded items per thread, and Tile's run-length decode takes the length
of the whole result: ``decoded_items`` in Python and the template argument
of ``coop::run_length_decode<256>`` in C++. The
:doc:`developer guide </tile/development>` follows a sum from the call down
to CUB.

Setting up
----------

Which CUDA Toolkit and packages do I need?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

CUDA Toolkit 13.5 for both languages. Python also needs ``cuda-tile`` 1.8.0
and ``cuda-tile-preview`` 1.8.0, on Python 3.11 through 3.15. C++ needs the
toolkit's ``nvcc`` and CMake 3.25.2 or later. Building ``cuda.coop.tile``
from the CCCL source tree needs the Tile/SIMT interoperation SDK as well,
which is supplied separately. The :doc:`Python </tile/python/installation>`
and :doc:`C++ </tile/cpp/installation>` installation pages have the steps.

Why does ``import cuda.coop.tile`` succeed when my first kernel fails?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Because the import does not load cuTile or compile anything. The first use
of a primitive loads cuTile, and the first launch of a kernel compiles it,
which needs the CUDA 13.5 compiler and the :ref:`TileLib <tile-configuration-tilelib>`. When cuTile is
missing, the first use of a primitive raises ``ImportError`` and names the
packages to install. Run the check on the
:ref:`installation page <tile-python-installation-check>`, then the
:doc:`first Python program </tile/python/index>` in the same environment.

Why does my C++ build use the wrong ``nvcc``?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The package does not choose a compiler. Pass the ``nvcc`` of CUDA 13.5 as
``CMAKE_CUDA_COMPILER`` when you configure a new build directory, as the
commands in the :doc:`C++ guide </tile/cpp/index>` do.

Why is my C++ program not rebuilt when the TileLib changes?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Only a target that calls ``cuda_coop_tile_link`` depends on the TileLib
file, so call it on every target that compiles a Tile kernel
(:ref:`C++ installation <tile-cpp-installation>`). A call on a target that
has no CUDA source yet stops CMake with
``cuda_coop_tile_link: <target> has no CUDA sources``.

Why is the file I set in ``CUDA_COOP_TILE_LIBRARY_PATH`` rejected?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The path is missing or names a directory, the file does not match the
``provider-manifest.json`` beside it, or the file has no manifest and Python
has no ``CUDA_COOP_TILE_LIBRARY_VERSION``. The installed TileLib is not
tried in its place.

A TileLib rebuilt beside the manifest of an earlier build no longer matches
it. Without a manifest, give ``CUDA_COOP_TILE_LIBRARY_VERSION`` a new value
after each rebuild.

Python raises ``RuntimeError``, or ``TileTypeError`` when the check runs
while a kernel is compiled. CMake checks the path and the manifest when
``find_package(cuda-coop-tile)`` runs and reports the package as not found.
:ref:`Configuration <tile-configuration-tilelib>` says what the manifest
check compares.

When a kernel fails
-------------------

Why does a kernel fail with ``failed to compile Tile IR program``?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The message names neither a call nor a reason, so start with the kernel's
thread count. With CUDA 13.5 a kernel has 128 threads unless it carries a
worker hint. A scan of 64 values accepts 32 or 64 threads, so it needs a
hint.

Calls that compile on their own can fail together for the same reason. An
exchange with ``block_threads=128`` accepts only 128 threads, so it cannot
share a kernel with the scan of 64 values.
:doc:`Composing primitives </tile/composition>` lists the thread counts that
each family accepts and shows a worker hint that serves two calls.
:ref:`Configuration <tile-configuration-tracing>` shows how to record a
trace, which lists the thread counts each call can be compiled for.

A tile that is too long for a sort, a TopK, an exchange or a run-length
decode gives the same message. The :doc:`Python </tile/python/api>` and
:doc:`C++ </tile/cpp/api>` references give the longest tile each takes.

What should a bug report include?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A program that shows the problem, the versions of ``cuda-coop-tile``,
``cuda-tile`` and ``cuda-tile-preview``, the whole error message and a trace
of the compilation. :ref:`Configuration <tile-configuration-bug-report>` has
the full list and shows how to record a trace.
