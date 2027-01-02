.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-exchange-shuffle:

Exchange and shuffle
====================

An exchange regroups the values of a tile, and a shuffle shifts or rotates
them. On a tile that holds 0 to 255, ``exchange_striped_to_blocked`` with
``block_threads=128`` returns ``0, 128, 1, 129`` and so on, and a rotation by
3 returns 3 to 255, then ``0, 1, 2``.

.. coop-visualization:: tile-exchange-shuffle

   .. only:: html

      .. figure:: exchange_shuffle.svg
         :alt: A tile named values holds 0 to 255. Its first four positions
               hold 0, 1, 2, 3 and its last four hold 252, 253, 254, 255.
               The first four positions of the result hold 0, 128, 1, 129
               and its last four hold 126, 254, 127, 255. Each pair of
               neighbors in the result has one value from positions 0 to 127
               and one from positions 128 to 255.
         :width: 100%

         A tile of 256 values regrouped with ``block_threads=128``.

   ``result = coop.exchange_striped_to_blocked(values, block_threads=128)`` in
   Python, or ``auto result = coop::exchange_striped_to_blocked(values,
   coop::exchange_policy<128>{});`` in C++, on a tile that holds 0 to 255.
   The first four and the last four positions:

   .. code-block:: text

      position   0    1   2    3   4..251   252   253   254   255
      values     0    1   2    3      ...   252   253   254   255
      result     0  128   1  129      ...   126   254   127   255

Regroup a tile
--------------

This kernel makes both exchanges of one tile of 256 values:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/exchange_shuffle.py
         :language: python
         :start-after: # tile-exchange_shuffle-kernel-begin
         :end-before: # tile-exchange_shuffle-kernel-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/exchange_shuffle.cu
         :language: cpp
         :start-after: // tile-exchange_shuffle-kernel-begin
         :end-before: // tile-exchange_shuffle-kernel-end
         :prepend: #include <cuda/coop/tile.cuh>

When ``source`` holds 0 to 255:

* ``blocked`` begins ``0, 128, 1, 129, 2, 130``. Values that were 128
  positions apart are neighbors.
* ``striped`` begins ``0, 2, 4, 6``. The neighbors 0 and 1 are 128 positions
  apart: position 128 holds 1.

The two names say where the values of a group are. With ``block_threads=128`` a
tile of 256 values has 128 groups of two. In a striped tile the two values of
a group are 128 positions apart, and in a blocked tile they are neighbors.

Each exchange undoes the other: ``exchange_blocked_to_striped`` of
``blocked``, with the same ``block_threads``, holds 0 to 255 again.

:download:`exchange_shuffle.py <../../../python/cuda_coop_tile/examples/exchange_shuffle.py>` and
:download:`exchange_shuffle.cu <../../../tile/cpp/examples/primitives/exchange_shuffle.cu>`
are the complete programs, and :doc:`Examples </tile/examples>` shows how to
build and run them. Each runs the kernels on this page and one that makes
this round trip, and checks their results.

The value of ``block_threads``
------------------------------

``block_threads`` is the kernel's thread count. With CUDA 13.5 that count is
128 unless the kernel carries a worker hint, and a hint of ``W`` makes it
``32 * W``. An exchange that passes another number fails to compile.
:ref:`Workers <tile-concepts-workers>` on the Concepts page draws the
128-thread case.

This kernel carries a hint of 2, so its exchange passes 64:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/exchange_shuffle.py
         :language: python
         :start-after: # tile-exchange_shuffle-width-begin
         :end-before: # tile-exchange_shuffle-width-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/exchange_shuffle.cu
         :language: cpp
         :start-after: // tile-exchange_shuffle-width-begin
         :end-before: // tile-exchange_shuffle-width-end
         :force:

On the same 256 values ``blocked`` now begins ``0, 64, 128, 192, 1, 65``:
four values that were 64 positions apart, then the next four.

Shift and rotate a tile
-----------------------

These four calls shift a tile of 128 values.
:ref:`Tile lengths <tile-exchange-shuffle-lengths>` says which lengths each
call takes. ``distance`` is an integer the kernel receives as an argument:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/exchange_shuffle.py
         :language: python
         :start-after: # tile-exchange_shuffle-calls-begin
         :end-before: # tile-exchange_shuffle-calls-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/exchange_shuffle.cu
         :language: cpp
         :start-after: // tile-exchange_shuffle-calls-begin
         :end-before: // tile-exchange_shuffle-calls-end
         :dedent: 2

When the tile holds 0 to 127:

* ``previous`` begins ``0, 0, 1, 2``. Each position takes the value before
  it, and position 0 keeps its own.
* ``following`` ends ``126, 127, 127``. Each position takes the value after
  it, and the last position keeps its own.
* ``shifted`` ends ``127, 125, 126, 127``. Each position takes the value
  three positions after it. The last three have none and keep their own.
* ``rotated`` ends ``126, 127, 0, 1`` when the kernel is launched with a
  ``distance`` of 2. After the last position the count goes on from
  position 0.

On a tile of ``N`` values ``shuffle_offset`` takes a distance from
``-(N - 1)`` to ``N - 1``. A negative distance takes the value that many
positions before. ``shuffle_rotate`` takes a distance from 0 to ``N - 1``.
To rotate the other way by ``r``, pass ``N - r``: a distance of 125 on this
tile takes the value three positions before.

A kernel that runs with a distance outside its range stops. The program sees
``unspecified launch failure`` when it next waits for the kernel, and every
later launch in the same process fails too. Check a distance on the host
before the launch.

The result
----------

Each call returns a new tile with the shape and element type of its input.
Every position holds a value, and the input keeps its values. An exchange and
a rotation return every value once. ``shuffle_up``, ``shuffle_down`` and
``shuffle_offset`` lose the values shifted off the tile and hold others
twice.

A call covers one tile. In a kernel that runs on several tiles, no value
moves from one tile to the next.

.. _tile-exchange-shuffle-lengths:

Tile lengths
------------

The three kinds of call take different lengths:

* An exchange takes a multiple of ``block_threads``.
* ``shuffle_up`` and ``shuffle_down`` take the lengths a scan takes. With
  CUDA 13.5 a tile of fewer than 128 values needs
  :ref:`a worker hint on the kernel <tile-scan-shorter-tile>`.
* ``shuffle_offset`` and ``shuffle_rotate`` take one length: the kernel's
  thread count.

This kernel shifts and rotates 256 values, so it carries a hint of 8:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/exchange_shuffle.py
         :language: python
         :start-after: # tile-exchange_shuffle-long-begin
         :end-before: # tile-exchange_shuffle-long-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/exchange_shuffle.cu
         :language: cpp
         :start-after: // tile-exchange_shuffle-long-begin
         :end-before: // tile-exchange_shuffle-long-end
         :force:

When ``source`` holds 0 to 255, ``shifted`` begins ``0, 1, 2, 0, 1`` and
``rotated`` ends ``255, 0, 1, 2``.

Python and C++
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Python
     - C++
   * - ``block_threads``
     - A keyword: ``block_threads=128``
     - A policy after the tile: ``coop::exchange_policy<128>{}``
   * - ``distance``
     - A keyword. A Python integer, an integer the kernel receives, or a
       tile of one element
     - An ``int`` after the tile, or a ``ct::tile<int, ct::shape<1>>``
   * - A distance out of range, written in the source
     - Rejected when the kernel is compiled
     - Compiles, and stops the kernel when it runs

Every argument and rule is in the API reference:
:ref:`Exchange and shuffle in Python <tile-python-exchange-shuffle>` and
:ref:`Exchange and shuffle in C++ <tile-cpp-exchange-shuffle>`.
