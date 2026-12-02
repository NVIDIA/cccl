.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-adjacent-discontinuity:

Adjacent difference and discontinuity
=====================================

An adjacent difference subtracts from each value of a tile the value next to
it. A discontinuity flag is 1 where a run of equal values begins or ends. For
``[2, 2, 5, 5, 5, 1, 4, 4]``, each value minus the one before it gives
``[2, 0, 3, 0, 0, -4, 3, 0]``, and the runs begin at positions 0, 2, 5 and 6.

.. coop-visualization:: tile-adjacent-discontinuity

   .. only:: html

      .. figure:: adjacent_discontinuity.svg
         :alt: The values 2, 2, 5, 5, 5, 1, 4, 4 in four runs, and under them
               the differences 2, 0, 3, 0, 0, -4, 3, 0. Position 0 holds the
               first value, 2. Every other position holds its value minus
               the value before it.
         :width: 100%

         Each value of a tile minus the value before it.

   ``differences = coop.adjacent_difference_subtract_left(values)`` in Python,
   or ``auto differences = coop::adjacent_difference_subtract_left(values);``
   in C++, on eight values:

   .. code-block:: text

      position      0   1   2   3   4   5   6   7
      values        2   2   5   5   5   1   4   4
      differences   2   0   3   0   0  -4   3   0

Changes between readings
------------------------

This kernel subtracts from each reading the reading before it, for every tile
of 256 readings:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/adjacent_discontinuity.py
         :language: python
         :start-after: # tile-adjacent_discontinuity-kernel-begin
         :end-before: # tile-adjacent_discontinuity-kernel-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/adjacent_discontinuity.cu
         :language: cpp
         :start-after: // tile-adjacent_discontinuity-kernel-begin
         :end-before: // tile-adjacent_discontinuity-kernel-end
         :prepend: #include <cuda/coop/tile.cuh>

Each block loads the tile at its own coordinate and stores the differences at
the same coordinate. When the readings begin ``10, 10, 10, 12``, the
differences begin ``10, 0, 0, 2``. Position 0 has no reading before it in the
tile, so it holds the reading itself.

:download:`adjacent_discontinuity.py <../../../python/cuda_coop_tile/examples/adjacent_discontinuity.py>`
and
:download:`adjacent_discontinuity.cu <../../../tile/cpp/examples/primitives/adjacent_discontinuity.cu>`
are the complete programs. Each runs the kernels on this page and checks
their results.

The right difference and the flags
----------------------------------

These three calls take the same tile:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/adjacent_discontinuity.py
         :language: python
         :start-after: # tile-adjacent_discontinuity-calls-begin
         :end-before: # tile-adjacent_discontinuity-calls-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/adjacent_discontinuity.cu
         :language: cpp
         :start-after: // tile-adjacent_discontinuity-calls-begin
         :end-before: // tile-adjacent_discontinuity-calls-end
         :dedent: 2

* ``right`` holds each reading minus the reading after it. The last position
  holds its own reading.
* ``heads`` holds a 1 where a run of equal readings begins and a 0 elsewhere.
  Position 0 always begins a run.
* ``tails`` holds a 1 where a run ends. The last position always ends one.

One call returns both sets of flags:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/adjacent_discontinuity.py
         :language: python
         :start-after: # tile-adjacent_discontinuity-pair-begin
         :end-before: # tile-adjacent_discontinuity-pair-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/adjacent_discontinuity.cu
         :language: cpp
         :start-after: // tile-adjacent_discontinuity-pair-begin
         :end-before: // tile-adjacent_discontinuity-pair-end
         :dedent: 2

``heads`` and ``tails`` hold what the two single calls return.

Number the runs
---------------

The running sum of the head flags numbers the runs of a tile from 1. The
eight values above give ``1, 1, 2, 2, 2, 3, 4, 4``. To see the two calls and
the numbers in the explorer, choose ``discontinuity_flag_heads`` and set
"Number the runs" to Yes. The :ref:`Calls <tile-concepts-calls>` section of
the Concepts page shows the kernel.

The result
----------

Every call returns a new tile, or two, with the shape of its input. Every
position holds a result, and the input keeps its values. The five functions
take no option: a difference is a subtraction, and a flag compares two
neighbors with ``!=``.

A difference has the element type of its input and is computed in that type.
Unsigned differences wrap around: in a tile of unsigned 8-bit integers,
``3 - 5`` is 254. For signed integers, choose an element type wide enough for
the largest difference.

The flags are a tile of ``int32`` in Python and of ``int`` in C++, whatever
the element type of the input. Floating-point values compare as numbers:
``-0.0`` equals ``0.0``, and a NaN equals no value, another NaN included, so
each NaN is a run of its own.

Shorter tiles
-------------

The flag functions take the tile lengths that a scan takes. With CUDA 13.5
they need :ref:`a worker hint on the kernel <tile-scan-shorter-tile>` for a
tile of fewer than 128 values. This kernel asks for one worker warp and
flags a tile of 32 readings:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/adjacent_discontinuity.py
         :language: python
         :start-after: # tile-adjacent_discontinuity-small-begin
         :end-before: # tile-adjacent_discontinuity-small-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/adjacent_discontinuity.cu
         :language: cpp
         :start-after: // tile-adjacent_discontinuity-small-begin
         :end-before: // tile-adjacent_discontinuity-small-end
         :force:

The two differences take a tile of 32 or 64 values with or without a hint.

Several tiles
-------------

A call sees one tile and nothing of its neighbors. The two complete programs
launch two blocks on 512 readings. The first tile ends with a 10, and the
second begins ``10, 10, 12, 12``. Position 0 of the second tile still begins
a run and holds its own reading in the left difference, so the differences
of that tile begin ``10, 0, 2, 0``. Choose two tiles in the explorer to see
the same on eight values.

A partly filled tile
--------------------

The last tile of an array can be partly filled
(:ref:`Python <tile-python-partial-tile>`,
:ref:`C++ <tile-cpp-partial-tile>`). None of the five functions takes the
number of positions that hold data, so the padding takes part like any
value. It comes after the data, so it changes no head flag and no left
difference at a position that holds data. The tail flag and the right
difference at the last of those positions use the first padding value.

Python and C++
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Python
     - C++
   * - The element type of the flags
     - ``int32``
     - ``int``
   * - Both sets of flags
     - A tuple: ``heads, tails = ...``
     - A structured binding: ``auto [heads, tails] = ...``
   * - The optional last argument
     - ``methods``, which takes no option here
     - An empty policy, ``adjacent_difference_policy<>{}`` or
       ``discontinuity_policy<>{}``

Every argument and rule is in the API reference:
:ref:`Adjacent difference and discontinuity in Python <tile-python-adjacent-discontinuity>`
and
:ref:`Adjacent difference and discontinuity in C++ <tile-cpp-adjacent-discontinuity>`.
