.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-scan:

Scan
====

A scan gives each position of a tile the running result of the values before
it. An exclusive scan stops before the position's own value, and an inclusive
scan includes it. Summing ``[2, 1, 3, 2]`` gives ``[0, 2, 3, 6]`` exclusively
and ``[2, 3, 6, 8]`` inclusively.

.. coop-visualization:: tile-scan

   .. only:: html

      .. figure:: scan.svg
         :alt: The values 2, 1, 3, 2 scanned as exclusive and inclusive sums,
               as sums that start from 10, as a product and as a maximum.
         :width: 100%

         Exclusive and inclusive scans of four values.

   ``result = coop.exclusive_sum(values)`` in Python, or
   ``auto result = coop::exclusive_sum(values);`` in C++, on eight values:

   .. code-block:: text

      position   0   1   2   3   4   5   6   7
      values     2   1   3   2   4   1   2   3
      result     0   2   3   6   8  12  13  15

Counts into offsets
-------------------

The exclusive sum of a list of counts says where each item starts in a packed
array. This kernel computes those offsets for every tile of 256 counts:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/scan.py
         :language: python
         :start-after: # tile-scan-kernel-begin
         :end-before: # tile-scan-kernel-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/scan.cu
         :language: cpp
         :start-after: // tile-scan-kernel-begin
         :end-before: // tile-scan-kernel-end
         :prepend: #include <cuda/coop/tile.cuh>

Each block loads the tile at its own coordinate, scans it and stores the
result at the same coordinate. When ``counts`` repeats ``0, 1, 2, 3, 4``, the
offsets begin ``0, 0, 1, 3, 6, 10``. A scan covers one tile, so the offsets
of the next tile start again from zero.

:download:`scan.py <../../../python/cuda_coop_tile/examples/scan.py>` and
:download:`scan.cu <../../../tile/cpp/examples/primitives/scan.cu>`
are the complete programs, and :doc:`Examples </tile/examples>` shows how to
build and run them. Each runs the kernels on this page and checks their
results.

The other scans
---------------

These four calls scan the same tile. ``first_offset`` is an integer the kernel
receives as an argument:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/scan.py
         :language: python
         :start-after: # tile-scan-calls-begin
         :end-before: # tile-scan-calls-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/scan.cu
         :language: cpp
         :start-after: // tile-scan-calls-begin
         :end-before: // tile-scan-calls-end
         :dedent: 2

* ``shifted`` holds the same offsets with ``first_offset`` added to each.
* ``running`` includes each position's own count.
* ``largest`` is the largest count so far.
* ``largest_before`` is the largest count before each position, starting
  from 0.

The result
----------

A scan returns a new tile with the shape and element type of its input. Every
position holds a result, and the input keeps its values. The running result is
computed in the same element type, so a tile of ``uint8`` values gives
``uint8`` sums. Choose an element type wide enough for the largest result.

.. _tile-scan-shorter-tile:

A shorter tile
--------------

With CUDA 13.5 a scan of fewer than 128 values needs a worker hint on the
kernel. This kernel carries a hint of 1, which gives it 32 threads, and scans
a tile of 32 values:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/scan.py
         :language: python
         :start-after: # tile-scan-small-begin
         :end-before: # tile-scan-small-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/scan.cu
         :language: cpp
         :start-after: // tile-scan-small-begin
         :end-before: // tile-scan-small-end
         :force:

The lengths a scan takes are under ``value`` in the
:ref:`Python reference <tile-python-scan>` and ``input`` in the
:ref:`C++ reference <tile-cpp-scan>`.
:doc:`Composing primitives </tile/composition>` covers the hint and the
algorithms.

Python and C++
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Python
     - C++
   * - The operation
     - A name: ``scan_op="max"``
     - A function object: ``cuda::maximum<>{}``
   * - The value to start from
     - A keyword: ``initial_value=0`` or ``prefix_value=first_offset``
     - The argument after the operation, or after the tile in a sum
   * - Inclusive or exclusive, on ``scan``
     - ``mode="inclusive"``
     - ``coop::scan<coop::scan_mode::inclusive>(values)``
   * - The algorithm
     - ``algorithm="warp_scans"``
     - ``coop::scan_policy<coop::scan_algorithm::warp_scans>{}`` as the last
       argument

Every argument and rule is in the API reference:
:ref:`Scan in Python <tile-python-scan>` and
:ref:`Scan in C++ <tile-cpp-scan>`.
