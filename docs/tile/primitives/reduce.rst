.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-reduce:

Reduce
======

A reduction combines the values of a tile into one result: their sum, their
product, the smallest or the largest. On a matrix it can also give one result
for each row or each column. The sum of ``[2, 1, 3, 2]`` is 8, and its
smallest value is 1.

.. coop-visualization:: tile-reduce

   .. only:: html

      .. figure:: reduce.svg
         :alt: Eight values, 2, 1, 3, 2, 4, 1, 2, 3, sum to 18. The same
               values as a matrix of two rows have row sums 8 and 10 and
               column sums 6, 2, 5 and 5.
         :width: 100%

         The sum of a tile, and the sums of a matrix along each axis.

   ``result = coop.sum(values)`` in Python, or
   ``auto result = coop::sum<0>(values);`` in C++, on eight values:

   .. code-block:: text

      position   0   1   2   3   4   5   6   7
      values     2   1   3   2   4   1   2   3
      result    18

Subtract the smallest value
---------------------------

This kernel shifts every tile of 256 values so that its smallest value
becomes zero:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/reduce.py
         :language: python
         :start-after: # tile-reduce-kernel-begin
         :end-before: # tile-reduce-kernel-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/reduce.cu
         :language: cpp
         :start-after: // tile-reduce-kernel-begin
         :end-before: // tile-reduce-kernel-end
         :prepend: #include <cuda/coop/tile.cuh>

Each block loads the tile at its own coordinate, reduces it to its smallest
value and subtracts that value at every position. In Python ``minimum`` is
one value. In C++ ``coop::reduce(values, cuda::minimum<>{})`` returns a tile
of 256 with the minimum at every position. When ``source`` counts up from
-19, the result begins ``0, 1, 2, 3``. A reduction covers one tile, so each
tile is shifted by its own minimum.

:download:`reduce.py <../../../python/cuda_coop_tile/examples/reduce.py>` and
:download:`reduce.cu <../../../tile/cpp/examples/primitives/reduce.cu>`
are the complete programs, and :doc:`Examples </tile/examples>` shows how to
build and run them. Each runs the kernels on this page and checks their
results.

Sums, rows and repeated results
-------------------------------

These four calls reduce a tile of 256 values and an 8 by 128 matrix:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/reduce.py
         :language: python
         :start-after: # tile-reduce-calls-begin
         :end-before: # tile-reduce-calls-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/reduce.cu
         :language: cpp
         :start-after: // tile-reduce-calls-begin
         :end-before: // tile-reduce-calls-end
         :dedent: 2

* ``total`` is the sum of the tile, one value.
* ``repeated`` holds that sum at all 256 positions.
* ``row_sums`` holds eight sums, one for each row of the matrix.
* ``row_minimum`` holds the smallest value of each row in a shape that lines
  up with the rows, so ``matrix - row_minimum`` subtracts each row's minimum
  from that row.

The two row reductions pass the raking algorithm, one of the three that
:doc:`Composing primitives </tile/composition>` lists. The
:ref:`C++ calls need it with CUDA 13.5 <tile-multirow-reduction-workaround>`,
and the Python calls pass it so that the two programs make the same calls.
In the complete programs, Python loads ``matrix`` as a tile of shape
``(8, 128)``, and C++ loads 1024 values and gives them that shape with
``ct::reshape``.

The result
----------

A reduction returns a new tile, and the input keeps its values. Every
position of the result is defined. The result is computed in the element
type of the input, so a tile of ``uint8`` values gives a ``uint8`` sum.
Choose an element type wide enough for the largest result. The one exception
is a Python sum of a ``bool`` tile, which counts the true values as
``int32``.

The shape of the result is where the two languages differ. Python drops each
axis it combines, unless ``keepdims=True`` keeps it with extent one. A C++
call that names an axis keeps it with extent one:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Reduction
     - Python
     - C++
   * - A tile of 256 values
     - ``coop.sum(values)`` has shape ``()``
     - ``coop::sum<0>(values)`` has ``ct::shape<1>``
   * - The same, repeated at every position
     - ``coop.sum(values, broadcast=True)`` has shape ``(256,)``
     - ``coop::sum(values)`` has ``ct::shape<256>``
   * - Each row of an 8 by 128 matrix
     - ``coop.sum(matrix, axis=1)`` has shape ``(8,)``, and ``(8, 1)`` with
       ``keepdims=True``
     - ``coop::sum<1>(matrix, raking)`` has ``ct::shape<8, 1>``
   * - Each column
     - ``coop.sum(matrix, axis=0)`` has shape ``(128,)``, and ``(1, 128)``
       with ``keepdims=True``
     - ``coop::sum<0>(matrix)`` has ``ct::shape<1, 128>``
   * - The whole matrix
     - ``coop.sum(matrix)`` has shape ``()``
     - ``coop::sum<0>(coop::sum<1>(matrix, raking))`` has
       ``ct::shape<1, 1>``

In the C++ column ``raking`` is the policy object of the calls above.

A result with an extent of one combines with the tile it came from, which is
how ``matrix - row_minimum`` works in both languages.

Shorter tiles
-------------

A reduction's tile can be shorter than the kernel's thread count. With CUDA
13.5 a scan of 32 values needs a
:ref:`worker hint <tile-scan-shorter-tile>`, and a reduction of 32 values
needs none.

Reductions in cuTile and ``cuda::tiles``
----------------------------------------

cuTile in Python and ``cuda::tiles`` in C++ have reductions of their own.
This line does the shift of the first kernel with their minimum:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/reduce.py
         :language: python
         :start-after: # tile-reduce-native-begin
         :end-before: # tile-reduce-native-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/reduce.cu
         :language: cpp
         :start-after: // tile-reduce-native-begin
         :end-before: // tile-reduce-native-end
         :dedent: 2

Both kinds return tiles, and a kernel can use them together. The ``coop``
reductions add the repeated result and a choice of CUB algorithm. Those of
cuTile and ``cuda::tiles`` add rounding and NaN options. On a floating-point
tile the two can differ in the last bits of a sum. When either one fits, time
the whole kernel with each.

.. _tile-multirow-reduction-workaround:

Row reductions in C++ with CUDA 13.5
------------------------------------

With CUDA 13.5.37 on a GPU of compute capability 12.0, a C++ row reduction
with the default algorithm can write out of bounds. Compute Sanitizer reports
the write, and the results were correct in every run. Pass the ``raking``
policy to a call that reduces the rows of a matrix, as the example above
does. The
:ref:`C++ reference <tile-cpp-reduce>` lists the shapes where this was seen.
From Python, Compute Sanitizer reported nothing for row reductions of an 8
by 128 matrix with the default algorithm.

Python and C++
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Python
     - C++
   * - The operation
     - A name: ``binary_op="min"``
     - A function object: ``cuda::minimum<>{}``
   * - What is combined
     - ``axis``: the whole tile by default, one axis or several
     - One axis as a template argument, as in ``sum<1>``, or the whole of a
       one-dimensional tile
   * - A repeated result
     - ``broadcast=True``, for any axis
     - ``sum(values)`` and ``reduce(values, operation)``, for a
       one-dimensional tile. For a matrix, ``ct::broadcast`` repeats a
       result across it
   * - A tile of ``bool``
     - ``sum`` counts the true values as ``int32``
     - Rejected
   * - The algorithm
     - ``algorithm="raking"``
     - ``coop::reduce_policy<coop::reduce_algorithm::raking>{}`` as the last
       argument

Every argument and rule is in the API reference:
:ref:`Reduce in Python <tile-python-reduce>` and
:ref:`Reduce in C++ <tile-cpp-reduce>`.
