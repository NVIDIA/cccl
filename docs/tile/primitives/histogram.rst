.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-histogram:

Histogram
=========

A histogram counts how many samples of a tile hold each value. A tile that
begins ``4, 1, 4, 0, 1, 4`` and holds 2 in its other 250 positions has one 0,
two 1s, 250 2s, no 3 and three 4s, so its counts begin ``1, 2, 250, 0, 3``.

.. coop-visualization:: tile-histogram

   .. only:: html

      .. figure:: histogram.svg
         :alt: A row named samples holds 4, 1, 4, 0, 1, 4 at positions 0 to
               5 and 2 at positions 254 and 255. A row named counts holds
               1, 2, 250, 0, 3, 0 for bins 0 to 5 and 0 for bins 254 and
               255. Positions 6 to 253 of both rows are not drawn.
         :width: 100%

         A tile of 256 samples and its 256 counts.

   ``counts = coop.histogram(samples, bins=256)`` in Python, or
   ``auto counts = coop::histogram<256>(samples);`` in C++, on a tile of 256
   samples. Positions 6 to 253 are not drawn. Each of those samples is 2,
   and each of those counts is 0:

   .. code-block:: text

      position   0   1     2   3   4   5   ...   254   255
      samples    4   1     4   0   1   4   ...     2     2
      counts     1   2   250   0   3   0   ...     0     0

Count the characters of a text
------------------------------

This kernel counts how often each character occurs in every tile of 256
characters:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/histogram.py
         :language: python
         :start-after: # tile-histogram-kernel-begin
         :end-before: # tile-histogram-kernel-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/histogram.cu
         :language: cpp
         :start-after: // tile-histogram-kernel-begin
         :end-before: // tile-histogram-kernel-end
         :prepend: #include <cuda/coop/tile.cuh>

Each block loads its tile of characters, which are unsigned bytes.
``histogram`` returns a tile of 128 counts, one for each character code
below 128. The store puts them at the block's own coordinate of
``counts_out``, which holds 128 counts for each tile of the text. When the
text repeats ``the quick brown fox jumps over the lazy dog`` with a space
after each copy, the letter
``e`` occurs 18 times in the first tile and 16 times in the second.

:download:`histogram.py <../../../python/cuda_coop_tile/examples/histogram.py>`
and
:download:`histogram.cu <../../../tile/cpp/examples/primitives/histogram.cu>`
are the complete programs, and :doc:`Examples </tile/examples>` shows how to
build and run them. Each runs the kernels on this page and checks their
results.

The result
----------

A histogram returns a new tile with one position for each bin, whatever the
length of its input. The kernel above turns 256 samples into 128 counts.
Position ``b`` holds the number of samples equal to ``b``, as a 32-bit
integer. Every position is defined, and a value that no sample holds has a
count of 0. The input keeps its values.

Every sample is an unsigned byte and must be less than the number of bins.
With 256 bins every byte has a bin. With 32, 64 or 128 bins a sample can be
too large for any bin. Nothing checks the samples, and a kernel that counts
such a sample has undefined behavior.

Other counts
------------

These three lines count the first two tiles of the text, ``first`` and
``second``:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/histogram.py
         :language: python
         :start-after: # tile-histogram-calls-begin
         :end-before: # tile-histogram-calls-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/histogram.cu
         :language: cpp
         :start-after: // tile-histogram-calls-begin
         :end-before: // tile-histogram-calls-end
         :dedent: 2

* ``every_byte`` has 256 counts, one for each value a byte can hold.
* ``same_counts`` equals ``every_byte``. ``histogram_256`` is ``histogram``
  with 256 bins.
* ``total`` counts both tiles. Each call starts from zero and counts one
  tile, so the kernel adds the two results. In the sum,
  ``e`` has a count of 34.

A partly filled tile
--------------------

A histogram counts every position of the tile it is given, and no argument
leaves positions out. When the last tile of an array is partly filled, load
it with zeros in the positions past the end of the array:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/histogram.py
         :language: python
         :start-after: # tile-histogram-padded-begin
         :end-before: # tile-histogram-padded-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/histogram.cu
         :language: cpp
         :start-after: // tile-histogram-padded-begin
         :end-before: // tile-histogram-padded-end
         :dedent: 2

Each padded position adds one to bin 0, and the other bins count the array.
When the array holds 456 characters, the second tile holds 200 of them
and 56 zeros. The text has no character with the code 0, so bin 0 of that
tile is 56.

.. _tile-histogram-fewer:

Fewer bins and shorter tiles
----------------------------

With CUDA 13.5 a histogram of 32 or 64 bins, or of a tile of fewer than 128
samples, needs a worker hint on the kernel, as
:ref:`a scan of a shorter tile <tile-scan-shorter-tile>` does. This kernel
carries a hint of 1, which gives it 32 threads, and counts 32 samples in 32
bins:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/histogram.py
         :language: python
         :start-after: # tile-histogram-small-begin
         :end-before: # tile-histogram-small-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/histogram.cu
         :language: cpp
         :start-after: // tile-histogram-small-begin
         :end-before: // tile-histogram-small-end
         :force:

When sample ``i`` is ``i * i % 32``, the counts begin ``4, 4, 0, 0, 8``.
The hint belongs to the kernel, so every other call in the kernel runs with
it too. The bins and tile lengths that go with each hint are in the
:ref:`Python reference <tile-python-histogram>` and the
:ref:`C++ reference <tile-cpp-histogram>`.

Python and C++
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Python
     - C++
   * - The number of bins
     - A keyword: ``bins=128``. A Python integer, fixed when the kernel is
       compiled. 256 when left out
     - A template argument: ``histogram<128>``. 256 when left out
   * - Samples and counts
     - ``uint8`` and ``int32``
     - ``unsigned char`` and ``int``
   * - Zeros for a partly filled tile
     - ``padding_mode`` set to ``ct.PaddingMode.ZERO`` in ``ct.load``.
       Without it the padded positions hold undetermined values
     - ``load_masked`` in place of ``load``

Every argument and rule is in the API reference:
:ref:`Histogram in Python <tile-python-histogram>` and
:ref:`Histogram in C++ <tile-cpp-histogram>`.
