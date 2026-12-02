.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-run-length-decode:

Run-length decode
=================

Run-length decode expands runs, each a value and the number of times it
repeats, and returns a window of the sequence they stand for. The values
``[7, 4, 9]`` with the lengths ``[3, 1, 2]`` stand for ``7, 7, 7, 4, 9, 9``.

.. coop-visualization:: tile-run-length-decode

   .. only:: html

      .. figure:: run_length_decode.svg
         :alt: The tile run_values holds 7, 4 and 9, and the tile run_lengths
               holds 3, 1 and 2. The other 125 positions of both hold 0. The
               runs stand for the sequence 7, 7, 7, 4, 9, 9. A result of 256
               positions starts at the third item of the sequence. Its first
               four positions hold 7, 4, 9 and 9, and the other 252 hold 0.
         :width: 100%

         A window of 256 values that starts at the third item of a sequence.

   ``values = coop.run_length_decode(run_values, run_lengths,
   decoded_items=256, decoded_window_offset=2)`` in Python, or
   ``auto values = coop::run_length_decode<256>(run_values, run_lengths, 2);``
   in C++, on two tiles of 128 runs. ``sequence`` is what the runs stand for.
   The last column is position 127 of the run tiles and position 255 of
   ``values``:

   .. code-block:: text

      position      0   1   2   3   4   5   ...   127
      run_values    7   4   9   0   0   0   ...     0
      run_lengths   3   1   2   0   0   0   ...     0
      sequence      7   7   7   4   9   9
      values        7   4   9   9   0   0   ...     0

Decode in windows
-----------------

This kernel decodes 128 runs into an array, 256 values in each block:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/run_length_decode.py
         :language: python
         :start-after: # tile-run_length_decode-kernel-begin
         :end-before: # tile-run_length_decode-kernel-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/run_length_decode.cu
         :language: cpp
         :start-after: // tile-run_length_decode-kernel-begin
         :end-before: // tile-run_length_decode-kernel-end
         :prepend: #include <cuda/coop/tile.cuh>

Every block loads the same two tiles: the value of each run and its length.
The call names the length of its result, ``decoded_items=256`` in Python and
``<256>`` in C++. ``decoded_window_offset``, the third argument in C++, is
the item of the sequence that position 0 of the result holds, counted from
0. The kernel passes ``window * 256``, so block 0 decodes items 0 to 255 and
block 1 the next 256. Each block stores its result at its own tile
coordinate. Nothing carries over from one block to the next.

In the complete programs run ``i`` holds the value ``i + 1``. The lengths of
the first 120 runs count from 1 to 9 over and over, and the last 8 runs have
length 0, so the runs stand for 591 values that begin ``1, 2, 2, 3, 3, 3``.
Three blocks decode 768 positions: the 591 values, then 177 zeros.

:download:`run_length_decode.py <../../../python/cuda_coop_tile/examples/run_length_decode.py>`
and
:download:`run_length_decode.cu <../../../tile/cpp/examples/primitives/run_length_decode.cu>`
are the complete programs, and :doc:`Examples </tile/examples>` shows how to
build and run them. Each runs the kernels on this page and checks their
results.

Other calls
-----------

These two calls decode the same runs. ``start`` is an integer the kernel
receives as an argument:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/run_length_decode.py
         :language: python
         :start-after: # tile-run_length_decode-calls-begin
         :end-before: # tile-run_length_decode-calls-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/run_length_decode.cu
         :language: cpp
         :start-after: // tile-run_length_decode-calls-begin
         :end-before: // tile-run_length_decode-calls-end
         :dedent: 2

* ``first`` holds items 0 to 255 of the sequence. A call without
  ``decoded_window_offset`` starts at the first item.
* ``tail`` holds the items from ``start`` on, and ``offsets`` holds the place
  of each in its run, counted from 0. One compiled kernel decodes a different
  window at each launch.

With a ``start`` of 500, 91 of the 591 values are left. They fill positions
0 to 90 of ``tail``, and the other 165 positions hold 0. ``offsets`` begins
``2, 0, 1, 2, 3, 0``: item 500 is the third value of its run, and a run of
four values follows.

The result
----------

A result has the length that its call names, which is fixed when the kernel
is compiled. The run tiles can be shorter or longer than the result, and so
can the sequence. Position ``p`` holds item ``decoded_window_offset + p``. A
position past the last item holds 0, so a window that starts after the last
item holds only zeros.

``run_length_decode_with_offsets`` returns a second tile of the same length
with the element type of ``run_lengths``. It holds the offset of each item,
counted from the first item of the item's run, also when the window starts
inside that run. Two neighboring runs with the same value stay two runs, and
the offsets start again at the second. A position past the last item holds
the largest value of the element type, 4294967295 for 32-bit lengths. No
item has that offset, so the offsets show where the items end. The values do
not always show it, because a run can hold the value 0.

Every position of a result is defined, and the run tiles keep their values.

The runs
--------

Every position of the run tiles is a run. A run of length 0 adds nothing to
the sequence, so a tile with fewer runs than positions ends with runs of
length 0.

A call relies on two rules, and nothing checks them. Runs of length 0 come
after every other run, and the lengths add up to a number that fits their
element type. With runs that break either rule the kernel still runs and
reports nothing, and its result can hold wrong values.

Shorter tiles
-------------

With CUDA 13.5, a call whose run tiles or result have fewer than 128
positions needs :ref:`a worker hint on the kernel <tile-scan-shorter-tile>`,
as a short tile does in a scan. This kernel carries a hint of 1 and decodes
32 runs into 64 values:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/run_length_decode.py
         :language: python
         :start-after: # tile-run_length_decode-small-begin
         :end-before: # tile-run_length_decode-small-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/run_length_decode.cu
         :language: cpp
         :start-after: // tile-run_length_decode-small-begin
         :end-before: // tile-run_length_decode-small-end
         :force:

Python and C++
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Python
     - C++
   * - The length of the result
     - The keyword ``decoded_items``, a Python integer
     - The template argument: ``run_length_decode<256>(...)``
   * - ``decoded_window_offset``
     - A keyword. A Python integer, an integer the kernel computes or
       receives, or a tile of one integer
     - The third argument. An integer, or a tile of shape one with the
       element type of ``run_lengths``
   * - A ``decoded_window_offset`` of -1, written in the source
     - Rejected when the kernel is compiled
     - Compiles, and becomes the largest value of the element type of
       ``run_lengths``
   * - The element type of ``run_lengths``
     - ``uint32`` or ``uint64``
     - ``unsigned int``, ``unsigned long`` or ``unsigned long long``
   * - Two results
     - A tuple: ``values, offsets = ...``
     - A structured binding: ``auto [values, offsets] = ...``

Every argument and rule is in the API reference:
:ref:`Run-length decode in Python <tile-python-run-length-decode>` and
:ref:`Run-length decode in C++ <tile-cpp-run-length-decode>`.
