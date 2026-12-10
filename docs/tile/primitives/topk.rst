.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-topk:

TopK
====

TopK selects the ``k`` largest or the ``k`` smallest keys of a tile. It can
carry a value with each key, such as the key's id. The three largest of
``[5, 2, 8, 1, 9, 3, 7, 4]`` are 9, 8 and 7.

.. coop-visualization:: tile-topk

   .. only:: html

      .. figure:: topk.svg
         :alt: The keys 5, 2, 8, 1, 9, 3, 7, 4 have the values 10 to 80. The
               three largest keys, 9, 7 and 8, fill the first three positions
               of the result, and their values, 50, 70 and 30, fill the same
               positions of a second result. The other five positions of
               both are undefined.
         :width: 100%

         The three largest keys of a tile, each with its value.

   ``result, result_values = coop.topk_max_pairs(keys, values, k=3)`` in
   Python, or
   ``auto [result, result_values] = coop::topk_max_pairs(keys, values, 3);``
   in C++, on eight keys. A ``?`` is an undefined position:

   .. code-block:: text

      position         0   1   2   3   4   5   6   7
      keys             5   2   8   1   9   3   7   4
      values          10  20  30  40  50  60  70  80
      result           9   7   8   ?   ?   ?   ?   ?
      result_values   50  70  30   ?   ?   ?   ?   ?

Keep the best scores
--------------------

This kernel keeps the 16 largest of 256 scores, each with its id:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/topk.py
         :language: python
         :start-after: # tile-topk-kernel-begin
         :end-before: # tile-topk-kernel-end

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/topk.cu
         :language: cpp
         :start-after: // tile-topk-kernel-begin
         :end-before: // tile-topk-kernel-end
         :prepend: #include <cuda/coop/tile.cuh>

The kernel loads a tile of scores and a tile of their ids. ``topk_max_pairs``
returns two tiles of 256. The first 16 positions of one hold the selected
scores, and the same positions of the other hold their ids. ``extract``
takes those 16 positions of each for the stores. When the scores are 0 to
255 in a scattered order, ``best`` receives the scores 240 to 255 in some
order, then the id of each.

:download:`topk.py <../../../python/cuda_coop_tile/examples/topk.py>` and
:download:`topk.cu <../../../tile/cpp/examples/primitives/topk.cu>`
are the complete programs, and :doc:`Examples </tile/examples>` shows how to
build and run them. Each runs the kernels on this page and checks their
results.

Other selections
----------------

These two calls select from the same tile. ``count`` is an integer the
kernel receives as an argument:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/topk.py
         :language: python
         :start-after: # tile-topk-calls-begin
         :end-before: # tile-topk-calls-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/topk.cu
         :language: cpp
         :start-after: // tile-topk-calls-begin
         :end-before: // tile-topk-calls-end
         :dedent: 2

* ``smallest`` holds the 16 smallest keys in its first 16 positions.
* ``largest_of_first`` holds the ``count`` largest of the first 193 keys.
  One compiled kernel selects a different number of keys at each launch.

``count`` can be anything from 0 to 256, the length of the tile. A value
outside that range stops the kernel. The program sees
``unspecified launch failure`` when it next waits for the kernel, and every
later launch in the same process fails too. Check a count on the host before
the launch.

The result
----------

A TopK returns a new tile for each tile it takes, with the same shape and
element type, and its inputs keep their values. Only the first
``min(k, valid_items)`` positions of a result are defined. The explorer draws
the others as ``?``.

The selected keys come in no particular order, and the order changes with
the kernel's thread count. When two equal keys compete for the last place,
either may be selected. Each selected key comes with its own value.

Sort the selection
------------------

To get the selected keys in order, sort them. A merge sort takes the number
of positions that hold keys and a key to put in the others:

.. tab-set::
   :sync-group: lang

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../python/cuda_coop_tile/examples/topk.py
         :language: python
         :start-after: # tile-topk-sorted-begin
         :end-before: # tile-topk-sorted-end
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. literalinclude:: ../../../tile/cpp/examples/primitives/topk.cu
         :language: cpp
         :start-after: // tile-topk-sorted-begin
         :end-before: // tile-topk-sorted-end
         :dedent: 2

The sort reads positions 16 to 255 of ``top`` as -1, which is smaller than
every score, and sorts from the largest down. ``ordered`` then begins
``255, 254, 253``. The rule for choosing that key is in the merge sort
reference: :func:`~cuda.coop.tile.merge_sort_keys` in Python and
:cpp:func:`~cuda::coop::tile::merge_sort_keys` in C++.

Shorter tiles
-------------

With CUDA 13.5 a tile of 64 keys needs
:ref:`a worker hint on the kernel <tile-scan-shorter-tile>`, as a scan does.
A tile of 32 keys accepts any worker count with the warp bitonic TopK
headers. With older CUB headers, use one worker warp.
The lengths a TopK takes are under ``keys`` in the
:ref:`Python reference <tile-python-topk>` and the
:ref:`C++ reference <tile-cpp-topk>`.

Several tiles
-------------

A TopK covers one tile. To select the ``k`` best of an array of several
tiles, store the ``k`` best of each tile, then select ``k`` from the stored
keys in a second kernel. The
:ref:`matrix product and TopK example <tile-python-mma-topk>` does this for
each row of the product.

Python and C++
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Python
     - C++
   * - ``k`` and ``valid_items``
     - Keywords. Each is a Python integer, an integer the kernel receives,
       or a tile of rank zero
     - ``int`` arguments after the tiles: ``topk_max_keys(keys, k,
       valid_items)``
   * - A count out of range, written in the source
     - Rejected when the kernel is compiled
     - Compiles, and stops the kernel when it runs
   * - Two results
     - A tuple: ``top_keys, top_values = ...``
     - A structured binding: ``auto [top_keys, top_values] = ...``
   * - Comparing some of the bits of each key
     - ``begin_bit`` and ``end_bit``, together or one alone
     - ``begin_bit`` and ``end_bit`` together, after the counts

Every argument and rule is in the API reference:
:ref:`TopK in Python <tile-python-topk>` and
:ref:`TopK in C++ <tile-cpp-topk>`.
