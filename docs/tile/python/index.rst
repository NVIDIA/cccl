.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _tile-python-guide:

Tile for Python
===============

``cuda.coop.tile`` is called inside a kernel written with cuTile. This
program turns the counts in two tiles into starting offsets and checks every
one:

.. literalinclude:: ../../../python/cuda_coop_tile/examples/block_scan.py
   :language: python
   :start-at: import cuda.tile as ct

After :doc:`installation`, download :download:`block_scan.py
<../../../python/cuda_coop_tile/examples/block_scan.py>` and run it with
PyTorch on a GPU:

.. code-block:: console

   $ python block_scan.py
   [[0, 0, 1, 3], [0, 256, 513, 771]]

It prints the first four offsets of each tile.

The kernel
----------

* ``@ct.kernel`` marks a function that cuTile compiles for the GPU when it is
  launched.
* ``ct.bid(0)`` is the index of the block that is running, 0 or 1 here.
* ``ct.load`` reads one tile of ``counts``. ``index`` is the tile coordinate,
  so block 1 reads elements 256 to 511, and ``shape`` is the length of a tile.
* ``coop.exclusive_sum`` returns a new tile of the same shape and element
  type. Each position holds the sum of the values before it in this tile.
* ``ct.store`` writes that tile to ``offsets`` at the same tile coordinate.

The launch
----------

* ``counts`` and ``offsets`` are PyTorch tensors on the GPU, and the stream is
  PyTorch's current one.
* ``ct.launch`` takes the stream, a grid, the kernel and its arguments. The
  grid ``(2, 1, 1)`` starts two blocks, one for each tile.
* The first tile's counts begin ``0, 1, 2, 3`` and its offsets begin
  ``0, 0, 1, 3``. The second tile's counts begin ``256, 257, 258, 259``, and
  its offsets start again from zero: ``0, 256, 513, 771``.

A longer array takes one block for each tile of 256. Skip the launch for an
empty array. :ref:`Tiles <tile-concepts-tiles>` on the Concepts page draws
this program.

.. _tile-python-partial-tile:

A partly filled last tile
-------------------------

An array of 456 counts fills one tile of 256 and 200 positions of a second.
The kernel changes in one place, the load:

.. literalinclude:: ../../../python/cuda_coop_tile/examples/partial_tile.py
   :language: python
   :start-at: @ct.kernel
   :end-at: ct.store(offsets

* ``padding_mode=ct.PaddingMode.ZERO`` fills the positions past the end of
  ``counts`` with zeros, which leave a sum as it is.
* ``ct.store`` writes the 200 positions that lie inside ``offsets`` and
  nothing past its end.
* The launch takes two blocks. The partly filled tile needs one too.

:download:`partial_tile.py <../../../python/cuda_coop_tile/examples/partial_tile.py>`
runs this kernel, checks both tiles and prints the number of blocks and the
first six offsets of the last tile: ``2 [0, 1, 3, 6, 10, 10]``.

For another primitive, choose padding that leaves its result right.
``ct.PaddingMode`` also has ``NEG_ZERO``, ``NAN``, ``POS_INF`` and
``NEG_INF``. TopK takes ``valid_items``, the number of positions that hold
data, and merge sort takes it together with ``oob_default``, the key for the
other positions.

Two calls in one kernel
-----------------------

The result of a primitive is a tile, so it can be the input of the next one.
This kernel numbers the runs of equal values in a tile:

.. literalinclude:: ../../../python/cuda_coop_tile/examples/run_ids.py
   :language: python
   :start-at: @ct.kernel
   :end-at: ct.store(ids

``heads`` holds a 1 where a run begins, and the running sum of those flags
numbers the runs. Labels ``7, 7, 7, 7, 8, 8`` give ``1, 1, 1, 1, 2, 2``.
:download:`run_ids.py <../../../python/cuda_coop_tile/examples/run_ids.py>`
numbers 256 labels in runs of four, checks all 64 runs and prints the first
six ids and the last: ``[1, 1, 1, 1, 2, 2] 64``.
:ref:`Calls <tile-concepts-calls>` on the Concepts page draws the runs.

Checking a result
-----------------

Each program computes the same result with PyTorch and compares the two, as
``block_scan.py`` does with ``cumsum``. Integer results match exactly. A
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
