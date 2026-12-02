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
empty array. The :doc:`programming model </tile/programming_model>` covers an
array whose last tile is partly filled.

:ref:`Tiles <tile-concepts-tiles>` on the Concepts page draws this program.
From here, the :doc:`programming guide <programming>` picks a primitive for
the result you need, the :doc:`API reference <api>` documents every function,
and :doc:`Composing Tile operations <advanced>` covers worker hints and
algorithms.

.. toctree::
   :hidden:

   programming
   installation
   api
   advanced
