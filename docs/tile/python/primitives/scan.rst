.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

Scan and prefix sums
====================

.. py:currentmodule:: cuda.coop.tile

Scan computes a prefix at each position. An exclusive prefix omits the current
input; an inclusive prefix includes it. For ``[2, 1, 3, 2]``, addition produces
``[0, 2, 3, 6]`` exclusively and ``[2, 3, 6, 8]`` inclusively.

.. figure:: /tile/visualizations/scan.svg
   :alt: Exclusive and inclusive prefixes with seed values and different operations.

   The inclusive sum includes the value under the current position. The
   exclusive sum stops one position earlier.

Interface and examples
----------------------

The :ref:`Scan section of the API reference <tile-python-scan>` documents
``exclusive_sum``, ``inclusive_sum``, ``scan``, ``exclusive_scan`` and
``inclusive_scan`` with their parameters.

.. rubric:: Example: exclusive offsets

This complete Python example scans 256 integer counts. Each output gives the
starting offset of that count in a packed sequence.

.. code-block:: python

   import torch
   import cuda.tile as ct
   import cuda.coop.tile as coop

   @ct.kernel(num_worker_warps=4)
   def offsets_kernel(counts, offsets):
       values = ct.load(counts, (ct.bid(0),), shape=(256,))
       result = coop.exclusive_sum(values)
       ct.store(offsets, (ct.bid(0),), result)

   counts = torch.arange(256, device="cuda", dtype=torch.int32) % 5
   offsets = torch.empty_like(counts)
   ct.launch(torch.cuda.current_stream(), (1, 1, 1), offsets_kernel, (counts, offsets))
   expected = counts.cumsum(0, dtype=torch.int32) - counts
   assert torch.equal(offsets, expected)

Behavior
--------

With a prefix of 10, the exclusive example becomes ``[10, 12, 13, 16]`` and the
inclusive example becomes ``[12, 13, 16, 18]``. For multiplication, use an
exclusive seed of 1 to obtain the usual product prefix. Choose seeds in the
input dtype; the provider does not widen accumulation.
