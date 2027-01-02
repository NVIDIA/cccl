.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _coop-programming-concepts:
.. _coop-api-namespaces:
.. _kernel-api:

Programming concepts
====================

A primitive runs inside a kernel and takes a thread group. Four ideas
cover these calls: the single-phase call, the thread group, each thread's
data, and the shared memory that some primitives need for scratch. This page introduces each with an example. The
:doc:`API reference <api>` has the complete rules.

.. _coop-concepts-single-phase:

Single-phase calls
------------------

A primitive is called in one step, inside the kernel:

.. literalinclude:: ../../../python/cuda_coop_cutlass/examples/prefix_sum.py
   :language: python
   :start-after: docs: start cutlass-prefix-sum
   :end-before: docs: end cutlass-prefix-sum

CUB's C++ classes take two steps. The same kernel first specializes a class
for each primitive, repeating the element type, the block size and the items
per thread, and declares the scratch the scan needs. Then it calls them:

.. code-block:: cpp

   __global__ void prefix_sum(const int* source, int* destination)
   {
     using BlockLoad  = cub::BlockLoad<int, 128, 4>;
     using BlockScan  = cub::BlockScan<int, 128>;
     using BlockStore = cub::BlockStore<int, 128, 4>;
     __shared__ typename BlockScan::TempStorage temp_storage;

     int values[4];
     BlockLoad().Load(source, values);
     BlockScan(temp_storage).InclusiveSum(values, values);
     BlockStore().Store(destination, values);
   }

In the Python kernel, each of those facts has one source:

* The block size, 128, comes from ``kernel.launch(grid=1, block=128)``.
* The element type comes from the pointer the host passes as ``source``. The
  :ref:`first program <coop-cutlass-load-store>` makes it with
  ``make_ptr(cutlass.Int32, ...)``.
* The four items per thread come from ``items_per_thread``.
* The scratch comes from the compiler.

:ref:`The top of the API reference <cuda_coop-module>` describes how every
primitive is called.

.. _coop-concepts-groups:
.. _groups-and-thread-data:

Thread groups
-------------

The first argument of a primitive names the threads that make the call
together. Here one ``sum`` works on a block, on each warp, and on each group
of eight lanes. A lane is one thread of a warp.

.. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_concepts_documentation.py
   :language: python
   :start-after: # cutlass-concept-groups-begin
   :end-before: # cutlass-concept-groups-end

.. figure:: visualizations/concept-thread-groups.svg
   :alt: Five boxes from grid to thread, each named by its this_ function,
         with block, warp and thread highlighted for sums. The three rows
         show 128 threads as one block, four warps or sixteen groups of
         eight lanes. A dot marks the thread that holds each group sum.
   :width: 100%

   The kernel above uses three ways to group 128 threads. A sum over
   ``this_thread()`` returns one result per calling thread.

A thread's rank is its position in its group. ``rank`` returns it,
``count`` returns the size of the group, and ``sync`` is the group's
barrier. :ref:`Thread groups <coop-thread-groups>` in the API reference
lists the groups each primitive takes.

Assign different work to whole warps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In this example five warps read the same 32 rows of three integers.

.. literalinclude:: ../../../python/cuda_coop_cutlass/examples/warp_dispatch.py
   :language: python
   :start-after: docs: start warp-dispatch
   :end-before: docs: end warp-dispatch

The first warp writes 32 row sums. The second writes 32 squared norms.
The other three write the transpose, one column per warp. Each thread
writes a separate element, so the groups can work without waiting for
one another.

:meth:`~cuda.coop.cutlass.ThreadGroup.group_as` sets the group sizes.
:meth:`~cuda.coop.cutlass.WarpPartition.dispatch` selects the code to
compile. Here both one-warp groups need their own code, so the example
uses ``"group_rank"``. For work that depends only on size, ``"unit_count"``
would compile two copies of the callback instead of three. A larger
number of copies can increase compilation time and kernel size.

.. _coop-concepts-payloads:

ThreadData
----------

A ``ThreadData`` is one thread's payload: a fixed number of items held in
registers. ``load`` returns one in each thread:

.. figure:: visualizations/concept-thread-data.svg
   :alt: An array named source with 512 numbered cells. An arrow leads from
         each run of four cells to a card for one thread, from thread 0 to
         thread 127. Each card holds those four numbers as items 0 to 3.
   :width: 100%

   ``values = coop.load(block, source, items_per_thread=4)`` on a block of
   128 threads.

A block scan or a sort reads a payload and returns a new one, ``reduce`` and
``sum`` return one value, and ``store`` writes a payload to memory. A kernel
can also fill a payload itself. This kernel squares the items it loaded and
sums the squares:

.. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_concepts_documentation.py
   :language: python
   :start-after: # cutlass-concept-thread-data-begin
   :end-before: # cutlass-concept-thread-data-end

The number of items is fixed when the kernel is compiled, so an index is a
Python integer or a ``cutlass.range_constexpr`` variable. :ref:`ThreadData
<coop-thread-data>` in the API reference covers element types, ``from_fn``,
and conversion to and from CuTe register tensors.

.. _coop-concepts-storage:
.. _temporary-storage:

TempStorage
-----------

Some primitives need scratch space in shared memory. Leave ``temp_storage``
out and the compiler provides it, with a barrier after each call. Pass a
``TempStorage`` to choose which calls share bytes. This prefix sum shares one
region among its three calls. Load and Store ask for ``algorithm="transpose"``
because their default algorithm uses no scratch:

.. literalinclude:: ../../../python/cuda_coop_cutlass/tests/runtime/test_concepts_documentation.py
   :language: python
   :start-after: # cutlass-concept-temp-storage-begin
   :end-before: # cutlass-concept-temp-storage-end

.. figure:: visualizations/concept-temp-storage.svg
   :alt: Three rows of bars on one byte axis. With temp_storage left out,
         Load, Scan and Store each have their own region. With a shared
         TempStorage, all three start at offset 0 of one region as large as
         the largest call. With an exclusive TempStorage, they sit end to
         end in one region.
   :width: 100%

   Scratch for the three calls above, to scale, on a block of 128 threads
   with four ``Int32`` items each: 4,784 bytes with ``temp_storage`` left
   out, 2,064 with a shared ``TempStorage``, 4,784 with an exclusive one.
   Sizes vary with the block shape, the element type and the CUB version.

The kernel above is the middle row: one region the size of its largest call.
Its ``auto_sync=True`` adds a barrier after each call. Without it you place
the barriers yourself with ``scratch.sync()``. Without the three
``temp_storage`` arguments the kernel is the top row.
``sharing="exclusive"`` gives the bottom row, where no call reuses another
call's bytes, so no barrier is needed between them.
:ref:`TempStorage <coop-temp-storage>` in the API reference shows each of
these, and covers ``reserve`` and ``release``.

.. _coop-concepts-calling-conventions:

Calling conventions
-------------------

The group and the operands are passed by position, and controls by keyword.
Signatures in the API reference mark the split with ``/`` and ``*``:

.. code-block:: python

   items = coop.load(
       group, source, items_per_thread=items_per_thread, offset=offset
   )
   result = coop.reduce(group, items, binary_op="max")

``items_per_thread`` and ``binary_op`` select code, so they are Python
values, fixed when the kernel is compiled. ``offset`` describes data and can
also be a CuTe value computed while the kernel runs. The call can sit in the
kernel or in a ``@cute.jit`` function that the kernel calls.

Rules every kernel follows
--------------------------

.. _coop-concepts-participation:
.. _load-and-store-semantics:

Participation
^^^^^^^^^^^^^

An individual thread can sum its items inside a branch. For a block or
warp primitive, every group member makes the call. With ``valid_items=45``,
a Load of 64 elements reads the first 45, and every group member calls ``load``.

The count is the same for every thread of the group. For Load and Store it
is in elements of the group's :term:`tile`, from zero to the tile's size.
With ``valid_items``, ``reduce``, ``sum`` and a warp scan take a scalar
from each thread, such as ``values[0]``, and the count is in threads, from
one to the group's size. A Python count outside the range is rejected when
the kernel is compiled. A runtime count outside it traps on the device.

.. _coop-concepts-layouts:
.. _exchange-semantics:
.. _shuffle-semantics:
.. _scan-semantics:

Layouts
^^^^^^^

A payload has a layout, set by the call that made it. In a :term:`blocked`
layout each thread holds neighboring elements of the tile. In a
:term:`striped` layout, neighboring threads hold neighboring elements. The
:ref:`glossary <coop-glossary-layouts>` has a table of both.

A payload keeps no record of its layout. Load and Store with the same
``algorithm`` agree on it, and :doc:`Exchange <visualizations/exchange>`
converts one layout into the other. A
scan reads values in blocked order, so a kernel that loads with
``algorithm="striped"`` converts the payload before it scans.

.. _coop-concepts-results:

Results
^^^^^^^

With ``this_thread()``, each caller holds its own sum. For a block, a warp,
or a group of lanes, ``reduce`` and ``sum`` leave the result in the thread
with rank 0. A scan gives each thread its own part of
the running result. A sort orders one group's tile, so sorting each block of
a grid leaves the array as a whole unsorted. Each entry in the
:doc:`API reference <api>` says where its result is defined.
