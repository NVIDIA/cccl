.. Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
..
.. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

.. _coop-tensor-memory-topk:

Tensor Core and TopK interop
============================

This example composes native CuTe Tensor Core operations with
``cuda.coop.cutlass`` selection inside one kernel. Each block owns a
128-by-8 FP32 accumulator in tensor memory (TMEM). In every window, a
Tensor Core matrix multiply-accumulate (MMA) updates it, the threads load it
into registers, and ``coop.topk_max_keys`` selects the largest values.
The threads write the selection back to TMEM, where the next MMA consumes
it as its accumulator input.

.. figure:: visualizations/tensor-memory-topk.svg
   :alt: Three columns for Tensor Core and TMEM, Shared Memory, and Registers
         and Cooperative SIMT show one window: FP16 A and B in shared memory
         feed tcgen05 MMA into a 128-by-8 FP32 TMEM accumulator, threads load
         eight FP32 values each into registers, coop.topk_max_keys selects the
         largest keys using shared TempStorage, threads zero the tail and
         store back to TMEM, and the next window accumulates onto that stored
         selection.
   :width: 100%

   One window across TMEM, shared memory, and per-thread registers. The stored
   selection becomes the next window's ``C`` input.

Run the example
---------------

Use the :doc:`package prerequisites <index>` and an SM100 or SM103 GPU,
such as B200 or GB300. This program uses the ``tcgen05`` MMA and TMEM
instructions supported by those architectures. Its device check rejects
other architectures, including SM120.

Read `tensor_memory_topk.py on GitHub
<https://github.com/NVIDIA/cccl/blob/main/python/cuda_coop_cutlass/examples/tensor_memory_topk.py>`_
and run it from the repository root:

.. code-block:: bash

   python python/cuda_coop_cutlass/examples/tensor_memory_topk.py

The default runs two independent batches, four dependent windows per batch,
and keeps 129 of the 1,024 values after each MMA. The script checks every
window against NumPy and verifies each TMEM store/load round trip exactly.
The :ref:`complete highlighted program <tensor-memory-topk-py>` is also on
the executable examples page.

Storage and participation
-------------------------

All 128 threads participate in the register copies and cooperative TopK.
Warp zero issues the MMA. One elected thread commits its completion to an
``mbarrier``, which all threads wait on before consuming the accumulator.

The kernel's ``SmemAllocator`` allocates the FP16 operands, completion
barrier, and TMEM allocation handle. ``TmemAllocator`` reserves the
accumulator separately. ``coop.TempStorage()`` supplies TopK's shared
scratch and is reused across windows. CuTe lays out the native shared
allocations and cooperative scratch together.

.. literalinclude:: ../../../python/cuda_coop_cutlass/examples/tensor_memory_topk.py
   :language: python
   :start-after: docs: start cutlass-tmem-storage
   :end-before: docs: end cutlass-tmem-storage
   :dedent:

Copy layouts define the register view
-------------------------------------

The TMEM copy partitions the accumulator among threads. Derive the register
shape from the copy's **destination** partition, which defines the per-thread
register layout. The TMEM source layout describes tensor memory. Here each
thread receives eight FP32 values. Keeping that layout when copying back
preserves the correspondence between register slots and TMEM positions.

.. literalinclude:: ../../../python/cuda_coop_cutlass/examples/tensor_memory_topk.py
   :language: python
   :start-after: docs: start cutlass-tmem-copy-layout
   :end-before: docs: end cutlass-tmem-copy-layout
   :dedent:

MMA produces the next accumulator
---------------------------------

Threads populate A and B in shared memory. The asynchronous-proxy fence
and block barrier precede their consumption by MMA. The first window starts
a fresh accumulator. Subsequent windows set ``ACCUMULATE`` and add their
product to the selection left in TMEM. The completion barrier's phase toggles
after each window.

.. literalinclude:: ../../../python/cuda_coop_cutlass/examples/tensor_memory_topk.py
   :language: python
   :start-after: docs: start cutlass-tmem-mma
   :end-before: docs: end cutlass-tmem-mma
   :dedent:

SIMT selection operates on registers
------------------------------------

After the TMEM load, ``ThreadData.from_register_tensor`` presents the
register values to ``coop.topk_max_keys``. Selection spans the entire
block's 1,024 values. Its first ``keep`` logical output positions are valid,
and their order is unspecified. The code explicitly zeros every other slot
before writing a complete accumulator back to TMEM.

.. literalinclude:: ../../../python/cuda_coop_cutlass/examples/tensor_memory_topk.py
   :language: python
   :start-after: docs: start cutlass-tmem-simt
   :end-before: docs: end cutlass-tmem-simt
   :dedent:

TopK packs selected keys into its output prefix. Their original matrix
coordinates are omitted. In this example, the packed selection becomes
the next accumulator state. An algorithm that needs original coordinates
can use ``coop.topk_max_pairs`` with coordinate or index payloads and place
the selected results as its next MMA requires.

Store, verify, and feed the next MMA
------------------------------------

``to_tensor_ssa(like=registers)`` restores the register tensor's layout for
the TMEM store. The store-completion fence and block barrier order that
write before the reload. The reload is saved for validation. Its completion
fence and barrier precede the next iteration or TMEM deallocation.

.. literalinclude:: ../../../python/cuda_coop_cutlass/examples/tensor_memory_topk.py
   :language: python
   :start-after: docs: start cutlass-tmem-store
   :end-before: docs: end cutlass-tmem-store
   :dedent:

These native synchronization steps cover MMA and TMEM activity. The example
uses ``TempStorage()`` with manual synchronization: the block barriers after
TopK also order scratch reuse before the next window. A scratch-reuse
barrier alone does not complete the native asynchronous operations.

Checking an unordered selection
-------------------------------

The first window uses nonuniform operands so its accumulator contains
different values. Later products add the same value to every accumulator
element. This makes an independent NumPy reference possible without assuming
a particular order for TopK's selected keys: compare sorted multisets before
and after selection, then compare the stored and reloaded values
element-for-element. Each subsequent MMA must incorporate the previous
window's selection for those checks to pass.

The program uses small tiles and records intermediate results to make this
data flow easy to inspect. CUTLASS's `Blackwell GEMM tutorials
<https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm>`_
extend native MMA kernels with TMA transfers, pipelining, and larger tiles.
