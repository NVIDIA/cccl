.. _libcudacxx-extended-api-thread-groups:

Thread Groups
=============

A thread group identifies the threads participating in a collective operation.
For example, ``cuda::make_pipeline`` uses the size of the group to initialize the
pipeline barriers. The thread with rank zero initializes the shared state, then
all participating threads synchronize before using it.

Requirements for a pipeline group
---------------------------------

``ThreadGroup`` names the following requirements in the libcu++ documentation.
For a const group object ``g``, the following expressions must be valid.

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Expression
     - Meaning
   * - ``g.size()``
     - Returns the number of participating threads as an integral value.
   * - ``g.thread_rank()``
     - Returns the calling thread's unique integral rank in ``[0, g.size())``.
   * - ``g.sync()``
     - Synchronizes the threads in the group. All members must participate.
       Memory accesses before the synchronization are visible to the group
       after it completes.

The scope of the ``cuda::pipeline_shared_state`` must include all threads in the
group. The group type itself need not declare a ``thread_scope`` member.

The `CUDA Cooperative Groups library <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html#cooperative-groups>`_
provides groups such as ``cooperative_groups::thread_block`` that meet these requirements.

Hierarchy-aware groups
----------------------

:ref:`CCCL Cooperative Groups <cudax-coop-group>` describe a group in terms of
its constituent units and an upper boundary in the execution hierarchy.
For example, a group of warps within a block can be queried in units of
threads or warps. Use ``cuda::gpu_thread.count(g)`` and ``cuda::gpu_thread.rank(g)``
to count and rank threads, or ``cuda::warp.count(g)`` and ``cuda::warp.rank(g)``
to count and rank warps in that group. When passing a group to a pipeline,
check that it exposes the thread-level operations above.

Example
-------

A group containing only the calling thread needs no synchronization with other threads.

.. code:: cuda

   struct single_thread_group {
     __host__ __device__ constexpr unsigned size() const { return 1; }
     __host__ __device__ constexpr unsigned thread_rank() const { return 0; }
     __host__ __device__ void sync() const {}
   };
