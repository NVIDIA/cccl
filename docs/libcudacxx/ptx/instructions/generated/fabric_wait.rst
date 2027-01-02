..
   This file was automatically generated. Do not edit.

fabric.wait.sync_restrict::reads
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.wait.sync_restrict::reads; // PTX ISA 93-94, SM_100
   template <typename = void>
   __device__ void fabric_wait();

fabric.wait.sync_restrict::read
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.wait.sync_restrict::read N; // PTX ISA 95, SM_100
   template <int N32 = 0>
   __device__ void fabric_wait(
     cuda::ptx::n32_t<N32> N = cuda::ptx::n32_t<N32>{});
