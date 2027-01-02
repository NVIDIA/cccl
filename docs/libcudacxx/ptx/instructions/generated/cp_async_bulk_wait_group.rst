..
   This file was automatically generated. Do not edit.

cp.async.bulk.wait_group
^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // cp.async.bulk.wait_group N; // PTX ISA 80, SM_90
   template <int N32 = 0>
   __device__ void cp_async_bulk_wait_group(
     cuda::ptx::n32_t<N32> N = cuda::ptx::n32_t<N32>{});

cp.async.bulk.wait_group.read
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // cp.async.bulk.wait_group.read N; // PTX ISA 80, SM_90
   template <int N32 = 0>
   __device__ void cp_async_bulk_wait_group_read(
     cuda::ptx::n32_t<N32> N = cuda::ptx::n32_t<N32>{});

cp.async.bulk.wait_group.sync_restrict::proxy::async
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // cp.async.bulk.wait_group.sync_restrict::proxy::async N; // PTX ISA 95, SM_90
   template <int N32 = 0>
   __device__ void cp_async_bulk_wait_group_sync_restrict_proxy_async(
     cuda::ptx::n32_t<N32> N = cuda::ptx::n32_t<N32>{});
