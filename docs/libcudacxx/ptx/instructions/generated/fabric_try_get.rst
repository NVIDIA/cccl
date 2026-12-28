..
   This file was automatically generated. Do not edit.

fabric.try_get.async.shared::cta.mbarrier::complete_tx::bytes.mbarrier::report::fabric.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.dst.mbarrier::complete_tx::bytes.mbarrier::report::fabric.sem.scope.b128 [dstMem], [srcLeId, srcDataOff], size, [smem_bar]; // PTX ISA 93, SM_100
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_get(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_get.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.1d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorCoords], [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_get_tensor(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const int32_t (&tensorCoords)[1],
     uint64_t* smem_bar);

fabric.try_get.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.1d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorCoords], [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_get_tensor_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const int32_t (&tensorCoords)[1],
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_get.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.override::global_dim.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.1d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.override::global_dim.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorSizeToOverride, tensorCoords], [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
   __device__ void fabric_try_get_tensor_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const B16 (&tensorSizeToOverride)[1],
     const int32_t (&tensorCoords)[1],
     uint64_t* smem_bar);

fabric.try_get.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.1d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorSizeToOverride, tensorCoords], [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
   __device__ void fabric_try_get_tensor_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const B16 (&tensorSizeToOverride)[1],
     const int32_t (&tensorCoords)[1],
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_get.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.2d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorCoords], [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_get_tensor(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const int32_t (&tensorCoords)[2],
     uint64_t* smem_bar);

fabric.try_get.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.2d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorCoords], [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_get_tensor_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const int32_t (&tensorCoords)[2],
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_get.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.2d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_get_tensor_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const B16 (&tensorSizeToOverride)[2],
     const B32 (&tensorLowerStrideToOverride)[1],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[2],
     uint64_t* smem_bar);

fabric.try_get.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.2d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_get_tensor_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const B16 (&tensorSizeToOverride)[2],
     const B32 (&tensorLowerStrideToOverride)[1],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[2],
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_get.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.3d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorCoords], [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_get_tensor(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const int32_t (&tensorCoords)[3],
     uint64_t* smem_bar);

fabric.try_get.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.3d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorCoords], [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_get_tensor_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const int32_t (&tensorCoords)[3],
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_get.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.3d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_get_tensor_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const B16 (&tensorSizeToOverride)[3],
     const B32 (&tensorLowerStrideToOverride)[2],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[3],
     uint64_t* smem_bar);

fabric.try_get.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.3d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_get_tensor_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const B16 (&tensorSizeToOverride)[3],
     const B32 (&tensorLowerStrideToOverride)[2],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[3],
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_get.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.4d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorCoords], [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_get_tensor(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const int32_t (&tensorCoords)[4],
     uint64_t* smem_bar);

fabric.try_get.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.4d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorCoords], [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_get_tensor_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const int32_t (&tensorCoords)[4],
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_get.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.4d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_get_tensor_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const B16 (&tensorSizeToOverride)[4],
     const B32 (&tensorLowerStrideToOverride)[3],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[4],
     uint64_t* smem_bar);

fabric.try_get.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.4d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_get_tensor_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const B16 (&tensorSizeToOverride)[4],
     const B32 (&tensorLowerStrideToOverride)[3],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[4],
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_get.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.5d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorCoords], [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_get_tensor(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const int32_t (&tensorCoords)[5],
     uint64_t* smem_bar);

fabric.try_get.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.5d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorCoords], [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_get_tensor_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const int32_t (&tensorCoords)[5],
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_get.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.5d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_get_tensor_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const B16 (&tensorSizeToOverride)[5],
     const B32 (&tensorLowerStrideToOverride)[4],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[5],
     uint64_t* smem_bar);

fabric.try_get.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_get.async.tensor.5d.dst.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [dstMem], [tensorMap, srcLeId, srcDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .dst       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_get_tensor_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     void* dstMem,
     const void* tensorMap,
     uint32_t srcLeId,
     uint64_t srcDataOff,
     const B16 (&tensorSizeToOverride)[5],
     const B32 (&tensorLowerStrideToOverride)[4],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[5],
     uint64_t* smem_bar,
     uint64_t cache_policy);
