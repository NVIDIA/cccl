..
   This file was automatically generated. Do not edit.

fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.b128 [dstLeId, dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.cp_mask.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.cp_mask.sem.scope.b128 [dstLeId, dstDataOff], [srcMem], size, [smem_bar], bytemask; // PTX ISA 93, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_cp_mask(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint16_t bytemask);

fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.b128 [dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.b128 [dstLeId, dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_multimem(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.cp_mask.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.cp_mask.sem.scope.b128 [dstLeId, dstDataOff], [srcMem], size, [smem_bar], bytemask; // PTX ISA 93, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_multimem_cp_mask(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint16_t bytemask);

fabric.try_put.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.b128 [dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_multimem_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_counted_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_counted_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
   __device__ void fabric_try_put_tensor_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[1],
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
   __device__ void fabric_try_put_tensor_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[1],
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
   __device__ void fabric_try_put_tensor_counted_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[1],
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
   __device__ void fabric_try_put_tensor_counted_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[1],
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[1],
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[1],
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_counted_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[1],
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_counted_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[1],
     const int32_t (&tensorCoords)[1],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_counted_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_counted_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[2],
     const B32 (&tensorLowerStrideToOverride)[1],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[2],
     const B32 (&tensorLowerStrideToOverride)[1],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_counted_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[2],
     const B32 (&tensorLowerStrideToOverride)[1],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_counted_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[2],
     const B32 (&tensorLowerStrideToOverride)[1],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[2],
     const B32 (&tensorLowerStrideToOverride)[1],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[2],
     const B32 (&tensorLowerStrideToOverride)[1],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_counted_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[2],
     const B32 (&tensorLowerStrideToOverride)[1],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_counted_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[2],
     const B32 (&tensorLowerStrideToOverride)[1],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[2],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_counted_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_counted_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[3],
     const B32 (&tensorLowerStrideToOverride)[2],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[3],
     const B32 (&tensorLowerStrideToOverride)[2],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_counted_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[3],
     const B32 (&tensorLowerStrideToOverride)[2],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_counted_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[3],
     const B32 (&tensorLowerStrideToOverride)[2],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[3],
     const B32 (&tensorLowerStrideToOverride)[2],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[3],
     const B32 (&tensorLowerStrideToOverride)[2],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_counted_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[3],
     const B32 (&tensorLowerStrideToOverride)[2],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_counted_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[3],
     const B32 (&tensorLowerStrideToOverride)[2],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[3],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_counted_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_counted_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[4],
     const B32 (&tensorLowerStrideToOverride)[3],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[4],
     const B32 (&tensorLowerStrideToOverride)[3],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_counted_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[4],
     const B32 (&tensorLowerStrideToOverride)[3],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_counted_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[4],
     const B32 (&tensorLowerStrideToOverride)[3],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[4],
     const B32 (&tensorLowerStrideToOverride)[3],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[4],
     const B32 (&tensorLowerStrideToOverride)[3],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_counted_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[4],
     const B32 (&tensorLowerStrideToOverride)[3],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.4d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_counted_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[4],
     const B32 (&tensorLowerStrideToOverride)[3],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[4],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_counted_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_counted(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename = void>
   __device__ void fabric_try_put_tensor_multimem_counted_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[5],
     const B32 (&tensorLowerStrideToOverride)[4],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[5],
     const B32 (&tensorLowerStrideToOverride)[4],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_counted_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[5],
     const B32 (&tensorLowerStrideToOverride)[4],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_counted_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[5],
     const B32 (&tensorLowerStrideToOverride)[4],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[5],
     const B32 (&tensorLowerStrideToOverride)[4],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     const B16 (&tensorSizeToOverride)[5],
     const B32 (&tensorLowerStrideToOverride)[4],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_counted_override(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[5],
     const B32 (&tensorLowerStrideToOverride)[4],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar);

fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_put.async.tensor.multimem.5d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.sem.scope.b128 [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy; // PTX ISA 94, SM_107a, SM_107f
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_put_tensor_multimem_counted_override_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     const void* tensorMap,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t dstCounterOff,
     const B16 (&tensorSizeToOverride)[5],
     const B32 (&tensorLowerStrideToOverride)[4],
     const B16& tensorUpperStrideToOverride,
     const int32_t (&tensorCoords)[5],
     const void* srcMem,
     uint32_t size,
     uint64_t* smem_bar,
     uint64_t cache_policy);
