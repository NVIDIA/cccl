..
   This file was automatically generated. Do not edit.

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.and.b32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .and }
   template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_and_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B32* smem_dst,
     const B32* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.and.b32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .and }
   template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_and_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B32* smem_dst,
     const B32* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.xor.b32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .xor }
   template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_xor_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B32* smem_dst,
     const B32* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.xor.b32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .xor }
   template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_xor_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B32* smem_dst,
     const B32* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.or.b32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .or }
   template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_or_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B32* smem_dst,
     const B32* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.or.b32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .or }
   template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_or_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B32* smem_dst,
     const B32* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.and.b64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .and }
   template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_and_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B64* smem_dst,
     const B64* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.and.b64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .and }
   template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_and_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B64* smem_dst,
     const B64* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.xor.b64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .xor }
   template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_xor_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B64* smem_dst,
     const B64* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.xor.b64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .xor }
   template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_xor_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B64* smem_dst,
     const B64* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.or.b64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .or }
   template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_or_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B64* smem_dst,
     const B64* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.or.b64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .or }
   template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_or_op_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B64* smem_dst,
     const B64* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.exch.b32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .exch }
   template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_exch_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B32* smem_dst,
     const B32* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.exch.b32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .exch }
   template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_exch_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B32* smem_dst,
     const B32* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.cas.b32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .cas }
   template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_cas_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B32* smem_dst,
     const B32* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.cas.b32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .cas }
   template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_cas_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B32* smem_dst,
     const B32* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.exch.b64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .exch }
   template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_exch_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B64* smem_dst,
     const B64* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.exch.b64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .exch }
   template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_exch_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B64* smem_dst,
     const B64* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.cas.b64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .cas }
   template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_cas_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B64* smem_dst,
     const B64* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.cas.b64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .cas }
   template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_cas_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B64* smem_dst,
     const B64* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.exch.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b128 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .exch }
   template <typename B128, enable_if_t<sizeof(B128) == 16, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_exch_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B128* smem_dst,
     const B128* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.exch.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b128 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .exch }
   template <typename B128, enable_if_t<sizeof(B128) == 16, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_exch_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B128* smem_dst,
     const B128* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.cas.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b128 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .cas }
   template <typename B128, enable_if_t<sizeof(B128) == 16, bool> = true>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_cas_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B128* smem_dst,
     const B128* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.cas.b128
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.b128 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .cas }
   template <typename B128, enable_if_t<sizeof(B128) == 16, bool> = true>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_cas_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     B128* smem_dst,
     const B128* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.u32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .min }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_min_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint32_t* smem_dst,
     const uint32_t* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.min.u32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.u32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .min }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_min_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint32_t* smem_dst,
     const uint32_t* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.u32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .max }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_max_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint32_t* smem_dst,
     const uint32_t* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.max.u32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.u32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .max }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_max_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint32_t* smem_dst,
     const uint32_t* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.u64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .min }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_min_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t* smem_dst,
     const uint64_t* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.min.u64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.u64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .min }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_min_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t* smem_dst,
     const uint64_t* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.u64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .max }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_max_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t* smem_dst,
     const uint64_t* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.max.u64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.u64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .max }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_max_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t* smem_dst,
     const uint64_t* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.f16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .min }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_min_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __half2* smem_dst,
     const __half2* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.min.f16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.f16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .min }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_min_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __half2* smem_dst,
     const __half2* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.f16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .max }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_max_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __half2* smem_dst,
     const __half2* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.max.f16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.f16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .max }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_max_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __half2* smem_dst,
     const __half2* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.bf16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.bf16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .min }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_min_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __nv_bfloat162* smem_dst,
     const __nv_bfloat162* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.min.bf16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.bf16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .min }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_min_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __nv_bfloat162* smem_dst,
     const __nv_bfloat162* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.bf16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.bf16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .max }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_max_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __nv_bfloat162* smem_dst,
     const __nv_bfloat162* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.max.bf16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.bf16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .max }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_max_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __nv_bfloat162* smem_dst,
     const __nv_bfloat162* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.u32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint32_t* smem_dst,
     const uint32_t* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.u32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.u32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint32_t* smem_dst,
     const uint32_t* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.u64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t* smem_dst,
     const uint64_t* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.u64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.u64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     uint64_t* smem_dst,
     const uint64_t* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.f16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __half2* smem_dst,
     const __half2* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.f16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.f16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __half2* smem_dst,
     const __half2* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.bf16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.bf16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __nv_bfloat162* smem_dst,
     const __nv_bfloat162* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.bf16x2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.bf16x2 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     __nv_bfloat162* smem_dst,
     const __nv_bfloat162* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.f32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     float* smem_dst,
     const float* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.f32
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.f32 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     float* smem_dst,
     const float* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.f64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar]; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     double* smem_dst,
     const double* smem_src,
     uint64_t* smem_bar);

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.f64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. code-block:: cuda

   // fabric.try_atom.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.sem.scope.op.f64 [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy; // PTX ISA 94, SM_100
   // .src       = { .shared::cta }
   // .sem       = { .relaxed }
   // .scope     = { .sys }
   // .op        = { .add }
   template <typename = void>
   __device__ void fabric_try_atom_L2_cache_hint(
     cuda::ptx::space_shared_t,
     cuda::ptx::sem_relaxed_t,
     cuda::ptx::scope_sys_t,
     cuda::ptx::op_add_t,
     uint32_t dstLeId,
     uint64_t dstDataOff,
     double* smem_dst,
     const double* smem_src,
     uint64_t* smem_bar,
     uint64_t cache_policy);
