// This file was automatically generated. Do not edit.

// We use a special strategy to force the generation of the PTX. This is mainly
// a fight against dead-code-elimination in the NVVM layer.
//
// The reason we need this strategy is because certain older versions of ptxas
// segfault when a non-sensical sequence of PTX is generated. So instead, we try
// to force the instantiation and compilation to PTX of all the overloads of the
// PTX wrapping functions.
//
// We do this by writing a function pointer of each overload to the kernel
// parameter `fn_ptr`.
//
// Because `fn_ptr` is possibly visible outside this translation unit, the
// compiler must compile all the functions which are stored.

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

__global__ void test_fabric_try_atom(void** fn_ptr)
{
#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.and.b32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_and_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int32_t*,
                               const cuda::std::int32_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.and.b32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_and_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int32_t*,
                               const cuda::std::int32_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.xor.b32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_xor_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int32_t*,
                               const cuda::std::int32_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.xor.b32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_xor_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int32_t*,
                               const cuda::std::int32_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.or.b32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_or_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int32_t*,
                               const cuda::std::int32_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.or.b32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_or_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int32_t*,
                               const cuda::std::int32_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.and.b64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_and_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int64_t*,
                               const cuda::std::int64_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.and.b64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_and_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int64_t*,
                               const cuda::std::int64_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.xor.b64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_xor_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int64_t*,
                               const cuda::std::int64_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.xor.b64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_xor_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int64_t*,
                               const cuda::std::int64_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.or.b64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_or_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int64_t*,
                               const cuda::std::int64_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.or.b64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_or_op_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int64_t*,
                               const cuda::std::int64_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.exch.b32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_exch_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int32_t*,
                               const cuda::std::int32_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.exch.b32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_exch_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int32_t*,
                               const cuda::std::int32_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.cas.b32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_cas_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int32_t*,
                               const cuda::std::int32_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.cas.b32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_cas_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int32_t*,
                               const cuda::std::int32_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.exch.b64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_exch_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int64_t*,
                               const cuda::std::int64_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.exch.b64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_exch_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int64_t*,
                               const cuda::std::int64_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.cas.b64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_cas_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int64_t*,
                               const cuda::std::int64_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.cas.b64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_cas_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::int64_t*,
                               const cuda::std::int64_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.exch.b128
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_exch_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               longlong2*,
                               const longlong2*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.exch.b128
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_exch_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               longlong2*,
                               const longlong2*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.cas.b128
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_cas_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               longlong2*,
                               const longlong2*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.cas.b128
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_cas_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               longlong2*,
                               const longlong2*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.u32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_min_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint32_t*,
                               const cuda::std::uint32_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.min.u32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_min_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint32_t*,
                               const cuda::std::uint32_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.u32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_max_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint32_t*,
                               const cuda::std::uint32_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.max.u32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_max_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint32_t*,
                               const cuda::std::uint32_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.u64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_min_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t*,
                               const cuda::std::uint64_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.min.u64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_min_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t*,
                               const cuda::std::uint64_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.u64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_max_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t*,
                               const cuda::std::uint64_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.max.u64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_max_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t*,
                               const cuda::std::uint64_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if _LIBCUDACXX_HAS_NVFP16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.f16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_min_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __half2*,
                               const __half2*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.min.f16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_min_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __half2*,
                               const __half2*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.f16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_max_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __half2*,
                               const __half2*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.max.f16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_max_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __half2*,
                               const __half2*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.bf16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_min_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __nv_bfloat162*,
                               const __nv_bfloat162*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.min.bf16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_min_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __nv_bfloat162*,
                               const __nv_bfloat162*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.bf16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_max_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __nv_bfloat162*,
                               const __nv_bfloat162*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.max.bf16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_max_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __nv_bfloat162*,
                               const __nv_bfloat162*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVBF16()

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.u32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint32_t*,
                               const cuda::std::uint32_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.u32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint32_t*,
                               const cuda::std::uint32_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.u64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t*,
                               const cuda::std::uint64_t*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.u64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t*,
                               const cuda::std::uint64_t*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if _LIBCUDACXX_HAS_NVFP16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.f16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __half2*,
                               const __half2*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.f16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __half2*,
                               const __half2*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.bf16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __nv_bfloat162*,
                               const __nv_bfloat162*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
#  if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.bf16x2
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               __nv_bfloat162*,
                               const __nv_bfloat162*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#  endif // __cccl_ptx_isa >= 940
#endif // _LIBCUDACXX_HAS_NVBF16()

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.f32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               float*,
                               const float*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.f32
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               float*,
                               const float*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.f64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               double*,
                               const double*,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_atom));));
#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.relaxed.sys.add.f64
        // [dstLeId, dstDataOff], [smem_dst], [smem_src], [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::ptx::op_add_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               double*,
                               const double*,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_atom_L2_cache_hint));));
#endif // __cccl_ptx_isa >= 940
}

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
