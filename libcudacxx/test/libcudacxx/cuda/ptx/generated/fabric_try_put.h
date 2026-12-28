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

__global__ void test_fabric_try_put(void** fn_ptr)
{
#if __cccl_ptx_isa >= 930
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128
        // [dstLeId, dstDataOff], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put));));
#endif // __cccl_ptx_isa >= 930

#if __cccl_ptx_isa >= 930
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.cp_mask.relaxed.sys.b128
        // [dstLeId, dstDataOff], [srcMem], size, [smem_bar], bytemask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint16_t)>(cuda::ptx::fabric_try_put_cp_mask));));
#endif // __cccl_ptx_isa >= 930

#if __cccl_ptx_isa >= 930
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys.b128
        // [dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_counted));));
#endif // __cccl_ptx_isa >= 930

#if __cccl_ptx_isa >= 930
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_put.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128
        // [dstLeId, dstDataOff], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_multimem));));
#endif // __cccl_ptx_isa >= 930

#if __cccl_ptx_isa >= 930
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_put.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.cp_mask.relaxed.sys.b128
        // [dstLeId, dstDataOff], [srcMem], size, [smem_bar], bytemask;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint16_t)>(cuda::ptx::fabric_try_put_multimem_cp_mask));));
#endif // __cccl_ptx_isa >= 930

#if __cccl_ptx_isa >= 930
  NV_IF_TARGET(
    NV_PROVIDES_SM_100,
    (
        // fabric.try_put.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys.b128
        // [dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_multimem_counted));));
#endif // __cccl_ptx_isa >= 930

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int32_t (&)[1],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int32_t (&)[1],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int16_t (&)[1],
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int16_t (&)[1],
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar],
        // cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int16_t (&)[1],
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar],
        // cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int16_t (&)[1],
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size,
        // [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int16_t (&)[1],
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size,
        // [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int16_t (&)[1],
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size,
        // [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[1],
            const cuda::std::int32_t (&)[1],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size,
        // [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[1],
            const cuda::std::int32_t (&)[1],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int16_t (&)[1],
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int16_t (&)[1],
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar],
        // cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[1],
            const cuda::std::int32_t (&)[1],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar],
        // cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[1],
            const cuda::std::int32_t (&)[1],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size,
        // [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int16_t (&)[1],
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size,
        // [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int16_t (&)[1],
                               const cuda::std::int32_t (&)[1],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size,
        // [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[1],
            const cuda::std::int32_t (&)[1],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size,
        // [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[1],
            const cuda::std::int32_t (&)[1],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[2],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[2],
            const cuda::std::int32_t (&)[1],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[2],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[3],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[3],
            const cuda::std::int32_t (&)[2],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[3],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[4],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.4d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[4],
            const cuda::std::int32_t (&)[3],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[4],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*,
                               cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(cuda::ptx::space_shared_t,
                               cuda::ptx::sem_relaxed_t,
                               cuda::ptx::scope_sys_t,
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t,
                               cuda::std::uint64_t,
                               const cuda::std::int32_t (&)[5],
                               const void*,
                               cuda::std::uint32_t,
                               cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_counted_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_counted_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar];
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override));));

#endif // __cccl_ptx_isa >= 940

#if __cccl_ptx_isa >= 940
  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107a,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override_L2_cache_hint));));

  NV_IF_TARGET(
    NV_HAS_FEATURE_SM_107f,
    (
        // fabric.try_put.async.tensor.multimem.5d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.L2::cache_hint.override::global_address.override::global_dim_stride.relaxed.sys.b128
        // [tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
        // tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar], cache_policy;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(
            cuda::ptx::space_shared_t,
            cuda::ptx::sem_relaxed_t,
            cuda::ptx::scope_sys_t,
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t,
            cuda::std::uint64_t,
            const cuda::std::int16_t (&)[5],
            const cuda::std::int32_t (&)[4],
            const cuda::std::int16_t&,
            const cuda::std::int32_t (&)[5],
            const void*,
            cuda::std::uint32_t,
            cuda::std::uint64_t*,
            cuda::std::uint64_t)>(cuda::ptx::fabric_try_put_tensor_multimem_counted_override_L2_cache_hint));));

#endif // __cccl_ptx_isa >= 940
}

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
