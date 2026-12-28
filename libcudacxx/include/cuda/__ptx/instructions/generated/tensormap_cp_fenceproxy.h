// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_TENSORMAP_CP_FENCEPROXY_H_
#define _CUDA_PTX_GENERATED_TENSORMAP_CP_FENCEPROXY_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.sem.scope.sync.aligned  [dst], [src], size; // PTX ISA
83, SM_90
// .sem       = { .release }
// .scope     = { .cta, .cluster, .gpu, .sys }
template <int N32 = 128, cuda::ptx::dot_scope Scope>
__device__ void tensormap_cp_fenceproxy(
  cuda::ptx::sem_release_t,
  cuda::ptx::scope_t<Scope> scope,
  void* dst,
  const void* src,
  cuda::ptx::n32_t<N32> size = cuda::ptx::n32_t<N32>{});
*/
#if __cccl_ptx_isa >= 830
template <int _N32 = 128, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API void tensormap_cp_fenceproxy(
  ::cuda::ptx::sem_release_t,
  ::cuda::ptx::scope_t<_Scope> __scope,
  void* __dst,
  const void* __src,
  ::cuda::ptx::n32_t<_N32> __size = ::cuda::ptx::n32_t<_N32>{})
{
  // __sem == sem_release (due to parameter type constraint)
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  if constexpr (__scope == ::cuda::ptx::scope_cta)
  {
    asm volatile(
      "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.cta.sync.aligned  [%0], [%1], %2;"
      :
      : "l"(::cuda::ptx::__as_ptr_gmem(__dst)), "r"(::cuda::ptx::__as_ptr_smem(__src)), "n"(__size.value)
      : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_cluster)
  {
    asm volatile(
      "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.cluster.sync.aligned  [%0], [%1], %2;"
      :
      : "l"(::cuda::ptx::__as_ptr_gmem(__dst)), "r"(::cuda::ptx::__as_ptr_smem(__src)), "n"(__size.value)
      : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_gpu)
  {
    asm volatile(
      "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned  [%0], [%1], %2;"
      :
      : "l"(::cuda::ptx::__as_ptr_gmem(__dst)), "r"(::cuda::ptx::__as_ptr_smem(__src)), "n"(__size.value)
      : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_sys)
  {
    asm volatile(
      "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.sys.sync.aligned  [%0], [%1], %2;"
      :
      : "l"(::cuda::ptx::__as_ptr_gmem(__dst)), "r"(::cuda::ptx::__as_ptr_smem(__src)), "n"(__size.value)
      : "memory");
  }
}
#endif // __cccl_ptx_isa >= 830

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_TENSORMAP_CP_FENCEPROXY_H_
