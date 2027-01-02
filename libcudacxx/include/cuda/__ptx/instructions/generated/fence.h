// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_FENCE_H_
#define _CUDA_PTX_GENERATED_FENCE_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// fence.sem.scope; // 1. PTX ISA 60, SM_70
// .sem       = { .sc }
// .scope     = { .cta, .gpu, .sys }
template <cuda::ptx::dot_scope Scope>
__device__ void fence(
  cuda::ptx::sem_sc_t,
  cuda::ptx::scope_t<Scope> scope);
*/
#if __cccl_ptx_isa >= 600
template <::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API void fence(::cuda::ptx::sem_sc_t, ::cuda::ptx::scope_t<_Scope> __scope)
{
  // __sem == sem_sc (due to parameter type constraint)
  static_assert(
    __scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys, "");
  if constexpr (__scope == ::cuda::ptx::scope_cta)
  {
    asm volatile("fence.sc.cta; // 1." : : : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_gpu)
  {
    asm volatile("fence.sc.gpu; // 1." : : : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_sys)
  {
    asm volatile("fence.sc.sys; // 1." : : : "memory");
  }
}
#endif // __cccl_ptx_isa >= 600

/*
// fence.sem.scope; // 2. PTX ISA 78, SM_90
// .sem       = { .sc }
// .scope     = { .cluster }
template <typename = void>
__device__ void fence(
  cuda::ptx::sem_sc_t,
  cuda::ptx::scope_cluster_t);
*/
#if __cccl_ptx_isa >= 780
template <typename = void>
_CCCL_DEVICE_API void fence(::cuda::ptx::sem_sc_t, ::cuda::ptx::scope_cluster_t)
{
  // __sem == sem_sc (due to parameter type constraint)
  // __scope == scope_cluster (due to parameter type constraint)
  asm volatile("fence.sc.cluster; // 2." : : : "memory");
}
#endif // __cccl_ptx_isa >= 780

/*
// fence.sem.scope; // 1. PTX ISA 60, SM_70
// .sem       = { .acq_rel }
// .scope     = { .cta, .gpu, .sys }
template <cuda::ptx::dot_scope Scope>
__device__ void fence(
  cuda::ptx::sem_acq_rel_t,
  cuda::ptx::scope_t<Scope> scope);
*/
#if __cccl_ptx_isa >= 600
template <::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API void fence(::cuda::ptx::sem_acq_rel_t, ::cuda::ptx::scope_t<_Scope> __scope)
{
  // __sem == sem_acq_rel (due to parameter type constraint)
  static_assert(
    __scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys, "");
  if constexpr (__scope == ::cuda::ptx::scope_cta)
  {
    asm volatile("fence.acq_rel.cta; // 1." : : : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_gpu)
  {
    asm volatile("fence.acq_rel.gpu; // 1." : : : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_sys)
  {
    asm volatile("fence.acq_rel.sys; // 1." : : : "memory");
  }
}
#endif // __cccl_ptx_isa >= 600

/*
// fence.sem.scope; // 2. PTX ISA 78, SM_90
// .sem       = { .acq_rel }
// .scope     = { .cluster }
template <typename = void>
__device__ void fence(
  cuda::ptx::sem_acq_rel_t,
  cuda::ptx::scope_cluster_t);
*/
#if __cccl_ptx_isa >= 780
template <typename = void>
_CCCL_DEVICE_API void fence(::cuda::ptx::sem_acq_rel_t, ::cuda::ptx::scope_cluster_t)
{
  // __sem == sem_acq_rel (due to parameter type constraint)
  // __scope == scope_cluster (due to parameter type constraint)
  asm volatile("fence.acq_rel.cluster; // 2." : : : "memory");
}
#endif // __cccl_ptx_isa >= 780

/*
// fence.sem.scope; // PTX ISA 86, SM_90
// .sem       = { .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
template <cuda::ptx::dot_scope Scope>
__device__ void fence(
  cuda::ptx::sem_acquire_t,
  cuda::ptx::scope_t<Scope> scope);
*/
#if __cccl_ptx_isa >= 860
template <::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API void fence(::cuda::ptx::sem_acquire_t, ::cuda::ptx::scope_t<_Scope> __scope)
{
  // __sem == sem_acquire (due to parameter type constraint)
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  if constexpr (__scope == ::cuda::ptx::scope_cta)
  {
    asm volatile("fence.acquire.cta;" : : : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_cluster)
  {
    asm volatile("fence.acquire.cluster;" : : : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_gpu)
  {
    asm volatile("fence.acquire.gpu;" : : : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_sys)
  {
    asm volatile("fence.acquire.sys;" : : : "memory");
  }
}
#endif // __cccl_ptx_isa >= 860

/*
// fence.sem.scope; // PTX ISA 86, SM_90
// .sem       = { .release }
// .scope     = { .cta, .cluster, .gpu, .sys }
template <cuda::ptx::dot_scope Scope>
__device__ void fence(
  cuda::ptx::sem_release_t,
  cuda::ptx::scope_t<Scope> scope);
*/
#if __cccl_ptx_isa >= 860
template <::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API void fence(::cuda::ptx::sem_release_t, ::cuda::ptx::scope_t<_Scope> __scope)
{
  // __sem == sem_release (due to parameter type constraint)
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  if constexpr (__scope == ::cuda::ptx::scope_cta)
  {
    asm volatile("fence.release.cta;" : : : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_cluster)
  {
    asm volatile("fence.release.cluster;" : : : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_gpu)
  {
    asm volatile("fence.release.gpu;" : : : "memory");
  }
  else if constexpr (__scope == ::cuda::ptx::scope_sys)
  {
    asm volatile("fence.release.sys;" : : : "memory");
  }
}
#endif // __cccl_ptx_isa >= 860

/*
// fence.alias.sync_restrict::read.release.sys; // PTX ISA 95, SM_90
template <typename = void>
__device__ void fence_alias_sync_restrict_read_release_sys();
*/
#if __cccl_ptx_isa >= 950
template <typename = void>
_CCCL_DEVICE_API void fence_alias_sync_restrict_read_release_sys()
{
  asm volatile("fence.alias.sync_restrict::read.release.sys;" : : : "memory");
}
#endif // __cccl_ptx_isa >= 950

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_FENCE_H_
