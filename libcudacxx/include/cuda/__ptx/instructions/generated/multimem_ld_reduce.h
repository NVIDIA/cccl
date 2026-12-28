// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_MULTIMEM_LD_REDUCE_H_
#define _CUDA_PTX_GENERATED_MULTIMEM_LD_REDUCE_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// multimem.ld_reduce.sem.global.op.u32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .min }
template <typename = void>
__device__ uint32_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_min_t,
  const uint32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_min_t, const ::cuda::std::uint32_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_min (due to parameter type constraint)
  ::cuda::std::uint32_t __dest;
  asm("multimem.ld_reduce.weak.global.min.u32 %0, [%1];"
      : "=r"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.u32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .min }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ uint32_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_min_t,
  const uint32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::uint32_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_min_t,
  const ::cuda::std::uint32_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_min (due to parameter type constraint)
  ::cuda::std::uint32_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.min.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.min.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.min.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.min.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.min.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.min.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.min.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.min.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.u64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .min }
template <typename = void>
__device__ uint64_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_min_t,
  const uint64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint64_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_min_t, const ::cuda::std::uint64_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_min (due to parameter type constraint)
  ::cuda::std::uint64_t __dest;
  asm("multimem.ld_reduce.weak.global.min.u64 %0, [%1];"
      : "=l"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.u64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .min }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ uint64_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_min_t,
  const uint64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::uint64_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_min_t,
  const ::cuda::std::uint64_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_min (due to parameter type constraint)
  ::cuda::std::uint64_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.min.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.min.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.min.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.min.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.min.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.min.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.min.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.min.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.s32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .min }
template <typename = void>
__device__ int32_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_min_t,
  const int32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::int32_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_min_t, const ::cuda::std::int32_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_min (due to parameter type constraint)
  ::cuda::std::int32_t __dest;
  asm("multimem.ld_reduce.weak.global.min.s32 %0, [%1];"
      : "=r"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.s32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .min }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ int32_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_min_t,
  const int32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::int32_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_min_t,
  const ::cuda::std::int32_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_min (due to parameter type constraint)
  ::cuda::std::int32_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.min.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.min.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.min.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.min.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.min.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.min.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.min.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.min.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.s64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .min }
template <typename = void>
__device__ int64_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_min_t,
  const int64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::int64_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_min_t, const ::cuda::std::int64_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_min (due to parameter type constraint)
  ::cuda::std::int64_t __dest;
  asm("multimem.ld_reduce.weak.global.min.s64 %0, [%1];"
      : "=l"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.s64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .min }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ int64_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_min_t,
  const int64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::int64_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_min_t,
  const ::cuda::std::int64_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_min (due to parameter type constraint)
  ::cuda::std::int64_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.min.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.min.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.min.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.min.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.min.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.min.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.min.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.min.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.u32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .max }
template <typename = void>
__device__ uint32_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_max_t,
  const uint32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_max_t, const ::cuda::std::uint32_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_max (due to parameter type constraint)
  ::cuda::std::uint32_t __dest;
  asm("multimem.ld_reduce.weak.global.max.u32 %0, [%1];"
      : "=r"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.u32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .max }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ uint32_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_max_t,
  const uint32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::uint32_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_max_t,
  const ::cuda::std::uint32_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_max (due to parameter type constraint)
  ::cuda::std::uint32_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.max.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.max.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.max.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.max.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.max.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.max.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.max.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.max.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.u64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .max }
template <typename = void>
__device__ uint64_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_max_t,
  const uint64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint64_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_max_t, const ::cuda::std::uint64_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_max (due to parameter type constraint)
  ::cuda::std::uint64_t __dest;
  asm("multimem.ld_reduce.weak.global.max.u64 %0, [%1];"
      : "=l"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.u64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .max }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ uint64_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_max_t,
  const uint64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::uint64_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_max_t,
  const ::cuda::std::uint64_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_max (due to parameter type constraint)
  ::cuda::std::uint64_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.max.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.max.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.max.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.max.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.max.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.max.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.max.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.max.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.s32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .max }
template <typename = void>
__device__ int32_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_max_t,
  const int32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::int32_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_max_t, const ::cuda::std::int32_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_max (due to parameter type constraint)
  ::cuda::std::int32_t __dest;
  asm("multimem.ld_reduce.weak.global.max.s32 %0, [%1];"
      : "=r"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.s32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .max }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ int32_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_max_t,
  const int32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::int32_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_max_t,
  const ::cuda::std::int32_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_max (due to parameter type constraint)
  ::cuda::std::int32_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.max.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.max.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.max.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.max.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.max.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.max.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.max.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.max.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.s64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .max }
template <typename = void>
__device__ int64_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_max_t,
  const int64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::int64_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_max_t, const ::cuda::std::int64_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_max (due to parameter type constraint)
  ::cuda::std::int64_t __dest;
  asm("multimem.ld_reduce.weak.global.max.s64 %0, [%1];"
      : "=l"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.s64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .max }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ int64_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_max_t,
  const int64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::int64_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_max_t,
  const ::cuda::std::int64_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_max (due to parameter type constraint)
  ::cuda::std::int64_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.max.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.max.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.max.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.max.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.max.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.max.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.max.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.max.s64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.u32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .add }
template <typename = void>
__device__ uint32_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_add_t,
  const uint32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint32_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_add_t, const ::cuda::std::uint32_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  ::cuda::std::uint32_t __dest;
  asm("multimem.ld_reduce.weak.global.add.u32 %0, [%1];"
      : "=r"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.u32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .add }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ uint32_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_add_t,
  const uint32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::uint32_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_add_t,
  const ::cuda::std::uint32_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_add (due to parameter type constraint)
  ::cuda::std::uint32_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.add.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.add.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.add.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.add.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.add.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.add.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.add.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.add.u32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.u64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .add }
template <typename = void>
__device__ uint64_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_add_t,
  const uint64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::uint64_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_add_t, const ::cuda::std::uint64_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  ::cuda::std::uint64_t __dest;
  asm("multimem.ld_reduce.weak.global.add.u64 %0, [%1];"
      : "=l"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.u64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .add }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ uint64_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_add_t,
  const uint64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::uint64_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_add_t,
  const ::cuda::std::uint64_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_add (due to parameter type constraint)
  ::cuda::std::uint64_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.s32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .add }
template <typename = void>
__device__ int32_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_add_t,
  const int32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::int32_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_add_t, const ::cuda::std::int32_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  ::cuda::std::int32_t __dest;
  asm("multimem.ld_reduce.weak.global.add.s32 %0, [%1];"
      : "=r"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.s32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .add }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ int32_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_add_t,
  const int32_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::int32_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_add_t,
  const ::cuda::std::int32_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_add (due to parameter type constraint)
  ::cuda::std::int32_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.add.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.add.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.add.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.add.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.add.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.add.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.add.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.add.s32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.u64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .add }
template <typename = void>
__device__ int64_t multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_add_t,
  const int64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename = void>
_CCCL_DEVICE_API ::cuda::std::int64_t
multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_add_t, const ::cuda::std::int64_t* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  ::cuda::std::int64_t __dest;
  asm("multimem.ld_reduce.weak.global.add.u64 %0, [%1];"
      : "=l"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.u64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .add }
template <cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ int64_t multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_add_t,
  const int64_t* addr);
*/
#if __cccl_ptx_isa >= 810
template <::cuda::ptx::dot_sem _Sem, ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API ::cuda::std::int64_t multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem,
  ::cuda::ptx::scope_t<_Scope> __scope,
  ::cuda::ptx::op_add_t,
  const ::cuda::std::int64_t* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_add (due to parameter type constraint)
  ::cuda::std::int64_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.add.u64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return __dest;
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.b32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .and }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ B32 multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_and_op_t,
  const B32* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API _B32 multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_and_op_t, const _B32* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_and_op (due to parameter type constraint)
  static_assert(sizeof(_B32) == 4, "");
  ::cuda::std::uint32_t __dest;
  asm("multimem.ld_reduce.weak.global.and.b32 %0, [%1];"
      : "=r"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return *reinterpret_cast<_B32*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.b32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .and }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true, cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ B32 multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_and_op_t,
  const B32* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B32,
          ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true,
          ::cuda::ptx::dot_sem _Sem,
          ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API _B32 multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem, ::cuda::ptx::scope_t<_Scope> __scope, ::cuda::ptx::op_and_op_t, const _B32* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_and_op (due to parameter type constraint)
  static_assert(sizeof(_B32) == 4, "");
  ::cuda::std::uint32_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.and.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.and.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.and.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.and.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.and.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.and.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.and.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.and.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return *reinterpret_cast<_B32*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.b32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .or }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ B32 multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_or_op_t,
  const B32* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API _B32 multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_or_op_t, const _B32* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_or_op (due to parameter type constraint)
  static_assert(sizeof(_B32) == 4, "");
  ::cuda::std::uint32_t __dest;
  asm("multimem.ld_reduce.weak.global.or.b32 %0, [%1];"
      : "=r"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return *reinterpret_cast<_B32*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.b32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .or }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true, cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ B32 multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_or_op_t,
  const B32* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B32,
          ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true,
          ::cuda::ptx::dot_sem _Sem,
          ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API _B32 multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem, ::cuda::ptx::scope_t<_Scope> __scope, ::cuda::ptx::op_or_op_t, const _B32* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_or_op (due to parameter type constraint)
  static_assert(sizeof(_B32) == 4, "");
  ::cuda::std::uint32_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.or.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.or.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.or.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.or.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.or.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.or.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.or.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.or.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return *reinterpret_cast<_B32*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.b32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .xor }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ B32 multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_xor_op_t,
  const B32* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API _B32 multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_xor_op_t, const _B32* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_xor_op (due to parameter type constraint)
  static_assert(sizeof(_B32) == 4, "");
  ::cuda::std::uint32_t __dest;
  asm("multimem.ld_reduce.weak.global.xor.b32 %0, [%1];"
      : "=r"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return *reinterpret_cast<_B32*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.b32 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .xor }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true, cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ B32 multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_xor_op_t,
  const B32* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B32,
          ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true,
          ::cuda::ptx::dot_sem _Sem,
          ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API _B32 multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem, ::cuda::ptx::scope_t<_Scope> __scope, ::cuda::ptx::op_xor_op_t, const _B32* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_xor_op (due to parameter type constraint)
  static_assert(sizeof(_B32) == 4, "");
  ::cuda::std::uint32_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.xor.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.xor.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.xor.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.xor.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.xor.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.xor.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.xor.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.xor.b32 %0, [%1];"
        : "=r"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return *reinterpret_cast<_B32*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.b64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .and }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ B64 multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_and_op_t,
  const B64* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API _B64 multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_and_op_t, const _B64* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_and_op (due to parameter type constraint)
  static_assert(sizeof(_B64) == 8, "");
  ::cuda::std::uint64_t __dest;
  asm("multimem.ld_reduce.weak.global.and.b64 %0, [%1];"
      : "=l"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return *reinterpret_cast<_B64*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.b64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .and }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true, cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ B64 multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_and_op_t,
  const B64* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B64,
          ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true,
          ::cuda::ptx::dot_sem _Sem,
          ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API _B64 multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem, ::cuda::ptx::scope_t<_Scope> __scope, ::cuda::ptx::op_and_op_t, const _B64* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_and_op (due to parameter type constraint)
  static_assert(sizeof(_B64) == 8, "");
  ::cuda::std::uint64_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.and.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.and.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.and.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.and.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.and.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.and.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.and.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.and.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return *reinterpret_cast<_B64*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.b64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .or }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ B64 multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_or_op_t,
  const B64* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API _B64 multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_or_op_t, const _B64* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_or_op (due to parameter type constraint)
  static_assert(sizeof(_B64) == 8, "");
  ::cuda::std::uint64_t __dest;
  asm("multimem.ld_reduce.weak.global.or.b64 %0, [%1];"
      : "=l"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return *reinterpret_cast<_B64*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.b64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .or }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true, cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ B64 multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_or_op_t,
  const B64* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B64,
          ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true,
          ::cuda::ptx::dot_sem _Sem,
          ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API _B64 multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem, ::cuda::ptx::scope_t<_Scope> __scope, ::cuda::ptx::op_or_op_t, const _B64* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_or_op (due to parameter type constraint)
  static_assert(sizeof(_B64) == 8, "");
  ::cuda::std::uint64_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.or.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.or.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.or.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.or.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.or.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.or.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.or.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.or.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return *reinterpret_cast<_B64*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.global.op.b64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .weak }
// .op        = { .xor }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ B64 multimem_ld_reduce(
  cuda::ptx::sem_weak_t,
  cuda::ptx::op_xor_op_t,
  const B64* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API _B64 multimem_ld_reduce(::cuda::ptx::sem_weak_t, ::cuda::ptx::op_xor_op_t, const _B64* __addr)
{
  // __sem == sem_weak (due to parameter type constraint)
  // __op == op_xor_op (due to parameter type constraint)
  static_assert(sizeof(_B64) == 8, "");
  ::cuda::std::uint64_t __dest;
  asm("multimem.ld_reduce.weak.global.xor.b64 %0, [%1];"
      : "=l"(__dest)
      : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
      : "memory");
  return *reinterpret_cast<_B64*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

/*
// multimem.ld_reduce.sem.scope.global.op.b64 dest, [addr]; // PTX ISA 81, SM_90
// .sem       = { .relaxed, .acquire }
// .scope     = { .cta, .cluster, .gpu, .sys }
// .op        = { .xor }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true, cuda::ptx::dot_sem Sem, cuda::ptx::dot_scope Scope>
__device__ B64 multimem_ld_reduce(
  cuda::ptx::sem_t<Sem> sem,
  cuda::ptx::scope_t<Scope> scope,
  cuda::ptx::op_xor_op_t,
  const B64* addr);
*/
#if __cccl_ptx_isa >= 810
template <typename _B64,
          ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true,
          ::cuda::ptx::dot_sem _Sem,
          ::cuda::ptx::dot_scope _Scope>
_CCCL_DEVICE_API _B64 multimem_ld_reduce(
  ::cuda::ptx::sem_t<_Sem> __sem, ::cuda::ptx::scope_t<_Scope> __scope, ::cuda::ptx::op_xor_op_t, const _B64* __addr)
{
  static_assert(__sem == ::cuda::ptx::sem_relaxed || __sem == ::cuda::ptx::sem_acquire, "");
  static_assert(__scope == ::cuda::ptx::scope_cta || __scope == ::cuda::ptx::scope_cluster
                  || __scope == ::cuda::ptx::scope_gpu || __scope == ::cuda::ptx::scope_sys,
                "");
  // __op == op_xor_op (due to parameter type constraint)
  static_assert(sizeof(_B64) == 8, "");
  ::cuda::std::uint64_t __dest;
  if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.relaxed.cta.global.xor.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.relaxed.cluster.global.xor.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.relaxed.gpu.global.xor.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_relaxed && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.relaxed.sys.global.xor.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cta)
  {
    asm("multimem.ld_reduce.acquire.cta.global.xor.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_cluster)
  {
    asm("multimem.ld_reduce.acquire.cluster.global.xor.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_gpu)
  {
    asm("multimem.ld_reduce.acquire.gpu.global.xor.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  else if constexpr (__sem == ::cuda::ptx::sem_acquire && __scope == ::cuda::ptx::scope_sys)
  {
    asm("multimem.ld_reduce.acquire.sys.global.xor.b64 %0, [%1];"
        : "=l"(__dest)
        : "l"(::cuda::ptx::__as_ptr_gmem(__addr))
        : "memory");
  }
  return *reinterpret_cast<_B64*>(&__dest);
}
#endif // __cccl_ptx_isa >= 810

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_MULTIMEM_LD_REDUCE_H_
