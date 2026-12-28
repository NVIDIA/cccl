// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_TCGEN05_ALLOC_H_
#define _CUDA_PTX_GENERATED_TCGEN05_ALLOC_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// tcgen05.alloc.cta_group.sync.aligned.shared::cta.b32 [dst], nCols; // PTX ISA 86, SM_100a, SM_100f, SM_103a, SM_103f,
SM_107a, SM_107f, SM_110a, SM_110f
// .cta_group = { .cta_group::1, .cta_group::2 }
template <cuda::ptx::dot_cta_group Cta_Group>
__device__ void tcgen05_alloc(
  cuda::ptx::cta_group_t<Cta_Group> cta_group,
  uint32_t* dst,
  const uint32_t& nCols);
*/
#if __cccl_ptx_isa >= 860
template <::cuda::ptx::dot_cta_group _Cta_Group>
_CCCL_DEVICE_API void tcgen05_alloc(
  ::cuda::ptx::cta_group_t<_Cta_Group> __cta_group, ::cuda::std::uint32_t* __dst, const ::cuda::std::uint32_t& __nCols)
{
  static_assert(__cta_group == ::cuda::ptx::cta_group_1 || __cta_group == ::cuda::ptx::cta_group_2, "");
  if constexpr (__cta_group == ::cuda::ptx::cta_group_1)
  {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(::cuda::ptx::__as_ptr_smem(__dst)), "r"(__nCols)
                 : "memory");
  }
  else if constexpr (__cta_group == ::cuda::ptx::cta_group_2)
  {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(::cuda::ptx::__as_ptr_smem(__dst)), "r"(__nCols)
                 : "memory");
  }
}
#endif // __cccl_ptx_isa >= 860

/*
// tcgen05.dealloc.cta_group.sync.aligned.b32 taddr, nCols; // PTX ISA 86, SM_100a, SM_100f, SM_103a, SM_103f, SM_107a,
SM_107f, SM_110a, SM_110f
// .cta_group = { .cta_group::1, .cta_group::2 }
template <cuda::ptx::dot_cta_group Cta_Group>
__device__ void tcgen05_dealloc(
  cuda::ptx::cta_group_t<Cta_Group> cta_group,
  uint32_t taddr,
  const uint32_t& nCols);
*/
#if __cccl_ptx_isa >= 860
template <::cuda::ptx::dot_cta_group _Cta_Group>
_CCCL_DEVICE_API void tcgen05_dealloc(
  ::cuda::ptx::cta_group_t<_Cta_Group> __cta_group, ::cuda::std::uint32_t __taddr, const ::cuda::std::uint32_t& __nCols)
{
  static_assert(__cta_group == ::cuda::ptx::cta_group_1 || __cta_group == ::cuda::ptx::cta_group_2, "");
  if constexpr (__cta_group == ::cuda::ptx::cta_group_1)
  {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" : : "r"(__taddr), "r"(__nCols) : "memory");
  }
  else if constexpr (__cta_group == ::cuda::ptx::cta_group_2)
  {
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" : : "r"(__taddr), "r"(__nCols) : "memory");
  }
}
#endif // __cccl_ptx_isa >= 860

/*
// tcgen05.alloc.exclusive.cta_group.sync.aligned.shared::cta.b32 [dst], nCols; // PTX ISA 94, SM_100a, SM_100f,
SM_103a, SM_103f, SM_107a, SM_107f, SM_110a, SM_110f
// .cta_group = { .cta_group::1, .cta_group::2 }
template <cuda::ptx::dot_cta_group Cta_Group>
__device__ void tcgen05_alloc_exclusive(
  cuda::ptx::cta_group_t<Cta_Group> cta_group,
  uint32_t* dst,
  const uint32_t& nCols);
*/
#if __cccl_ptx_isa >= 940
template <::cuda::ptx::dot_cta_group _Cta_Group>
_CCCL_DEVICE_API void tcgen05_alloc_exclusive(
  ::cuda::ptx::cta_group_t<_Cta_Group> __cta_group, ::cuda::std::uint32_t* __dst, const ::cuda::std::uint32_t& __nCols)
{
  static_assert(__cta_group == ::cuda::ptx::cta_group_1 || __cta_group == ::cuda::ptx::cta_group_2, "");
  if constexpr (__cta_group == ::cuda::ptx::cta_group_1)
  {
    asm volatile("tcgen05.alloc.exclusive.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(::cuda::ptx::__as_ptr_smem(__dst)), "r"(__nCols)
                 : "memory");
  }
  else if constexpr (__cta_group == ::cuda::ptx::cta_group_2)
  {
    asm volatile("tcgen05.alloc.exclusive.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
                 :
                 : "r"(::cuda::ptx::__as_ptr_smem(__dst)), "r"(__nCols)
                 : "memory");
  }
}
#endif // __cccl_ptx_isa >= 940

/*
// tcgen05.dealloc.exclusive.cta_group.sync.aligned.b32 taddr, nCols; // PTX ISA 94, SM_100a, SM_100f, SM_103a, SM_103f,
SM_107a, SM_107f, SM_110a, SM_110f
// .cta_group = { .cta_group::1, .cta_group::2 }
template <cuda::ptx::dot_cta_group Cta_Group>
__device__ void tcgen05_dealloc_exclusive(
  cuda::ptx::cta_group_t<Cta_Group> cta_group,
  uint32_t taddr,
  const uint32_t& nCols);
*/
#if __cccl_ptx_isa >= 940
template <::cuda::ptx::dot_cta_group _Cta_Group>
_CCCL_DEVICE_API void tcgen05_dealloc_exclusive(
  ::cuda::ptx::cta_group_t<_Cta_Group> __cta_group, ::cuda::std::uint32_t __taddr, const ::cuda::std::uint32_t& __nCols)
{
  static_assert(__cta_group == ::cuda::ptx::cta_group_1 || __cta_group == ::cuda::ptx::cta_group_2, "");
  if constexpr (__cta_group == ::cuda::ptx::cta_group_1)
  {
    asm volatile("tcgen05.dealloc.exclusive.cta_group::1.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(__taddr), "r"(__nCols)
                 : "memory");
  }
  else if constexpr (__cta_group == ::cuda::ptx::cta_group_2)
  {
    asm volatile("tcgen05.dealloc.exclusive.cta_group::2.sync.aligned.b32 %0, %1;"
                 :
                 : "r"(__taddr), "r"(__nCols)
                 : "memory");
  }
}
#endif // __cccl_ptx_isa >= 940

/*
// tcgen05.relinquish_alloc_permit.cta_group.sync.aligned; // PTX ISA 86, SM_100a, SM_100f, SM_103a, SM_103f, SM_107a,
SM_107f, SM_110a, SM_110f
// .cta_group = { .cta_group::1, .cta_group::2 }
template <cuda::ptx::dot_cta_group Cta_Group>
__device__ void tcgen05_relinquish_alloc_permit(
  cuda::ptx::cta_group_t<Cta_Group> cta_group);
*/
#if __cccl_ptx_isa >= 860
template <::cuda::ptx::dot_cta_group _Cta_Group>
_CCCL_DEVICE_API void tcgen05_relinquish_alloc_permit(::cuda::ptx::cta_group_t<_Cta_Group> __cta_group)
{
  static_assert(__cta_group == ::cuda::ptx::cta_group_1 || __cta_group == ::cuda::ptx::cta_group_2, "");
  if constexpr (__cta_group == ::cuda::ptx::cta_group_1)
  {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" : : : "memory");
  }
  else if constexpr (__cta_group == ::cuda::ptx::cta_group_2)
  {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" : : : "memory");
  }
}
#endif // __cccl_ptx_isa >= 860

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_TCGEN05_ALLOC_H_
