// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_APPLYPRIORITY_ASYNC_BULK_H_
#define _CUDA_PTX_GENERATED_APPLYPRIORITY_ASYNC_BULK_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// applypriority.async.bulk.global.bulk_group.L2::evict_normal [srcMem], size; // PTX ISA 94, SM_107a, SM_107f
template <typename = void>
__device__ void applypriority_async_bulk_L2_evict_normal(
  void* srcMem,
  uint32_t size);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void applypriority_async_bulk_L2_evict_normal(void* __srcMem, ::cuda::std::uint32_t __size)
{
  asm volatile("applypriority.async.bulk.global.bulk_group.L2::evict_normal [%0], %1;"
               :
               : "l"(::cuda::ptx::__as_ptr_gmem(__srcMem)), "r"(__size)
               : "memory");
}
#endif // __cccl_ptx_isa >= 940

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_APPLYPRIORITY_ASYNC_BULK_H_
