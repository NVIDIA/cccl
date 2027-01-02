// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_FABRIC_SUBMIT_H_
#define _CUDA_PTX_GENERATED_FABRIC_SUBMIT_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// fabric.submit; // PTX ISA 93, SM_100
template <typename = void>
__device__ void fabric_submit();
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_submit()
{
  asm volatile("fabric.submit;" : : : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.submit.op_restrict::fetching; // PTX ISA 93, SM_100
template <typename = void>
__device__ void fabric_submit_op_restrict_fetching();
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_submit_op_restrict_fetching()
{
  asm volatile("fabric.submit.op_restrict::fetching;" : : : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.submit.commit_group; // PTX ISA 95, SM_100
template <typename = void>
__device__ void fabric_submit_commit_group();
*/
#if __cccl_ptx_isa >= 950
template <typename = void>
_CCCL_DEVICE_API void fabric_submit_commit_group()
{
  asm volatile("fabric.submit.commit_group;" : : :);
}
#endif // __cccl_ptx_isa >= 950

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_FABRIC_SUBMIT_H_
