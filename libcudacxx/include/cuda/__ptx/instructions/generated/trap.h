// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_TRAP_H_
#define _CUDA_PTX_GENERATED_TRAP_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// trap; // PTX ISA 10, SM_50
template <typename = void>
__device__ void trap();
*/
#if __cccl_ptx_isa >= 100
template <typename = void>
_CCCL_DEVICE_API void trap()
{
  asm volatile("trap;" : : :);
}
#endif // __cccl_ptx_isa >= 100

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_TRAP_H_
