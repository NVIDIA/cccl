// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_SETMAXNREG_H_
#define _CUDA_PTX_GENERATED_SETMAXNREG_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// setmaxnreg.inc.sync.aligned.u32 imm_reg_count; // PTX ISA 80, SM_90a, SM_100a, SM_100f, SM_103a, SM_103f, SM_107a,
SM_107f, SM_110a, SM_110f, SM_120a, SM_120f, SM_121a, SM_121f template <int N32 = 32>
__device__ void setmaxnreg_inc(
  cuda::ptx::n32_t<N32> imm_reg_count = cuda::ptx::n32_t<N32>{});
*/
#if __cccl_ptx_isa >= 800
template <int _N32 = 32>
_CCCL_DEVICE_API void setmaxnreg_inc(::cuda::ptx::n32_t<_N32> __imm_reg_count = ::cuda::ptx::n32_t<_N32>{})
{
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" : : "n"(__imm_reg_count.value) :);
}
#endif // __cccl_ptx_isa >= 800

/*
// setmaxnreg.dec.sync.aligned.u32 imm_reg_count; // PTX ISA 80, SM_90a, SM_100a, SM_100f, SM_103a, SM_103f, SM_107a,
SM_107f, SM_110a, SM_110f, SM_120a, SM_120f, SM_121a, SM_121f template <int N32 = 32>
__device__ void setmaxnreg_dec(
  cuda::ptx::n32_t<N32> imm_reg_count = cuda::ptx::n32_t<N32>{});
*/
#if __cccl_ptx_isa >= 800
template <int _N32 = 32>
_CCCL_DEVICE_API void setmaxnreg_dec(::cuda::ptx::n32_t<_N32> __imm_reg_count = ::cuda::ptx::n32_t<_N32>{})
{
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" : : "n"(__imm_reg_count.value) :);
}
#endif // __cccl_ptx_isa >= 800

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_SETMAXNREG_H_
