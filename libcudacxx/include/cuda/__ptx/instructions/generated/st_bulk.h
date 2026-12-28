// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_ST_BULK_H_
#define _CUDA_PTX_GENERATED_ST_BULK_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// st.bulk.weak.shared::cta [addr], size, initval; // PTX ISA 86, SM_100
template <int N32 = 0>
__device__ void st_bulk(
  void* addr,
  uint64_t size,
  cuda::ptx::n32_t<N32> initval = cuda::ptx::n32_t<N32>{});
*/
#if __cccl_ptx_isa >= 860
template <int _N32 = 0>
_CCCL_DEVICE_API void
st_bulk(void* __addr, ::cuda::std::uint64_t __size, ::cuda::ptx::n32_t<_N32> __initval = ::cuda::ptx::n32_t<_N32>{})
{
  asm("st.bulk.weak.shared::cta [%0], %1, %2;"
      :
      : "r"(::cuda::ptx::__as_ptr_smem(__addr)), "l"(__size), "n"(__initval.value)
      : "memory");
}
#endif // __cccl_ptx_isa >= 860

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_ST_BULK_H_
