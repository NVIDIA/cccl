// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_MBARRIER_INIT_H_
#define _CUDA_PTX_GENERATED_MBARRIER_INIT_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// mbarrier.init.shared.b64 [addr], count; // PTX ISA 70, SM_80
template <typename = void>
__device__ void mbarrier_init(
  uint64_t* addr,
  const uint32_t& count);
*/
#if __cccl_ptx_isa >= 700
template <typename = void>
_CCCL_DEVICE_API void mbarrier_init(::cuda::std::uint64_t* __addr, const ::cuda::std::uint32_t& __count)
{
  asm("mbarrier.init.shared.b64 [%0], %1;" : : "r"(::cuda::ptx::__as_ptr_smem(__addr)), "r"(__count) : "memory");
}
#endif // __cccl_ptx_isa >= 700

/*
// mbarrier.init.layout.shared.b64 [addr], count; // PTX ISA 94, SM_90
// .layout    = { .layout::v0, .layout::v1 }
template <cuda::ptx::dot_layout Layout>
__device__ void mbarrier_init(
  cuda::ptx::layout_t<Layout> layout,
  uint64_t* addr,
  const uint32_t& count);
*/
#if __cccl_ptx_isa >= 940
template <::cuda::ptx::dot_layout _Layout>
_CCCL_DEVICE_API void mbarrier_init(
  ::cuda::ptx::layout_t<_Layout> __layout, ::cuda::std::uint64_t* __addr, const ::cuda::std::uint32_t& __count)
{
  static_assert(__layout == ::cuda::ptx::layout_v0 || __layout == ::cuda::ptx::layout_v1, "");
  if constexpr (__layout == ::cuda::ptx::layout_v0)
  {
    asm("mbarrier.init.layout::v0.shared.b64 [%0], %1;"
        :
        : "r"(::cuda::ptx::__as_ptr_smem(__addr)), "r"(__count)
        : "memory");
  }
  else if constexpr (__layout == ::cuda::ptx::layout_v1)
  {
    asm("mbarrier.init.layout::v1.shared.b64 [%0], %1;"
        :
        : "r"(::cuda::ptx::__as_ptr_smem(__addr)), "r"(__count)
        : "memory");
  }
}
#endif // __cccl_ptx_isa >= 940

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_MBARRIER_INIT_H_
