// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_FENCE_PROXY_ASYNC_H_
#define _CUDA_PTX_GENERATED_FENCE_PROXY_ASYNC_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// fence.proxy.async; // 5. PTX ISA 80, SM_90
template <typename = void>
__device__ void fence_proxy_async();
*/
#if __cccl_ptx_isa >= 800
template <typename = void>
_CCCL_DEVICE_API void fence_proxy_async()
{
  asm volatile("fence.proxy.async; // 5." : : : "memory");
}
#endif // __cccl_ptx_isa >= 800

/*
// fence.proxy.async.space; // 6. PTX ISA 80, SM_90
// .space     = { .global, .shared::cluster, .shared::cta }
template <cuda::ptx::dot_space Space>
__device__ void fence_proxy_async(
  cuda::ptx::space_t<Space> space);
*/
#if __cccl_ptx_isa >= 800
template <::cuda::ptx::dot_space _Space>
_CCCL_DEVICE_API void fence_proxy_async(::cuda::ptx::space_t<_Space> __space)
{
  static_assert(__space == ::cuda::ptx::space_global || __space == ::cuda::ptx::space_cluster
                  || __space == ::cuda::ptx::space_shared,
                "");
  if constexpr (__space == ::cuda::ptx::space_global)
  {
    asm volatile("fence.proxy.async.global; // 6." : : : "memory");
  }
  else if constexpr (__space == ::cuda::ptx::space_cluster)
  {
    asm volatile("fence.proxy.async.shared::cluster; // 6." : : : "memory");
  }
  else if constexpr (__space == ::cuda::ptx::space_shared)
  {
    asm volatile("fence.proxy.async.shared::cta; // 6." : : : "memory");
  }
}
#endif // __cccl_ptx_isa >= 800

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_FENCE_PROXY_ASYNC_H_
