// This file was automatically generated. Do not edit.

// We use a special strategy to force the generation of the PTX. This is mainly
// a fight against dead-code-elimination in the NVVM layer.
//
// The reason we need this strategy is because certain older versions of ptxas
// segfault when a non-sensical sequence of PTX is generated. So instead, we try
// to force the instantiation and compilation to PTX of all the overloads of the
// PTX wrapping functions.
//
// We do this by writing a function pointer of each overload to the kernel
// parameter `fn_ptr`.
//
// Because `fn_ptr` is possibly visible outside this translation unit, the
// compiler must compile all the functions which are stored.

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

__global__ void test_cp_async_bulk_wait_group(void** fn_ptr)
{
#if __cccl_ptx_isa >= 800
  NV_IF_TARGET(NV_PROVIDES_SM_90,
               (
                   // cp.async.bulk.wait_group N;
                   * fn_ptr++ = reinterpret_cast<void*>(
                     static_cast<void (*)(cuda::ptx::n32_t<0>)>(cuda::ptx::cp_async_bulk_wait_group));));
#endif // __cccl_ptx_isa >= 800

#if __cccl_ptx_isa >= 800
  NV_IF_TARGET(NV_PROVIDES_SM_90,
               (
                   // cp.async.bulk.wait_group.read N;
                   * fn_ptr++ = reinterpret_cast<void*>(
                     static_cast<void (*)(cuda::ptx::n32_t<0>)>(cuda::ptx::cp_async_bulk_wait_group_read));));
#endif // __cccl_ptx_isa >= 800

#if __cccl_ptx_isa >= 950
  NV_IF_TARGET(NV_PROVIDES_SM_90,
               (
                   // cp.async.bulk.wait_group.sync_restrict::proxy::async N;
                   * fn_ptr++ = reinterpret_cast<void*>(static_cast<void (*)(cuda::ptx::n32_t<0>)>(
                     cuda::ptx::cp_async_bulk_wait_group_sync_restrict_proxy_async));));
#endif // __cccl_ptx_isa >= 950
}

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
