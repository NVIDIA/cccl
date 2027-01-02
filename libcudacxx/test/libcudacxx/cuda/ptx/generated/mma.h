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

__global__ void test_mma(void** fn_ptr)
{
#if __cccl_ptx_isa >= 700
  NV_IF_TARGET(
    NV_PROVIDES_SM_80,
    (
        // mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(double (&d_reg)[2], const double (&)[1], const double (&)[1], const double (&)[2])>(
            cuda::ptx::mma_m8n8k4));));
#endif // __cccl_ptx_isa >= 700

#if __cccl_ptx_isa >= 780
  NV_IF_TARGET(
    NV_PROVIDES_SM_90,
    (
        // mma.sync.aligned.m16n8k4.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(double (&d_reg)[4], const double (&)[2], const double (&)[1], const double (&)[4])>(
            cuda::ptx::mma_m16n8k4));));
#endif // __cccl_ptx_isa >= 780

#if __cccl_ptx_isa >= 780
  NV_IF_TARGET(
    NV_PROVIDES_SM_90,
    (
        // mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(double (&d_reg)[4], const double (&)[4], const double (&)[2], const double (&)[4])>(
            cuda::ptx::mma_m16n8k8));));
#endif // __cccl_ptx_isa >= 780

#if __cccl_ptx_isa >= 780
  NV_IF_TARGET(
    NV_PROVIDES_SM_90,
    (
        // mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg;
        * fn_ptr++ = reinterpret_cast<void*>(
          static_cast<void (*)(double (&d_reg)[4], const double (&)[8], const double (&)[4], const double (&)[4])>(
            cuda::ptx::mma_m16n8k16));));
#endif // __cccl_ptx_isa >= 780
}

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
