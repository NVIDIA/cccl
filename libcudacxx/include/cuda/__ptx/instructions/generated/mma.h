// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_MMA_H_
#define _CUDA_PTX_GENERATED_MMA_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg; // PTX ISA 70, SM_80
template <typename = void>
__device__ void mma_m8n8k4(
  double (&d_reg)[2],
  const double (&a_reg)[1],
  const double (&b_reg)[1],
  const double (&c_reg)[2]);
*/
#if __cccl_ptx_isa >= 700
template <typename = void>
_CCCL_DEVICE_API void
mma_m8n8k4(double (&__d_reg)[2], const double (&__a_reg)[1], const double (&__b_reg)[1], const double (&__c_reg)[2])
{
  asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0, %1}, {%2}, {%3}, {%4, %5};"
      : "=d"(__d_reg[0]), "=d"(__d_reg[1])
      : "d"(__a_reg[0]), "d"(__b_reg[0]), "d"(__c_reg[0]), "d"(__c_reg[1])
      :);
}
#endif // __cccl_ptx_isa >= 700

/*
// mma.sync.aligned.m16n8k4.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg; // PTX ISA 78, SM_90
template <typename = void>
__device__ void mma_m16n8k4(
  double (&d_reg)[4],
  const double (&a_reg)[2],
  const double (&b_reg)[1],
  const double (&c_reg)[4]);
*/
#if __cccl_ptx_isa >= 780
template <typename = void>
_CCCL_DEVICE_API void
mma_m16n8k4(double (&__d_reg)[4], const double (&__a_reg)[2], const double (&__b_reg)[1], const double (&__c_reg)[4])
{
  asm("mma.sync.aligned.m16n8k4.row.col.f64.f64.f64.f64 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"
      : "=d"(__d_reg[0]), "=d"(__d_reg[1]), "=d"(__d_reg[2]), "=d"(__d_reg[3])
      : "d"(__a_reg[0]),
        "d"(__a_reg[1]),
        "d"(__b_reg[0]),
        "d"(__c_reg[0]),
        "d"(__c_reg[1]),
        "d"(__c_reg[2]),
        "d"(__c_reg[3])
      :);
}
#endif // __cccl_ptx_isa >= 780

/*
// mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg; // PTX ISA 78, SM_90
template <typename = void>
__device__ void mma_m16n8k8(
  double (&d_reg)[4],
  const double (&a_reg)[4],
  const double (&b_reg)[2],
  const double (&c_reg)[4]);
*/
#if __cccl_ptx_isa >= 780
template <typename = void>
_CCCL_DEVICE_API void
mma_m16n8k8(double (&__d_reg)[4], const double (&__a_reg)[4], const double (&__b_reg)[2], const double (&__c_reg)[4])
{
  asm("mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, "
      "%13};"
      : "=d"(__d_reg[0]), "=d"(__d_reg[1]), "=d"(__d_reg[2]), "=d"(__d_reg[3])
      : "d"(__a_reg[0]),
        "d"(__a_reg[1]),
        "d"(__a_reg[2]),
        "d"(__a_reg[3]),
        "d"(__b_reg[0]),
        "d"(__b_reg[1]),
        "d"(__c_reg[0]),
        "d"(__c_reg[1]),
        "d"(__c_reg[2]),
        "d"(__c_reg[3])
      :);
}
#endif // __cccl_ptx_isa >= 780

/*
// mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 d_reg, a_reg, b_reg, c_reg; // PTX ISA 78, SM_90
template <typename = void>
__device__ void mma_m16n8k16(
  double (&d_reg)[4],
  const double (&a_reg)[8],
  const double (&b_reg)[4],
  const double (&c_reg)[4]);
*/
#if __cccl_ptx_isa >= 780
template <typename = void>
_CCCL_DEVICE_API void
mma_m16n8k16(double (&__d_reg)[4], const double (&__a_reg)[8], const double (&__b_reg)[4], const double (&__c_reg)[4])
{
  asm("mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 {%0, %1, %2, %3}, {%4, %5, %6, %7, %8, %9, %10, %11}, {%12, "
      "%13, %14, %15}, {%16, %17, %18, %19};"
      : "=d"(__d_reg[0]), "=d"(__d_reg[1]), "=d"(__d_reg[2]), "=d"(__d_reg[3])
      : "d"(__a_reg[0]),
        "d"(__a_reg[1]),
        "d"(__a_reg[2]),
        "d"(__a_reg[3]),
        "d"(__a_reg[4]),
        "d"(__a_reg[5]),
        "d"(__a_reg[6]),
        "d"(__a_reg[7]),
        "d"(__b_reg[0]),
        "d"(__b_reg[1]),
        "d"(__b_reg[2]),
        "d"(__b_reg[3]),
        "d"(__c_reg[0]),
        "d"(__c_reg[1]),
        "d"(__c_reg[2]),
        "d"(__c_reg[3])
      :);
}
#endif // __cccl_ptx_isa >= 780

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_MMA_H_
