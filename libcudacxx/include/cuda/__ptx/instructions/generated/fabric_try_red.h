// This file was automatically generated. Do not edit.

#ifndef _CUDA_PTX_GENERATED_FABRIC_TRY_RED_H_
#define _CUDA_PTX_GENERATED_FABRIC_TRY_RED_H_

// NOLINTBEGIN(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init)

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b32 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .and }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red(
  cuda::ptx::op_and_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_and_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_and_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.and.b32 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .and }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_and_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_and_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_and_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "and.b32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b32 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .and }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_and_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_and_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_and_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.and."
      "b32 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .and }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_and_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_and_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_and_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.and.b32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b32 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .xor }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red(
  cuda::ptx::op_xor_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_xor_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_xor_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.xor.b32 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .xor }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_xor_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_xor_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_xor_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "xor.b32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b32 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .xor }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_xor_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_xor_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_xor_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.xor."
      "b32 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .xor }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_xor_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_xor_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_xor_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.xor.b32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b32 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .or }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red(
  cuda::ptx::op_or_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_or_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_or_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.or.b32 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .or }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_or_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_or_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_or_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "or.b32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b32 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .or }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_or_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_or_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_or_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.or."
      "b32 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .or }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B32, enable_if_t<sizeof(B32) == 4, bool> = true>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_or_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B32* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B32, ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_or_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B32* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_or_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.or.b32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b64 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .and }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red(
  cuda::ptx::op_and_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_and_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_and_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.and.b64 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .and }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_and_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_and_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_and_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "and.b64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b64 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .and }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_and_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_and_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_and_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.and."
      "b64 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .and }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_and_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_and_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_and_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.and.b64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b64 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .xor }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red(
  cuda::ptx::op_xor_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_xor_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_xor_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.xor.b64 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .xor }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_xor_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_xor_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_xor_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "xor.b64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b64 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .xor }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_xor_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_xor_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_xor_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.xor."
      "b64 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .xor }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_xor_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_xor_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_xor_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.xor.b64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b64 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .or }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red(
  cuda::ptx::op_or_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_or_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_or_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.or.b64 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .or }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_or_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_or_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_or_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "or.b64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.b64 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .or }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_or_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_or_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_or_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.or."
      "b64 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.b64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .or }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename B64, enable_if_t<sizeof(B64) == 8, bool> = true>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_or_op_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B64* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename _B64, ::cuda::std::enable_if_t<sizeof(_B64) == 8, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_or_op_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B64* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_or_op (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.or.b64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u32 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.u32 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "min.u32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u32 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min."
      "u32 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.min.u32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u32 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.u32 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "max.u32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u32 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max."
      "u32 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.max.u32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.s32 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.s32 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.s32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "min.s32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.s32 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min."
      "s32 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.s32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.min.s32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.s32 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.s32 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.s32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "max.s32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.s32 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max."
      "s32 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.s32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.max.s32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u64 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.u64 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "min.u64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u64 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min."
      "u64 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.min.u64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u64 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.u64 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "max.u64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u64 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max."
      "u64 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.max.u64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.s64 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.s64 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.s64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "min.s64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.s64 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min."
      "s64 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.s64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.min.s64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.s64 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.s64 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.s64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "max.s64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.s64 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max."
      "s64 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.s64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.max.s64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f16 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.f16 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.f16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "min.f16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f16 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min."
      "f16 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.f16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.min.f16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f16 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.f16 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.f16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "max.f16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f16 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max."
      "f16 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.f16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.max.f16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.bf16 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min.bf16 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.bf16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "min.bf16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.bf16 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.min."
      "bf16 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
//
fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.bf16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .min }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_min_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_min_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_min (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.min.bf16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.bf16 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max.bf16 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.bf16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "max.bf16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.bf16 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.max."
      "bf16 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
//
fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.bf16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .max }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_max_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_max_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_max (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.max.bf16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u32 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.u32 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "add.u32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u32 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add."
      "u32 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint32_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint32_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.add.u32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u64 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.u64 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "add.u64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.u64 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add."
      "u64 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.u64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const uint64_t* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::uint64_t* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.add.u64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f16 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.f16 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.f16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "add.f16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f16 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add."
      "f16 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVFP16()
/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.f16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __half* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__half* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.add.f16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.bf16 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.bf16 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.bf16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "add.bf16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.bf16 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add."
      "bf16 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

#if _LIBCUDACXX_HAS_NVBF16()
/*
//
fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.bf16
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const __nv_bfloat16* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#  if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::__nv_bfloat16* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.add.bf16 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#  endif // __cccl_ptx_isa >= 930
#endif // _LIBCUDACXX_HAS_NVBF16()

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f32 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const float* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const float* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.f32 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.f32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const float* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const float* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "add.f32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f32 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const float* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const float* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add."
      "f32 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.f32
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const float* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const float* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.add.f32 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f64 [dstLeId, dstDataOff],
[srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const double* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const double* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.f64 [%0, "
      "%1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.f64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const double* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const double* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.relaxed.sys."
      "add.f64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.sem.scope.op.f64 [dstLeId,
dstDataOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const double* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const double* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add."
      "f64 [%0, %1], [%2], %3, [%4];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
// fabric.try_red.async.multimem.src.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.sem.scope.op.f64
[dstLeId, dstDataOff, dstCounterOff], [srcMem], size, [smem_bar]; // PTX ISA 93, SM_100
// .op        = { .add }
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
template <typename = void>
__device__ void fabric_try_red_multimem_counted(
  cuda::ptx::op_add_t,
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const double* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 930
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_multimem_counted(
  ::cuda::ptx::op_add_t,
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const double* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __op == op_add (due to parameter type constraint)
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  asm("fabric.try_red.async.multimem.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes."
      "relaxed.sys.add.f64 [%0, %1, %2], [%3], %4, [%5];"
      :
      : "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 930

/*
//
fabric.try_red.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int32_t (&tensorCoords)[1],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int32_t (&__tensorCoords)[1],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::"
      "global_address.relaxed.sys.add [%0, %1, %2, {%3}], [%4], %5, [%6];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(__tensorCoords[0]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a,
SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor_counted(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int32_t (&tensorCoords)[1],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor_counted(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int32_t (&__tensorCoords)[1],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::"
      "bytes.override::global_address.relaxed.sys.add [%0, %1, %2, %3, {%4}], [%5], %6, [%7];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(__tensorCoords[0]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor_multimem(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int32_t (&tensorCoords)[1],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int32_t (&__tensorCoords)[1],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "override::global_address.relaxed.sys.add [%0, %1, %2, {%3}], [%4], %5, [%6];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(__tensorCoords[0]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a,
SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor_multimem_counted(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int32_t (&tensorCoords)[1],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem_counted(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int32_t (&__tensorCoords)[1],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "counted::bytes.override::global_address.relaxed.sys.add [%0, %1, %2, %3, {%4}], [%5], %6, [%7];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(__tensorCoords[0]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94,
SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
__device__ void fabric_try_red_tensor_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B16 (&tensorSizeToOverride)[1],
  const int32_t (&tensorCoords)[1],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16, ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B16 (&__tensorSizeToOverride)[1],
  const ::cuda::std::int32_t (&__tensorCoords)[1],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  asm("fabric.try_red.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::"
      "global_address.override::global_dim.relaxed.sys.add [%0, %1, %2, {%3}, {%4}], [%5], %6, [%7];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
        "r"(__tensorCoords[0]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX
ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
__device__ void fabric_try_red_tensor_counted_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B16 (&tensorSizeToOverride)[1],
  const int32_t (&tensorCoords)[1],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16, ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_counted_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B16 (&__tensorSizeToOverride)[1],
  const ::cuda::std::int32_t (&__tensorCoords)[1],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  asm(
    "fabric.try_red.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::"
    "bytes.override::global_address.override::global_dim.relaxed.sys.add [%0, %1, %2, %3, {%4}, {%5}], [%6], %7, [%8];"
    :
    : "l"(__tensorMap),
      "r"(__dstLeId),
      "l"(__dstDataOff),
      "l"(__dstCounterOff),
      "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
      "r"(__tensorCoords[0]),
      "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
      "r"(__size),
      "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
    : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94,
SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
__device__ void fabric_try_red_tensor_multimem_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B16 (&tensorSizeToOverride)[1],
  const int32_t (&tensorCoords)[1],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16, ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B16 (&__tensorSizeToOverride)[1],
  const ::cuda::std::int32_t (&__tensorCoords)[1],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  asm("fabric.try_red.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "override::global_address.override::global_dim.relaxed.sys.add [%0, %1, %2, {%3}, {%4}], [%5], %6, [%7];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
        "r"(__tensorCoords[0]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.1d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX
ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true>
__device__ void fabric_try_red_tensor_multimem_counted_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B16 (&tensorSizeToOverride)[1],
  const int32_t (&tensorCoords)[1],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16, ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem_counted_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B16 (&__tensorSizeToOverride)[1],
  const ::cuda::std::int32_t (&__tensorCoords)[1],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  asm("fabric.try_red.async.tensor.multimem.1d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "counted::bytes.override::global_address.override::global_dim.relaxed.sys.add [%0, %1, %2, %3, {%4}, {%5}], "
      "[%6], %7, [%8];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
        "r"(__tensorCoords[0]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int32_t (&tensorCoords)[2],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int32_t (&__tensorCoords)[2],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::"
      "global_address.relaxed.sys.add [%0, %1, %2, {%3, %4}], [%5], %6, [%7];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a,
SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor_counted(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int32_t (&tensorCoords)[2],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor_counted(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int32_t (&__tensorCoords)[2],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::"
      "bytes.override::global_address.relaxed.sys.add [%0, %1, %2, %3, {%4, %5}], [%6], %7, [%8];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor_multimem(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int32_t (&tensorCoords)[2],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int32_t (&__tensorCoords)[2],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "override::global_address.relaxed.sys.add [%0, %1, %2, {%3, %4}], [%5], %6, [%7];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a,
SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor_multimem_counted(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int32_t (&tensorCoords)[2],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem_counted(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int32_t (&__tensorCoords)[2],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "counted::bytes.override::global_address.relaxed.sys.add [%0, %1, %2, %3, {%4, %5}], [%6], %7, [%8];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride,
tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> =
true>
__device__ void fabric_try_red_tensor_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B16 (&tensorSizeToOverride)[2],
  const B32 (&tensorLowerStrideToOverride)[1],
  const B16& tensorUpperStrideToOverride,
  const int32_t (&tensorCoords)[2],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16,
          ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true,
          typename _B32,
          ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B16 (&__tensorSizeToOverride)[2],
  const _B32 (&__tensorLowerStrideToOverride)[1],
  const _B16& __tensorUpperStrideToOverride,
  const ::cuda::std::int32_t (&__tensorCoords)[2],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  static_assert(sizeof(_B32) == 4, "");
  static_assert(sizeof(_B16) == 2, "");
  asm("fabric.try_red.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::"
      "global_address.override::global_dim_stride.relaxed.sys.add [%0, %1, %2, {%3, %4}, {%5}, %6, {%7, %8}], [%9], "
      "%10, [%11];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[1])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorUpperStrideToOverride)),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> =
true>
__device__ void fabric_try_red_tensor_counted_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B16 (&tensorSizeToOverride)[2],
  const B32 (&tensorLowerStrideToOverride)[1],
  const B16& tensorUpperStrideToOverride,
  const int32_t (&tensorCoords)[2],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16,
          ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true,
          typename _B32,
          ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_counted_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B16 (&__tensorSizeToOverride)[2],
  const _B32 (&__tensorLowerStrideToOverride)[1],
  const _B16& __tensorUpperStrideToOverride,
  const ::cuda::std::int32_t (&__tensorCoords)[2],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  static_assert(sizeof(_B32) == 4, "");
  static_assert(sizeof(_B16) == 2, "");
  asm("fabric.try_red.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::"
      "bytes.override::global_address.override::global_dim_stride.relaxed.sys.add [%0, %1, %2, %3, {%4, %5}, {%6}, %7, "
      "{%8, %9}], [%10], %11, [%12];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[1])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorUpperStrideToOverride)),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride,
tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> =
true>
__device__ void fabric_try_red_tensor_multimem_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B16 (&tensorSizeToOverride)[2],
  const B32 (&tensorLowerStrideToOverride)[1],
  const B16& tensorUpperStrideToOverride,
  const int32_t (&tensorCoords)[2],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16,
          ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true,
          typename _B32,
          ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B16 (&__tensorSizeToOverride)[2],
  const _B32 (&__tensorLowerStrideToOverride)[1],
  const _B16& __tensorUpperStrideToOverride,
  const ::cuda::std::int32_t (&__tensorCoords)[2],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  static_assert(sizeof(_B32) == 4, "");
  static_assert(sizeof(_B16) == 2, "");
  asm("fabric.try_red.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "override::global_address.override::global_dim_stride.relaxed.sys.add [%0, %1, %2, {%3, %4}, {%5}, %6, {%7, "
      "%8}], [%9], %10, [%11];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[1])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorUpperStrideToOverride)),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.2d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> =
true>
__device__ void fabric_try_red_tensor_multimem_counted_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B16 (&tensorSizeToOverride)[2],
  const B32 (&tensorLowerStrideToOverride)[1],
  const B16& tensorUpperStrideToOverride,
  const int32_t (&tensorCoords)[2],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16,
          ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true,
          typename _B32,
          ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem_counted_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B16 (&__tensorSizeToOverride)[2],
  const _B32 (&__tensorLowerStrideToOverride)[1],
  const _B16& __tensorUpperStrideToOverride,
  const ::cuda::std::int32_t (&__tensorCoords)[2],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  static_assert(sizeof(_B32) == 4, "");
  static_assert(sizeof(_B16) == 2, "");
  asm("fabric.try_red.async.tensor.multimem.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.add [%0, %1, %2, %3, {%4, %5}, "
      "{%6}, %7, {%8, %9}], [%10], %11, [%12];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[1])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorUpperStrideToOverride)),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int32_t (&tensorCoords)[3],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int32_t (&__tensorCoords)[3],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::"
      "global_address.relaxed.sys.add [%0, %1, %2, {%3, %4, %5}], [%6], %7, [%8];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(__tensorCoords[2]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a,
SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor_counted(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int32_t (&tensorCoords)[3],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor_counted(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int32_t (&__tensorCoords)[3],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::"
      "bytes.override::global_address.relaxed.sys.add [%0, %1, %2, %3, {%4, %5, %6}], [%7], %8, [%9];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(__tensorCoords[2]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor_multimem(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const int32_t (&tensorCoords)[3],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const ::cuda::std::int32_t (&__tensorCoords)[3],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "override::global_address.relaxed.sys.add [%0, %1, %2, {%3, %4, %5}], [%6], %7, [%8];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(__tensorCoords[2]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a,
SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename = void>
__device__ void fabric_try_red_tensor_multimem_counted(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const int32_t (&tensorCoords)[3],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename = void>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem_counted(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const ::cuda::std::int32_t (&__tensorCoords)[3],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  asm("fabric.try_red.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "counted::bytes.override::global_address.relaxed.sys.add [%0, %1, %2, %3, {%4, %5, %6}], [%7], %8, [%9];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(__tensorCoords[2]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride,
tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> =
true>
__device__ void fabric_try_red_tensor_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B16 (&tensorSizeToOverride)[3],
  const B32 (&tensorLowerStrideToOverride)[2],
  const B16& tensorUpperStrideToOverride,
  const int32_t (&tensorCoords)[3],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16,
          ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true,
          typename _B32,
          ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B16 (&__tensorSizeToOverride)[3],
  const _B32 (&__tensorLowerStrideToOverride)[2],
  const _B16& __tensorUpperStrideToOverride,
  const ::cuda::std::int32_t (&__tensorCoords)[3],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  static_assert(sizeof(_B32) == 4, "");
  static_assert(sizeof(_B16) == 2, "");
  asm("fabric.try_red.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::"
      "global_address.override::global_dim_stride.relaxed.sys.add [%0, %1, %2, {%3, %4, %5}, {%6, %7}, %8, {%9, %10, "
      "%11}], [%12], %13, [%14];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[1])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[2])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[0])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[1])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorUpperStrideToOverride)),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(__tensorCoords[2]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> =
true>
__device__ void fabric_try_red_tensor_counted_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B16 (&tensorSizeToOverride)[3],
  const B32 (&tensorLowerStrideToOverride)[2],
  const B16& tensorUpperStrideToOverride,
  const int32_t (&tensorCoords)[3],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16,
          ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true,
          typename _B32,
          ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_counted_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B16 (&__tensorSizeToOverride)[3],
  const _B32 (&__tensorLowerStrideToOverride)[2],
  const _B16& __tensorUpperStrideToOverride,
  const ::cuda::std::int32_t (&__tensorCoords)[3],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  static_assert(sizeof(_B32) == 4, "");
  static_assert(sizeof(_B16) == 2, "");
  asm("fabric.try_red.async.tensor.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::"
      "bytes.override::global_address.override::global_dim_stride.relaxed.sys.add [%0, %1, %2, %3, {%4, %5, %6}, {%7, "
      "%8}, %9, {%10, %11, %12}], [%13], %14, [%15];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[1])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[2])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[0])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[1])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorUpperStrideToOverride)),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(__tensorCoords[2]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.sem.scope.op
[tensorMap, dstLeId, dstDataOff, tensorSizeToOverride, tensorLowerStrideToOverride, tensorUpperStrideToOverride,
tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> =
true>
__device__ void fabric_try_red_tensor_multimem_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  const B16 (&tensorSizeToOverride)[3],
  const B32 (&tensorLowerStrideToOverride)[2],
  const B16& tensorUpperStrideToOverride,
  const int32_t (&tensorCoords)[3],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16,
          ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true,
          typename _B32,
          ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  const _B16 (&__tensorSizeToOverride)[3],
  const _B32 (&__tensorLowerStrideToOverride)[2],
  const _B16& __tensorUpperStrideToOverride,
  const ::cuda::std::int32_t (&__tensorCoords)[3],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  static_assert(sizeof(_B32) == 4, "");
  static_assert(sizeof(_B16) == 2, "");
  asm("fabric.try_red.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "override::global_address.override::global_dim_stride.relaxed.sys.add [%0, %1, %2, {%3, %4, %5}, {%6, %7}, %8, "
      "{%9, %10, %11}], [%12], %13, [%14];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[1])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[2])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[0])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[1])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorUpperStrideToOverride)),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(__tensorCoords[2]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

/*
//
fabric.try_red.async.tensor.multimem.3d.src.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes.override::global_address.override::global_dim_stride.sem.scope.op
[tensorMap, dstLeId, dstDataOff, dstCounterOff, tensorSizeToOverride, tensorLowerStrideToOverride,
tensorUpperStrideToOverride, tensorCoords], [srcMem], size, [smem_bar]; // PTX ISA 94, SM_107a, SM_107f
// .src       = { .shared::cta }
// .sem       = { .relaxed }
// .scope     = { .sys }
// .op        = { .add }
template <typename B16, enable_if_t<sizeof(B16) == 2, bool> = true, typename B32, enable_if_t<sizeof(B32) == 4, bool> =
true>
__device__ void fabric_try_red_tensor_multimem_counted_override(
  cuda::ptx::space_shared_t,
  cuda::ptx::sem_relaxed_t,
  cuda::ptx::scope_sys_t,
  cuda::ptx::op_add_t,
  const void* tensorMap,
  uint32_t dstLeId,
  uint64_t dstDataOff,
  uint64_t dstCounterOff,
  const B16 (&tensorSizeToOverride)[3],
  const B32 (&tensorLowerStrideToOverride)[2],
  const B16& tensorUpperStrideToOverride,
  const int32_t (&tensorCoords)[3],
  const void* srcMem,
  uint32_t size,
  uint64_t* smem_bar);
*/
#if __cccl_ptx_isa >= 940
template <typename _B16,
          ::cuda::std::enable_if_t<sizeof(_B16) == 2, bool> = true,
          typename _B32,
          ::cuda::std::enable_if_t<sizeof(_B32) == 4, bool> = true>
_CCCL_DEVICE_API void fabric_try_red_tensor_multimem_counted_override(
  ::cuda::ptx::space_shared_t,
  ::cuda::ptx::sem_relaxed_t,
  ::cuda::ptx::scope_sys_t,
  ::cuda::ptx::op_add_t,
  const void* __tensorMap,
  ::cuda::std::uint32_t __dstLeId,
  ::cuda::std::uint64_t __dstDataOff,
  ::cuda::std::uint64_t __dstCounterOff,
  const _B16 (&__tensorSizeToOverride)[3],
  const _B32 (&__tensorLowerStrideToOverride)[2],
  const _B16& __tensorUpperStrideToOverride,
  const ::cuda::std::int32_t (&__tensorCoords)[3],
  const void* __srcMem,
  ::cuda::std::uint32_t __size,
  ::cuda::std::uint64_t* __smem_bar)
{
  // __space == space_shared (due to parameter type constraint)
  // __sem == sem_relaxed (due to parameter type constraint)
  // __scope == scope_sys (due to parameter type constraint)
  // __op == op_add (due to parameter type constraint)
  static_assert(sizeof(_B16) == 2, "");
  static_assert(sizeof(_B32) == 4, "");
  static_assert(sizeof(_B16) == 2, "");
  asm("fabric.try_red.async.tensor.multimem.3d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric."
      "counted::bytes.override::global_address.override::global_dim_stride.relaxed.sys.add [%0, %1, %2, %3, {%4, %5, "
      "%6}, {%7, %8}, %9, {%10, %11, %12}], [%13], %14, [%15];"
      :
      : "l"(__tensorMap),
        "r"(__dstLeId),
        "l"(__dstDataOff),
        "l"(__dstCounterOff),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[0])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[1])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorSizeToOverride[2])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[0])),
        "r"(/*as_b32*/ *reinterpret_cast<const ::cuda::std::int32_t*>(&__tensorLowerStrideToOverride[1])),
        "h"(/*as_b16*/ *reinterpret_cast<const ::cuda::std::int16_t*>(&__tensorUpperStrideToOverride)),
        "r"(__tensorCoords[0]),
        "r"(__tensorCoords[1]),
        "r"(__tensorCoords[2]),
        "r"(::cuda::ptx::__as_ptr_smem(__srcMem)),
        "r"(__size),
        "r"(::cuda::ptx::__as_ptr_smem(__smem_bar))
      : "memory");
}
#endif // __cccl_ptx_isa >= 940

// NOLINTEND(cppcoreguidelines-pro-type-member-init)
// NOLINTEND(modernize-unary-static-assert, bugprone-branch-clone, readability-identifier-naming)

#endif // _CUDA_PTX_GENERATED_FABRIC_TRY_RED_H_
