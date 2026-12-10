#include <cuda/std/__cccl/ptx_isa.h>

#ifndef __cccl_ptx_isa
#  error "Expected __cccl_ptx_isa to be defined so that we can override it here"
#endif

#ifdef _CUDA_PTX
#  error "__cccl_ptx_isa override won't work"
#endif

// We only care about parsing the source, so we want to see all possible ptx instructions
#undef __cccl_ptx_isa
#define __cccl_ptx_isa 999999999999999999ULL

#include <cuda/ptx>

#ifndef _CUDA_PTX
#  error "__cccl_ptx_isa override did not work, something included cuda PTX headers before this"
#endif
