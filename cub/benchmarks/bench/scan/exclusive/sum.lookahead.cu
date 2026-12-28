// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// This tunes the lookahead implementation of scan, which is only available on SM100+. It has entirely different tuning
// parameters and is agnostic of the offset type. It is thus in a separate file, so we can continue to tune the old scan
// implementation on older hardware architectures.

#include <cuda/__cccl_config>

#if _CCCL_PP_COUNT(__CUDA_ARCH_LIST__) != 1
#  warning "This benchmark does not support being compiled for multiple architectures. Disabling it."
#else // _CCCL_PP_COUNT(__CUDA_ARCH_LIST__) != 1

#  if __CUDA_ARCH_LIST__ < 1000
// We don't care if clang-tidy can't parse this
#    ifndef _CCCL_CLANG_TIDY_INVOKED
#      warning "Lookahead scan requires at least sm_100. Disabling it."
#    endif // !defined _CCCL_CLANG_TIDY_INVOKED
#  else // __CUDA_ARCH_LIST__ < 1000

#    if __cccl_ptx_isa < 860
#      warning "Lookahead scan requires at least PTX ISA 8.6. Disabling it."
#    else // if __cccl_ptx_isa < 860

#      include <nvbench_helper.cuh>

// %RANGE% TUNE_NUM_REDUCE_SCAN_WARPS wrps 1:8:1
// %RANGE% TUNE_NUM_LOOKBACK_ITEMS lbi 1:8:1

// The k-th number of items per thread which minimizes shared memory bank conflicts, see
// cub::detail::scan::bank_conflict_optimal_items. This covers up to 508 items for 1 byte, 254 items for 2 byte and 127
// items for larger types. Tunings exceeding the available shared memory fail to compile.
// %RANGE% TUNE_ITEMS_K iptk 1:64:1

// %RANGE% TUNE_LOOKBACK_STAGES lbs -2:2:1

#      define USES_LOOKAHEAD() 1
using op_t              = ::cuda::std::plus<>;
using scan_offset_types = nvbench::type_list<int64_t>;
#      include "base.cuh"

#    endif // __cccl_ptx_isa < 860
#  endif // __CUDA_ARCH_LIST__ < 1000
#endif // _CCCL_PP_COUNT(__CUDA_ARCH_LIST__) != 1
