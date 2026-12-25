// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/block/block_reduce.cuh>

#include <cuda/std/__functional/operations.h>

#include <cstdint>

#include <nvbench_helper.cuh>

using value_types = nvbench::type_list<
  int8_t,
  int16_t,
  int32_t,
  int64_t,
#if _CCCL_HAS_INT128()
  int128_t,
#endif
#if _CCCL_HAS_NVFP16() && _CCCL_CTK_AT_LEAST(12, 2)
  __half,
#endif
#if _CCCL_HAS_NVBF16() && _CCCL_CTK_AT_LEAST(12, 2)
  __nv_bfloat16,
#endif
  float,
  double
#if _CCCL_HAS_FLOAT128()
  ,
  __float128
#endif
  >;

using algorithms =
  nvbench::enum_type_list<cub::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY,
                          cub::BLOCK_REDUCE_RAKING,
                          cub::BLOCK_REDUCE_WARP_REDUCTIONS,
                          cub::BLOCK_REDUCE_WARP_REDUCTIONS_NONDETERMINISTIC>;

using op_t = ::cuda::std::plus<>;
#include "block_reduce_base.cuh" // IWYU pragma: keep
