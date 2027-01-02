// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Tuning parameters found for signed integer types apply equally for unsigned integer types

#include <cuda/std/__functional/operations.h>

// %RANGE% TUNE_ITEMS ipt 7:24:1
// %RANGE% TUNE_THREADS tpb 128:1024:32
// %RANGE% TUNE_TRANSPOSE trp 0:1:1
// %RANGE% TUNE_LOAD ld 0:1:1
// %RANGE% TUNE_MAX_SEGMENTS_PER_BLOCK spb 1:512:511

using op_t = ::cuda::std::plus<>;
#include "fixed_base.cuh" // IWYU pragma: keep
