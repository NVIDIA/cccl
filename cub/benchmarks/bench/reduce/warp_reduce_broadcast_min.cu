// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/functional>

#include "warp_reduce_broadcast_types.cuh"

using value_types = scalar_types;
template <typename>
using op_t = ::cuda::minimum<>;
#include "warp_reduce_broadcast_base.cuh" // IWYU pragma: keep
