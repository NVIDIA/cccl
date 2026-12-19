// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/std/functional>

#include <nvbench/type_list.cuh>

using value_types = nvbench::type_list<bool>;
template <typename>
using op_t = ::cuda::std::logical_and<>;
#include "warp_reduce_broadcast_base.cuh" // IWYU pragma: keep
