// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/functional>
#include <cuda/std/complex>
#include <cuda/std/functional>
#include <cuda/std/type_traits>

#include <device_side_benchmark.cuh>
#include <nvbench_helper.cuh>

#include "warp_reduce_broadcast_types.cuh"

// WarpReduceBroadcast requires the addition operator to declare commutativity for complex types.
struct complex_plus : ::cuda::std::plus<>
{};

template <>
inline constexpr bool cuda::is_commutative_v<complex_plus, cuda::std::complex<float>> = true;

template <>
inline constexpr bool cuda::is_commutative_v<complex_plus, cuda::std::complex<double>> = true;

using value_types = push_back_t<scalar_types, ::cuda::std::complex<float>, ::cuda::std::complex<double>>;
template <typename T>
using op_t = ::cuda::std::conditional_t<detail::is_complex_v<T>, complex_plus, ::cuda::std::plus<>>;
#include "warp_reduce_broadcast_base.cuh" // IWYU pragma: keep
