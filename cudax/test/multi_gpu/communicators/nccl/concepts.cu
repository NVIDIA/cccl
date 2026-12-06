//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/functional>
#include <cuda/std/cstdint>
#include <cuda/std/functional>

#include <cuda/experimental/mgmn/concepts>
#include <cuda/experimental/mgmn/nccl_communicators>

#include <functional>

#include <testing.cuh>

namespace
{
struct payload
{
  int from;
  int value;
};

struct non_trivial
{
  non_trivial(const non_trivial&) {} // NOLINT(modernize-use-equals-default)

  int value{};
};

struct unsupported_op
{};
} // namespace

C2H_TEST("nccl_communicator_ref concept conformance", "[multi_gpu][nccl]")
{
  STATIC_REQUIRE(cudax::mgmn::__communicator<cudax::mgmn::nccl_communicator_ref>);
  STATIC_REQUIRE(cudax::mgmn::__has_send<cudax::mgmn::nccl_communicator_ref, int*>);
  STATIC_REQUIRE(cudax::mgmn::__has_send<cudax::mgmn::nccl_communicator_ref, payload*>);
  STATIC_REQUIRE(!cudax::mgmn::__has_send<cudax::mgmn::nccl_communicator_ref, non_trivial*>);
  STATIC_REQUIRE(cudax::mgmn::__has_recv<cudax::mgmn::nccl_communicator_ref, int*>);
  STATIC_REQUIRE(cudax::mgmn::__has_recv<cudax::mgmn::nccl_communicator_ref, payload*>);
  STATIC_REQUIRE(!cudax::mgmn::__has_recv<cudax::mgmn::nccl_communicator_ref, non_trivial*>);
  STATIC_REQUIRE(cudax::mgmn::__has_reduce<cudax::mgmn::nccl_communicator_ref, int*>);
  STATIC_REQUIRE(!cudax::mgmn::__has_reduce<cudax::mgmn::nccl_communicator_ref, payload*>);
  STATIC_REQUIRE(cudax::mgmn::__has_all_reduce<cudax::mgmn::nccl_communicator_ref>);
  STATIC_REQUIRE(!cudax::mgmn::__has_all_reduce<cudax::mgmn::nccl_communicator_ref, payload*>);
  STATIC_REQUIRE(cudax::mgmn::__has_gather<cudax::mgmn::nccl_communicator_ref>);
  STATIC_REQUIRE(cudax::mgmn::__has_gather<cudax::mgmn::nccl_communicator_ref, payload*>);
  STATIC_REQUIRE(!cudax::mgmn::__has_gather<cudax::mgmn::nccl_communicator_ref, non_trivial*>);
  STATIC_REQUIRE(cudax::mgmn::__has_gather_v<cudax::mgmn::nccl_communicator_ref>);
  STATIC_REQUIRE(cudax::mgmn::__has_gather_v<cudax::mgmn::nccl_communicator_ref, payload*>);
  STATIC_REQUIRE(!cudax::mgmn::__has_gather_v<cudax::mgmn::nccl_communicator_ref, non_trivial*>);
  STATIC_REQUIRE(cudax::mgmn::__has_all_gather<cudax::mgmn::nccl_communicator_ref>);
  STATIC_REQUIRE(cudax::mgmn::__has_all_gather<cudax::mgmn::nccl_communicator_ref, payload*>);
  STATIC_REQUIRE(!cudax::mgmn::__has_all_gather<cudax::mgmn::nccl_communicator_ref, non_trivial*>);
  STATIC_REQUIRE(cudax::mgmn::__has_all_gather_v<cudax::mgmn::nccl_communicator_ref>);
  STATIC_REQUIRE(cudax::mgmn::__has_all_gather_v<cudax::mgmn::nccl_communicator_ref, payload*>);
  STATIC_REQUIRE(!cudax::mgmn::__has_all_gather_v<cudax::mgmn::nccl_communicator_ref, non_trivial*>);
  STATIC_REQUIRE(cudax::mgmn::__has_broadcast<cudax::mgmn::nccl_communicator_ref>);
  STATIC_REQUIRE(cudax::mgmn::__has_broadcast<cudax::mgmn::nccl_communicator_ref, payload*>);
  STATIC_REQUIRE(!cudax::mgmn::__has_broadcast<cudax::mgmn::nccl_communicator_ref, non_trivial*>);
  STATIC_REQUIRE(cudax::mgmn::__has_all_to_all<cudax::mgmn::nccl_communicator_ref>);
  STATIC_REQUIRE(cudax::mgmn::__has_all_to_all<cudax::mgmn::nccl_communicator_ref, payload*>);
  STATIC_REQUIRE(!cudax::mgmn::__has_all_to_all<cudax::mgmn::nccl_communicator_ref, non_trivial*>);
  STATIC_REQUIRE(cudax::mgmn::__has_all_to_all_v<cudax::mgmn::nccl_communicator_ref>);
  STATIC_REQUIRE(cudax::mgmn::__has_all_to_all_v<cudax::mgmn::nccl_communicator_ref, payload*>);
  STATIC_REQUIRE(!cudax::mgmn::__has_all_to_all_v<cudax::mgmn::nccl_communicator_ref, non_trivial*>);

  STATIC_REQUIRE(cudax::mgmn::nccl_transportable<int>);
  STATIC_REQUIRE(cudax::mgmn::nccl_transportable<int*>);
  STATIC_REQUIRE(cudax::mgmn::nccl_transportable<const int*>);
  STATIC_REQUIRE(cudax::mgmn::nccl_transportable<const volatile int* const>);
  STATIC_REQUIRE(cudax::mgmn::nccl_transportable<float>);
  STATIC_REQUIRE(cudax::mgmn::nccl_transportable<::cuda::std::int32_t>);
  STATIC_REQUIRE(cudax::mgmn::nccl_transportable<void>);
  STATIC_REQUIRE(cudax::mgmn::nccl_transportable<payload>);
  STATIC_REQUIRE(!cudax::mgmn::nccl_transportable<non_trivial>);

  STATIC_REQUIRE(cudax::mgmn::nccl_reducible<int, cuda::std::plus<>>);
  STATIC_REQUIRE(cudax::mgmn::nccl_reducible<int, cuda::std::multiplies<>>);
  STATIC_REQUIRE(cudax::mgmn::nccl_reducible<int, cuda::maximum<>>);
  STATIC_REQUIRE(cudax::mgmn::nccl_reducible<int, cuda::minimum<>>);
  STATIC_REQUIRE(!cudax::mgmn::nccl_reducible<payload, cuda::std::plus<>>);
  STATIC_REQUIRE(!cudax::mgmn::nccl_reducible<int, unsupported_op>);

  STATIC_REQUIRE(cudax::mgmn::nccl_reducible<int, std::plus<>>);
  STATIC_REQUIRE(cudax::mgmn::nccl_reducible<int, std::multiplies<>>);
  STATIC_REQUIRE(!cudax::mgmn::nccl_reducible<payload, std::plus<>>);
}
