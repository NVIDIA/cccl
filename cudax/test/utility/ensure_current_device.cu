//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/devices>

#include <cuda/experimental/__utility/ensure_current_device.cuh>
#include <cuda/experimental/launch.cuh>
#include <cuda/experimental/stream.cuh>

#include <utility.cuh>

#include "testing.cuh"

namespace driver = cuda::__driver;

void recursive_check_device_setter(int id)
{
  int cudart_id;
  const cudax::__ensure_current_device setter(cuda::device_ref{id});
  REQUIRE(test::count_driver_stack() == cuda::devices.size() - id);
  auto ctx = driver::__ctxGetCurrent();
  REQUIRE_CUDART(cudaGetDevice(&cudart_id));
  REQUIRE(cudart_id == id);

  if (id != 0)
  {
    recursive_check_device_setter(id - 1);

    REQUIRE(test::count_driver_stack() == cuda::devices.size() - id);
    REQUIRE(ctx == driver::__ctxGetCurrent());
    REQUIRE_CUDART(cudaGetDevice(&cudart_id));
    REQUIRE(cudart_id == id);
  }
}

C2H_TEST("ensure current device", "[device]")
{
  test::empty_driver_stack();
  // If possible use something different than REQUIRE_CUDART default 0
  const int target_device = static_cast<int>(cuda::devices.size() - 1);

  SECTION("device setter")
  {
    recursive_check_device_setter(target_device);

    REQUIRE(test::count_driver_stack() == 0);
  }
}
