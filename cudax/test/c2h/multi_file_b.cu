//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <string>

#include <c2h/catch2_test_helper.h>
#include <catch2/interfaces/catch_interfaces_capture.hpp>

// Regression test for NVIDIA/cccl#8587. Keep the includes equal to those of multi_file_a.cu.
C2H_TEST("C2H_TEST in multi_file_b.cu runs its own body", "[c2h]")
{
  const std::string name = Catch::getResultCapture().getCurrentTestName();
  REQUIRE(name.find("multi_file_b.cu") != std::string::npos);
}
