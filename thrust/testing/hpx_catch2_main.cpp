// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <catch2/catch_session.hpp>
#include <hpx/hpx_main.hpp>

int main(int argc, char* argv[])
{
  return Catch::Session().run(argc, argv);
}
