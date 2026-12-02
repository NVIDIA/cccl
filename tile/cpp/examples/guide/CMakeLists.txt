# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.25.2)
project(tile_guide_examples LANGUAGES CXX CUDA)

find_package(cuda-coop-tile CONFIG REQUIRED)

# The programs the C++ guide walks through after the first one. Each checks
# its own results.
foreach (example IN ITEMS partial_tile run_ids)
  add_executable(${example} ${example}.cu)
  cuda_coop_tile_link(${example})
endforeach()
