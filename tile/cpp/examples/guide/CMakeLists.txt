# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.25.2)
project(tile_guide_examples LANGUAGES CXX CUDA)

find_package(cuda-coop-tile CONFIG REQUIRED)

# The programs the C++ guide walks through after the first one, those of the
# page on composing Tile operations, and the whole-array scan of the FAQ. Each
# checks its own results. A program whose source is not in this directory is
# skipped, so the file builds whichever of them are downloaded beside it.
foreach (
  example
  IN
  ITEMS algorithms partial_tile run_ids whole_array_scan worker_hint
)
  if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${example}.cu")
    add_executable(${example} ${example}.cu)
    cuda_coop_tile_link(${example})
  endif()
endforeach()
