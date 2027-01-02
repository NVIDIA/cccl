# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.25.2)
project(tile_primitive_examples LANGUAGES CXX CUDA)

find_package(cuda-coop-tile CONFIG REQUIRED)

# One program for each primitive family. Each checks its own results.
foreach (
  example
  IN
  ITEMS
    adjacent_discontinuity
    exchange_shuffle
    histogram
    merge_sort
    radix_sort_rank
    reduce
    run_length_decode
    scan
    topk
)
  add_executable(${example} ${example}.cu)
  cuda_coop_tile_link(${example})
endforeach()
