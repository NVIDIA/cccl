# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

file(
  GLOB test_srcs
  LIST_DIRECTORIES FALSE
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
  CONFIGURE_DEPENDS
  "test_*.cu"
)

foreach (src IN LISTS test_srcs)
  string(REGEX REPLACE "^test_(.*)\\.cu$" "\\1" test_name "${src}")
  string(PREPEND test_name "cuco.fixed_capacity_set.")
  cudax_add_catch2_test(test_target "${test_name}" "${src}")
endforeach()
