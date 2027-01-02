#===----------------------------------------------------------------------===##
#
# Part of CUDA Experimental in CUDA C++ Core Libraries,
# under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#
#===----------------------------------------------------------------------===##

# Adds one test per `test_*.cu` file of the calling directory, or one per `%PARAM%` variant of the file.
function(cudax_add_cuco_tests component)
  file(
    GLOB test_srcs
    LIST_DIRECTORIES FALSE
    RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
    CONFIGURE_DEPENDS
    "test_*.cu"
  )
  list(FILTER test_srcs EXCLUDE REGEX "_fail\\.cu$")

  foreach (src IN LISTS test_srcs)
    string(
      REGEX REPLACE
      "^test_(.*)\\.cu$"
      "cuco.${component}.\\1"
      test_name
      "${src}"
    )
    # Rerun CMake when the `%PARAM%` comments change.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
    cccl_parse_variant_params("${src}" num_variants variant_labels variant_defs)

    if (num_variants EQUAL 0)
      cudax_add_catch2_test(test_target "${test_name}" "${src}")
      continue()
    endif()

    math(EXPR range_end "${num_variants} - 1")
    foreach (var_idx RANGE ${range_end})
      cccl_get_variant_data(variant_labels variant_defs ${var_idx} label defs)
      cudax_add_catch2_test(test_target "${test_name}.${label}" "${src}")
      target_compile_definitions(${test_target} PRIVATE ${defs})
    endforeach()
  endforeach()
endfunction()

# cudax_add_cuco_fail_test
function(cudax_add_cuco_fail_test target_name_var test_name source)
  set(test_target cudax.test.${test_name})

  cccl_add_executable(
    ${test_target}
    SOURCES ${source}
    NO_METATARGETS
    NO_CLANG_TIDY
  )
  target_link_libraries(${test_target} PRIVATE cudax.compiler_interface)
  cccl_add_xfail_compile_target_test(
    ${test_target}
    SOURCE_FILE "${source}"
    ERROR_REGEX_LABEL "expected-error"
  )

  set(${target_name_var} ${test_target} PARENT_SCOPE)
endfunction()

add_subdirectory(fixed_capacity_map)
add_subdirectory(fixed_capacity_set)
add_subdirectory(dynamic_map)
add_subdirectory(hyperloglog)
add_subdirectory(bloom_filter)
add_subdirectory(utility)
