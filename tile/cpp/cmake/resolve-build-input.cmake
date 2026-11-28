# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

function(_cuda_coop_tile_resolve_build_input name type description)
  set(value "${${name}}")
  if (NOT value)
    # Expose empty inputs in cmake-gui without converting a relative -D
    # value to an absolute path before applying our lookup order.
    set(${name} "" CACHE ${type} "${description}")
    set(value "$ENV{${name}}")
  endif()
  if (NOT value)
    return()
  endif()

  if (IS_ABSOLUTE "${value}" OR EXISTS "${CMAKE_BINARY_DIR}/${value}")
    file(REAL_PATH "${value}" value BASE_DIRECTORY "${CMAKE_BINARY_DIR}")
  else()
    # Relative command-line inputs can also be given from the invoking process's
    # working directory, even when it differs from both -S and -B.
    file(REAL_PATH "${value}" value BASE_DIRECTORY ".")
  endif()
  foreach (source "${CCCL_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
    file(REAL_PATH "${source}" source)
    cmake_path(IS_PREFIX source "${value}" NORMALIZE inside_source)
    if (inside_source)
      message(
        FATAL_ERROR
        "${name} must be outside the Tile and CCCL source trees"
      )
    endif()
  endforeach()

  # Persist an explicit cache setting. Re-read an environment fallback on the
  # next configure, including when a prior cache entry was explicitly empty.
  if (
    NOT "$CACHE{${name}}" STREQUAL ""
    AND "$CACHE{${name}}" STREQUAL "${${name}}"
  )
    set(${name} "${value}" CACHE ${type} "${description}" FORCE)
  endif()
  set(${name} "${value}" PARENT_SCOPE)
endfunction()
