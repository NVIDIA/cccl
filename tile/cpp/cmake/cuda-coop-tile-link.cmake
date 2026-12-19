# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# TileLib is consumed by CUDA compilation, so its replacement must rebuild objects.
function(cuda_coop_tile_link target)
  if (NOT TARGET "${target}")
    message(FATAL_ERROR "cuda_coop_tile_link: target does not exist: ${target}")
  endif()
  set(_dependency_target "${target}.cuda-coop-tile-dependency")
  get_target_property(_dependencies "${target}" MANUALLY_ADDED_DEPENDENCIES)
  if (_dependency_target IN_LIST _dependencies)
    return()
  endif()
  get_target_property(_sources "${target}" SOURCES)
  set(_cuda_sources)
  foreach (_source IN LISTS _sources)
    get_source_file_property(
      _language
      "${_source}"
      TARGET_DIRECTORY "${target}"
      LANGUAGE
    )
    if (_language STREQUAL "CUDA")
      list(APPEND _cuda_sources "${_source}")
    endif()
  endforeach()
  if (NOT _cuda_sources)
    message(
      FATAL_ERROR
      "cuda_coop_tile_link: ${target} has no CUDA sources; call after adding its sources"
    )
  endif()
  get_target_property(_tilelib cuda-coop-tile::tile CUDA_COOP_TILE_LIBRARY)
  target_link_libraries("${target}" PRIVATE cuda-coop-tile::tile)
  # nvcc reads the TileLib during compilation. Make its timestamp visible to
  # the compiler's header dependency scanner across configurations/generators.
  set(_stamp "${CMAKE_CURRENT_BINARY_DIR}/${target}-$<CONFIG>.tilelib.h")
  add_custom_command(
    OUTPUT "${_stamp}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${_stamp}"
    DEPENDS "${_tilelib}"
    VERBATIM
  )
  add_custom_target("${_dependency_target}" DEPENDS "${_stamp}")
  add_dependencies("${_dependency_target}" cuda-coop-tile::tile)
  add_dependencies("${target}" "${_dependency_target}")
  target_compile_options(
    "${target}"
    PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--pre-include=${_stamp}>"
  )
endfunction()
