# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Generated cmake_install.cmake scripts in CMake 3.x do not set a policy floor
# before running install(CODE) blocks, so scope CMake 3.21+ policies (such as
# CMP0057 for IN_LIST) strictly to the functions defined in this module.
cmake_policy(PUSH)
cmake_policy(VERSION 3.21...3.31)

set(
  _cuda_coop_tile_sdk_files
  LinkageProviderAPI.h
  cccl_tile_linkage_provider.h
  TileIRBytecodeBuilder.*
  ImplCatalogBuilder.h
  TileLinkageProvider.h
  cuda-tile-translate*
  cutile*
)
string(REPLACE "." "[.]" _sdk_pattern "${_cuda_coop_tile_sdk_files}")
string(REPLACE "*" ".*" _sdk_pattern "${_sdk_pattern}")
string(REPLACE ";" "|" _sdk_pattern "${_sdk_pattern}")

function(_cuda_coop_tile_git output)
  execute_process(
    COMMAND git --no-optional-locks -C "${CCCL_SOURCE_DIR}" ${ARGN}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE value
    ERROR_VARIABLE error
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE
  )
  if (NOT "${result}" STREQUAL "0")
    message(
      FATAL_ERROR
      "git ${ARGN} failed in ${CCCL_SOURCE_DIR} (${result}): ${error}"
    )
  endif()
  set("${output}" "${value}" PARENT_SCOPE)
endfunction()

function(cuda_coop_tile_check_git_inputs)
  if (
    NOT SKBUILD_STATE STREQUAL "editable"
    AND EXISTS "${CCCL_SOURCE_DIR}/.git"
  )
    cmake_parse_arguments(INPUT "" "" "EXCLUDES;PATHS" ${ARGN})
    _cuda_coop_tile_git(dirty status --porcelain=v1 --untracked-files=no -- ${INPUT_PATHS})
    if (dirty)
      message(
        FATAL_ERROR
        "Cannot package modified Tile distribution inputs:\n${dirty}"
      )
    endif()
    # Forced directory copies can include ignored files, unlike git status.
    _cuda_coop_tile_git(untracked ls-files --others ${INPUT_EXCLUDES} -- ${INPUT_PATHS})
    if (untracked)
      message(
        FATAL_ERROR
        "Cannot package untracked Tile distribution inputs:\n${untracked}"
      )
    endif()
  endif()
endfunction()

# Check the filesystem too: a source archive has no index, and a clean Git
# symlink can still point outside the source tree that the packager will copy.
function(cuda_coop_tile_check_payload allowed_root)
  file(REAL_PATH "${allowed_root}" real_root)
  file(REAL_PATH "${CCCL_SOURCE_DIR}" git_root)
  cmake_parse_arguments(INPUT "" "" "EXCLUDES;PATHS" ${ARGN})
  # Resolve the checkout location while preserving links below that boundary.
  set(pending)
  foreach (path IN LISTS INPUT_PATHS)
    file(RELATIVE_PATH relative "${allowed_root}" "${path}")
    list(APPEND pending "${real_root}/${relative}")
  endforeach()
  file(REAL_PATH "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." cpp_dir)
  set(bundled_sdk "${cpp_dir}/tilelib/_vendor")
  set(
    bundled_sources
    include/tile_ir/linkage_provider/LinkageProviderAPI.h
    include/tile_ir/linkage_provider/TileIRBytecodeBuilder.h
    include/linkage_providers/TileLinkageProvider.h
    include/linkage_providers/ImplCatalogBuilder.h
    src/TileIRBytecodeBuilder.cpp
  )
  set(seen_link_dirs)
  while(pending)
    list(POP_BACK pending path)
    file(REAL_PATH "${path}" target)
    cmake_path(IS_PREFIX real_root "${target}" NORMALIZE inside)
    if (NOT inside OR (IS_SYMLINK "${path}" AND NOT EXISTS "${path}"))
      message(
        FATAL_ERROR
        "Cannot package input outside the source tree or with missing symlink target: ${path} -> ${target}"
      )
    endif()
    get_filename_component(lexical_path "${path}" ABSOLUTE)
    get_filename_component(name "${path}" NAME)
    if (name MATCHES "^(${_sdk_pattern})$")
      file(RELATIVE_PATH sdk_path "${bundled_sdk}" "${lexical_path}")
      if (
        NOT sdk_path IN_LIST bundled_sources
        OR NOT target STREQUAL lexical_path
        OR IS_DIRECTORY "${path}"
      )
        message(FATAL_ERROR "Cannot package preview SDK input: ${path}")
      endif()
    endif()
    if (IS_SYMLINK "${path}" OR NOT target STREQUAL lexical_path)
      # Following a link into the SDK (or one of its parent directories)
      # would package its sources under another name.
      cmake_path(IS_PREFIX bundled_sdk "${target}" NORMALIZE in_sdk)
      cmake_path(IS_PREFIX target "${bundled_sdk}" NORMALIZE encloses_sdk)
      if (in_sdk OR encloses_sdk)
        message(
          FATAL_ERROR
          "Cannot package preview SDK input through a symlink: ${path}"
        )
      endif()
      if (
        NOT SKBUILD_STATE STREQUAL "editable"
        AND EXISTS "${CCCL_SOURCE_DIR}/.git"
      )
        file(RELATIVE_PATH target_path "${git_root}" "${target}")
        _cuda_coop_tile_git(tracked ls-files --error-unmatch -- "${target_path}")
        cuda_coop_tile_check_git_inputs(PATHS "${target_path}")
      endif()
      if (target IN_LIST seen_link_dirs)
        continue()
      endif()
      list(APPEND seen_link_dirs "${target}")
      list(APPEND pending "${target}")
    elseif (IS_DIRECTORY "${path}")
      # CMake lists cannot represent a semicolon in an individual filename.
      file(GLOB unrepresentable "${path}/*;*")
      if (unrepresentable)
        message(
          FATAL_ERROR
          "Cannot validate a distribution filename containing a semicolon in ${path}"
        )
      endif()
      file(GLOB children "${path}/*")
      if (INPUT_EXCLUDES)
        set(patterns ${INPUT_EXCLUDES})
        list(TRANSFORM patterns PREPEND "${path}/")
        file(GLOB excluded ${patterns})
        if (excluded)
          list(REMOVE_ITEM children ${excluded})
        endif()
      endif()
      list(APPEND pending ${children})
    endif()
  endwhile()
endfunction()

# The native build compiles its provider and interface from the Tile sources.
# Resolve their Git root independently of a separately supplied CCCL header root.
function(cuda_coop_tile_check_native_inputs)
  get_filename_component(
    tile_root
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../.."
    ABSOLUTE
  )
  get_filename_component(CCCL_SOURCE_DIR "${tile_root}/.." ABSOLUTE)
  get_filename_component(tile_name "${tile_root}" NAME)
  set(inputs CMakeLists.txt cpp/CMakeLists.txt cpp/cmake cpp/tilelib)
  list(TRANSFORM inputs PREPEND "${tile_name}/")
  cuda_coop_tile_check_git_inputs(PATHS ${inputs})
  list(TRANSFORM inputs PREPEND "${CCCL_SOURCE_DIR}/")
  cuda_coop_tile_check_payload("${CCCL_SOURCE_DIR}" PATHS ${inputs})
endfunction()

function(cuda_coop_tile_check_header_inputs)
  cuda_coop_tile_check_git_inputs(
    PATHS LICENSE cub/LICENSE.TXT thrust/LICENSE libcudacxx/LICENSE.TXT ":(glob)tile/cpp/include/**/*.cuh" ":(glob)cub/cub/**/*.cuh"
    ":(glob)thrust/thrust/**/*.h" ":(glob)thrust/thrust/**/*.inl"
    "libcudacxx/include/cuda" "libcudacxx/include/nv"
    ":(exclude,glob)**/CMakeLists.txt"
  )
  get_filename_component(
    tile_root
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../.."
    ABSOLUTE
  )
  get_filename_component(source_root "${tile_root}/.." ABSOLUTE)
  cuda_coop_tile_check_payload("${source_root}" PATHS "${tile_root}/cpp/include")
  # A Python source archive has sibling _tile and _cccl directories. Use the
  # archive as the boundary even if a tampered _cccl is itself a symlink.
  cmake_path(IS_PREFIX source_root "${CCCL_SOURCE_DIR}" NORMALIZE in_source)
  if (NOT in_source)
    set(source_root "${CCCL_SOURCE_DIR}")
  endif()

  cuda_coop_tile_check_payload(
    "${source_root}" PATHS "${CCCL_SOURCE_DIR}/libcudacxx/include/cuda"
    "${CCCL_SOURCE_DIR}/libcudacxx/include/nv" "${CCCL_SOURCE_DIR}/cub/cub"
    "${CCCL_SOURCE_DIR}/thrust/thrust" "${CCCL_SOURCE_DIR}/LICENSE"
    "${CCCL_SOURCE_DIR}/cub/LICENSE.TXT" "${CCCL_SOURCE_DIR}/libcudacxx/LICENSE.TXT" "${CCCL_SOURCE_DIR}/thrust/LICENSE"
  )
endfunction()

function(cuda_coop_tile_install_input_check)
  install(
    CODE
      "
    set(CCCL_SOURCE_DIR [[${CCCL_SOURCE_DIR}]])
    set(SKBUILD_STATE [[${SKBUILD_STATE}]])
    include([[${CMAKE_CURRENT_FUNCTION_LIST_FILE}]])
    cuda_coop_tile_check_native_inputs()
    cuda_coop_tile_check_header_inputs()
  "
  )
  set(cuda_coop_tile_install_check_registered TRUE PARENT_SCOPE)
endfunction()

cmake_policy(POP)
