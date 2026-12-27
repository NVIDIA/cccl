# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.21...3.31 FATAL_ERROR)

project(
  cuda_coop_cutlass
  DESCRIPTION "Python package cuda-coop-cutlass"
  LANGUAGES NONE
)

option(
  CUDA_COOP_CUTLASS_INSTALL_HEADER_BUNDLE
  "Install cuda-coop-cutlass's private CCCL header bundle"
  ON
)
option(
  CUDA_COOP_CUTLASS_ALLOW_DIRTY_HEADER_BUNDLE
  "Allow locally modified CCCL headers with unknown bundle provenance"
  OFF
)
set(
  CUDA_COOP_CUTLASS_CCCL_SOURCE_REVISION
  ""
  CACHE STRING
  "CCCL source revision recorded in the cuda-coop-cutlass header bundle"
)
if (CUDA_COOP_CUTLASS_INSTALL_HEADER_BUNDLE OR SKBUILD_STATE STREQUAL "sdist")
  # cuda-coop-cutlass owns its bundled CCCL headers. Follow the repository's install
  # rules so CUB, Thrust, and libcu++ stay on one source revision.
  if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/_cccl")
    # Source distributions vendor the same inputs under their project root.
    set(CCCL_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/_cccl")
  else()
    set(CCCL_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../..")
  endif()
  set(
    _cuda_coop_cutlass_cccl_install_rules
    "${CCCL_SOURCE_DIR}/cmake/CCCLInstallRules.cmake"
  )
  if (NOT EXISTS "${_cuda_coop_cutlass_cccl_install_rules}")
    message(
      FATAL_ERROR
      "Bundling CCCL headers requires a full CCCL source tree, "
      "but CCCL install rules were not found at "
      "${_cuda_coop_cutlass_cccl_install_rules}."
    )
  endif()

  set(CCCL_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")
  set(CCCL_TOPLEVEL_PROJECT OFF)
  set(CCCL_ENABLE_CUDAX OFF)
  set(CCCL_ENABLE_INSTALL_RULES ON)
  set(libcudacxx_ENABLE_INSTALL_RULES ON)
  set(CUB_ENABLE_INSTALL_RULES ON)
  set(Thrust_ENABLE_INSTALL_RULES ON)
  set(cudax_ENABLE_INSTALL_RULES OFF)
  set(
    CMAKE_INSTALL_INCLUDEDIR
    "cuda/coop/cutlass/_headers/include"
    CACHE PATH
    ""
    FORCE
  )
  set(CMAKE_INSTALL_LIBDIR "cuda/coop/cutlass/_headers/lib" CACHE PATH "" FORCE)
  include("${_cuda_coop_cutlass_cccl_install_rules}")

  # Git searches parent directories for repository metadata. Require the CCCL
  # source directory itself to be the worktree root so an unpacked archive
  # nested in an unrelated checkout cannot inherit that checkout's revision.
  set(_cuda_coop_cutlass_source_is_worktree_root OFF)
  execute_process(
    COMMAND git -C "${CCCL_SOURCE_DIR}" rev-parse --show-prefix
    RESULT_VARIABLE _cuda_coop_cutlass_source_prefix_result
    OUTPUT_VARIABLE _cuda_coop_cutlass_source_prefix
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if (
    "${_cuda_coop_cutlass_source_prefix_result}" STREQUAL "0"
    AND "${_cuda_coop_cutlass_source_prefix}" STREQUAL ""
  )
    set(_cuda_coop_cutlass_source_is_worktree_root ON)
  endif()

  set(_cuda_coop_cutlass_header_bundle_unverified OFF)
  if (_cuda_coop_cutlass_source_is_worktree_root)
    # Match the headers and CMake package sources selected by the CCCL install
    # rules and the package configuration controlling the bundle. Include
    # ignored files because directory install rules do not consult Git ignores.
    set(
      _cuda_coop_cutlass_bundle_input_pathspecs
      ":(glob)cub/cub/**/*.cuh"
      ":(glob)thrust/thrust/**/*.h"
      ":(glob)thrust/thrust/**/*.inl"
      ":(glob)libcudacxx/include/cuda/**"
      ":(glob)libcudacxx/include/nv/**"
      ":(exclude,glob)libcudacxx/include/cuda/**/CMakeLists.txt"
      ":(exclude,glob)libcudacxx/include/nv/**/CMakeLists.txt"
      ":(glob)lib/cmake/cccl/**"
      ":(glob)lib/cmake/cub/**"
      ":(glob)lib/cmake/libcudacxx/**"
      ":(glob)lib/cmake/thrust/**"
      ":(exclude)lib/cmake/*header-search?cmake*"
      "cmake/CCCLInstallRules.cmake"
      "cmake/install/cccl.cmake"
      "cmake/install/cub.cmake"
      "cmake/install/cudax.cmake"
      "cmake/install/libcudacxx.cmake"
      "cmake/install/thrust.cmake"
      "python/cuda_coop_cutlass/CMakeLists.txt"
      "python/cuda_coop_cutlass/pyproject.toml"
    )
    # A pathspec for descendants does not match a symlink at its root or
    # an ancestor. Check the fixed prefix of each included pathspec.
    set(_bundle_has_linked_dir OFF)
    foreach (_pathspec IN LISTS _cuda_coop_cutlass_bundle_input_pathspecs)
      if (_pathspec MATCHES "^:\\(exclude")
        continue()
      endif()
      string(REGEX REPLACE "^:\\(glob\\)|/\\*.*$" "" _path "${_pathspec}")
      while(_path)
        if (IS_SYMLINK "${CCCL_SOURCE_DIR}/${_path}")
          set(_bundle_has_linked_dir ON)
          break()
        endif()
        get_filename_component(_path "${_path}" DIRECTORY)
      endwhile()
    endforeach()
    # The directory install excludes header-search.cmake files. The named
    # templates are read separately by configure_file.
    foreach (_project IN ITEMS cccl cub libcudacxx thrust)
      list(
        APPEND _cuda_coop_cutlass_template_paths
        "lib/cmake/${_project}/${_project}-header-search.cmake.in"
      )
    endforeach()
    foreach (
      _scope
      IN
      ITEMS
        _cuda_coop_cutlass_bundle_input_pathspecs
        _cuda_coop_cutlass_template_paths
    )
      execute_process(
        COMMAND
          git -C "${CCCL_SOURCE_DIR}" status --porcelain=v1
          --untracked-files=all --ignored=matching -- ${${_scope}}
        RESULT_VARIABLE _cuda_coop_cutlass_header_status_result
        OUTPUT_VARIABLE _cuda_coop_cutlass_header_status
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
      )
      # Flags can hide working-tree changes. Git records symlink targets by
      # name, but wheel builds may copy the contents behind those targets.
      # ls-files quotes embedded newlines, so every output line starts with a tag.
      execute_process(
        COMMAND git -C "${CCCL_SOURCE_DIR}" ls-files -v --stage -- ${${_scope}}
        RESULT_VARIABLE _cuda_coop_cutlass_index_result
        OUTPUT_VARIABLE _cuda_coop_cutlass_index_entries
        ERROR_QUIET
      )
      if (
        NOT "${_cuda_coop_cutlass_header_status_result}" STREQUAL "0"
        OR NOT "${_cuda_coop_cutlass_index_result}" STREQUAL "0"
      )
        set(
          _cuda_coop_cutlass_header_bundle_diagnostic
          "Git could not verify the CCCL header bundle inputs"
        )
      elseif (NOT "${_cuda_coop_cutlass_header_status}" STREQUAL "")
        set(
          _cuda_coop_cutlass_header_bundle_diagnostic
          "The CCCL header bundle inputs contain local changes"
        )
      elseif (_cuda_coop_cutlass_index_entries MATCHES "(^|\n)[a-zS] ")
        set(
          _cuda_coop_cutlass_header_bundle_diagnostic
          "CCCL header bundle inputs have assume-unchanged or skip-worktree flags"
        )
      elseif (
        _bundle_has_linked_dir
        OR _cuda_coop_cutlass_index_entries MATCHES "(^|\n)[A-Z] 120000 "
      )
        set(
          _cuda_coop_cutlass_header_bundle_diagnostic
          "The CCCL header bundle inputs contain a symbolic link"
        )
      else()
        continue()
      endif()
      set(_cuda_coop_cutlass_header_bundle_unverified ON)
      break()
    endforeach()
  elseif (EXISTS "${CCCL_SOURCE_DIR}/.git")
    set(_cuda_coop_cutlass_header_bundle_unverified ON)
    set(
      _cuda_coop_cutlass_header_bundle_diagnostic
      "Git could not verify the CCCL worktree root"
    )
  endif()

  set(_requested_revision "${CUDA_COOP_CUTLASS_CCCL_SOURCE_REVISION}")
  if (_cuda_coop_cutlass_header_bundle_unverified)
    if (NOT CUDA_COOP_CUTLASS_ALLOW_DIRTY_HEADER_BUNDLE)
      message(
        FATAL_ERROR
        "${_cuda_coop_cutlass_header_bundle_diagnostic}. Commit or remove those changes, "
        "or explicitly configure CUDA_COOP_CUTLASS_ALLOW_DIRTY_HEADER_BUNDLE=ON to "
        "build with unknown provenance."
      )
    endif()
    set(_cuda_coop_cutlass_source_revision "unknown")
    message(
      WARNING
      "${_cuda_coop_cutlass_header_bundle_diagnostic}; recording an unknown CCCL "
      "source revision"
    )
  elseif (_cuda_coop_cutlass_source_is_worktree_root)
    execute_process(
      COMMAND git -C "${CCCL_SOURCE_DIR}" rev-parse HEAD
      RESULT_VARIABLE _cuda_coop_cutlass_source_revision_result
      OUTPUT_VARIABLE _cuda_coop_cutlass_source_revision
      ERROR_QUIET
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if (
      NOT _requested_revision STREQUAL ""
      AND NOT _requested_revision STREQUAL _cuda_coop_cutlass_source_revision
    )
      message(
        FATAL_ERROR
        "CUDA_COOP_CUTLASS_CCCL_SOURCE_REVISION must match the full Git HEAD commit"
      )
    endif()
  elseif (NOT _requested_revision STREQUAL "")
    set(_cuda_coop_cutlass_source_revision "${_requested_revision}")
  elseif (
    EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/_cccl"
    AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cccl-bundle-provenance.json"
  )
    file(
      READ "${CMAKE_CURRENT_SOURCE_DIR}/cccl-bundle-provenance.json"
      _cuda_coop_cutlass_sdist_provenance
    )
    string(
      JSON _cuda_coop_cutlass_source_revision
      GET "${_cuda_coop_cutlass_sdist_provenance}"
      cccl_source_commit
    )
  else()
    set(_cuda_coop_cutlass_source_revision_result 1)
  endif()
  if (
    DEFINED _cuda_coop_cutlass_source_revision_result
    AND NOT "${_cuda_coop_cutlass_source_revision_result}" STREQUAL "0"
  )
    set(_cuda_coop_cutlass_source_revision "unknown")
    message(
      WARNING
      "Git metadata is unavailable; recording an unknown CCCL source revision"
    )
  endif()
  if (NOT _cuda_coop_cutlass_source_revision MATCHES "^[0-9A-Za-z._+-]+$")
    message(
      FATAL_ERROR
      "CUDA_COOP_CUTLASS_CCCL_SOURCE_REVISION must be a revision token; got "
      "${_cuda_coop_cutlass_source_revision}"
    )
  endif()
  set(
    _cuda_coop_cutlass_bundle_provenance
    "${CMAKE_CURRENT_BINARY_DIR}/cccl-bundle-provenance.json"
  )
  file(
    WRITE "${_cuda_coop_cutlass_bundle_provenance}"
    "{\n  \"cccl_source_commit\": \"${_cuda_coop_cutlass_source_revision}\"\n}\n"
  )
  if (SKBUILD_STATE STREQUAL "sdist")
    # Stage generated inputs outside the package source payload.
    configure_file(
      "${_cuda_coop_cutlass_bundle_provenance}"
      "${CMAKE_CURRENT_SOURCE_DIR}/build/sdist-inputs/cccl-bundle-provenance.json"
      COPYONLY
    )
    configure_file(
      "${CCCL_SOURCE_DIR}/LICENSE"
      "${CMAKE_CURRENT_SOURCE_DIR}/build/sdist-inputs/LICENSE"
      COPYONLY
    )
  endif()
  install(
    FILES "${_cuda_coop_cutlass_bundle_provenance}"
    DESTINATION cuda/coop/cutlass/_headers
  )
endif()
