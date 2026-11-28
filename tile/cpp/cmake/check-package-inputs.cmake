# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Directory installs and sdist.force-include read ignored files, too. Check the
# exact vendored inputs when packaging a checkout. Archives have no Git index.
function(cuda_coop_tile_check_untracked_inputs)
  if (EXISTS "${CCCL_SOURCE_DIR}/.git")
    execute_process(
      COMMAND git -C "${CCCL_SOURCE_DIR}" ls-files --others ${ARGN}
      RESULT_VARIABLE _result
      OUTPUT_VARIABLE _untracked
      ERROR_VARIABLE _error
      ERROR_STRIP_TRAILING_WHITESPACE
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if (NOT "${_result}" STREQUAL "0")
      message(
        FATAL_ERROR
        "git ls-files failed in ${CCCL_SOURCE_DIR} (${_result}): ${_error}"
      )
    endif()
    if (_untracked)
      message(
        FATAL_ERROR
        "Cannot package untracked Tile distribution inputs:\n${_untracked}"
      )
    endif()
  endif()
endfunction()

function(cuda_coop_tile_check_header_inputs)
  cuda_coop_tile_check_untracked_inputs(
    -- ":(glob)tile/cpp/include/**/*.cuh" ":(glob)cub/cub/**/*.cuh"
    ":(glob)thrust/thrust/**/*.h" ":(glob)thrust/thrust/**/*.inl"
    "libcudacxx/include/cuda" "libcudacxx/include/nv"
    ":(exclude,glob)**/CMakeLists.txt"
  )
endfunction()
