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

function(_cuda_coop_tile_is_outside_source candidate out_var)
  file(REAL_PATH "${candidate}" resolved)
  foreach (source "${CCCL_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
    if (source AND EXISTS "${source}")
      file(REAL_PATH "${source}" real_source)
      cmake_path(IS_PREFIX real_source "${resolved}" NORMALIZE inside_source)
      if (inside_source)
        set(${out_var} FALSE PARENT_SCOPE)
        return()
      endif()
    endif()
  endforeach()
  set(${out_var} TRUE PARENT_SCOPE)
endfunction()

function(_cuda_coop_tile_probe_python_scripts python_exe out_var)
  set(${out_var} "" PARENT_SCOPE)
  if (NOT python_exe)
    return()
  endif()
  execute_process(
    COMMAND
      "${python_exe}" -I -c
      "import os, pathlib, sysconfig
scripts = sysconfig.get_path('scripts')
if scripts and os.path.isdir(scripts):
    sdir = pathlib.Path(scripts)
    exts = (
        [e for e in os.environ.get('PATHEXT', '.COM;.EXE;.BAT;.CMD').split(';') if e]
        if os.name == 'nt'
        else ['']
    )
    for ext in exts:
        cand = sdir / f'cuda-tile-translate{ext}'
        if cand.is_file() and (os.name == 'nt' or os.access(cand, os.X_OK)):
            print(cand.resolve())
            break"
    RESULT_VARIABLE _py_rc
    OUTPUT_VARIABLE _py_translator
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if (
    _py_rc EQUAL 0
    AND _py_translator
    AND EXISTS "${_py_translator}"
    AND NOT IS_DIRECTORY "${_py_translator}"
  )
    file(REAL_PATH "${_py_translator}" _py_translator)
    set(${out_var} "${_py_translator}" PARENT_SCOPE)
  endif()
endfunction()

function(_cuda_coop_tile_discover_translator out_var rejected_var)
  set(${out_var} "" PARENT_SCOPE)
  set(${rejected_var} "" PARENT_SCOPE)
  set(_rejected)

  set(_python_exe "")
  if (DEFINED Python_EXECUTABLE AND EXISTS "${Python_EXECUTABLE}")
    set(_python_exe "${Python_EXECUTABLE}")
  elseif (DEFINED Python3_EXECUTABLE AND EXISTS "${Python3_EXECUTABLE}")
    set(_python_exe "${Python3_EXECUTABLE}")
  elseif (
    NOT "$ENV{VIRTUAL_ENV}" STREQUAL ""
    OR NOT "$ENV{CONDA_PREFIX}" STREQUAL ""
  )
    set(Python3_FIND_VIRTUALENV FIRST)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if (Python3_Interpreter_FOUND)
      set(_python_exe "${Python3_EXECUTABLE}")
    endif()
  endif()

  # 1. Active Python environment scripts directory.
  _cuda_coop_tile_probe_python_scripts(
    "${_python_exe}"
    _env_scripts_translator
  )
  if (_env_scripts_translator)
    _cuda_coop_tile_is_outside_source("${_env_scripts_translator}" _outside)
    if (_outside)
      set(${out_var} "${_env_scripts_translator}" PARENT_SCOPE)
      return()
    endif()
    list(APPEND _rejected "${_env_scripts_translator}")
    message(
      WARNING
      "Ignoring cuda-tile-translate inside the Tile or CCCL source tree: ${_env_scripts_translator}"
    )
  endif()

  # 2. PATH directories outside the source tree.
  if (NOT "$ENV{PATH}" STREQUAL "")
    cmake_path(CONVERT "$ENV{PATH}" TO_CMAKE_PATH_LIST _env_paths NORMALIZE)
    foreach (_dir IN LISTS _env_paths)
      if (IS_ABSOLUTE "${_dir}" AND IS_DIRECTORY "${_dir}")
        find_program(
          _dir_translator
          NAMES cuda-tile-translate
          PATHS "${_dir}"
          NO_DEFAULT_PATH
          NO_CACHE
        )
        if (
          _dir_translator
          AND EXISTS "${_dir_translator}"
          AND NOT IS_DIRECTORY "${_dir_translator}"
        )
          file(REAL_PATH "${_dir_translator}" _real_translator)
          unset(_dir_translator)
          _cuda_coop_tile_is_outside_source("${_real_translator}" _outside)
          if (_outside)
            list(REMOVE_DUPLICATES _rejected)
            set(${rejected_var} "${_rejected}" PARENT_SCOPE)
            set(${out_var} "${_real_translator}" PARENT_SCOPE)
            return()
          endif()
          if (NOT _real_translator IN_LIST _rejected)
            list(APPEND _rejected "${_real_translator}")
            message(
              WARNING
              "Ignoring cuda-tile-translate inside the Tile or CCCL source tree: ${_real_translator}"
            )
          endif()
        endif()
        unset(_dir_translator)
      endif()
    endforeach()
  endif()

  if (_rejected)
    list(REMOVE_DUPLICATES _rejected)
    set(${rejected_var} "${_rejected}" PARENT_SCOPE)
  endif()
endfunction()

function(_cuda_coop_tile_normalize_path raw_path out_var)
  cmake_path(SET _normalized NORMALIZE "${raw_path}")
  string(REGEX REPLACE "([^/:])/+$" "\\1" _normalized "${_normalized}")
  set(${out_var} "${_normalized}" PARENT_SCOPE)
endfunction()

function(_cuda_coop_tile_is_cuda_13_5_root candidate out_var)
  set(${out_var} FALSE PARENT_SCOPE)
  if (NOT candidate OR NOT IS_DIRECTORY "${candidate}")
    return()
  endif()
  if (
    NOT EXISTS "${candidate}/bin/tileiras"
    AND NOT EXISTS "${candidate}/bin/tileiras.exe"
  )
    return()
  endif()
  if (EXISTS "${candidate}/include/cuda_runtime_api.h")
    file(
      STRINGS "${candidate}/include/cuda_runtime_api.h"
      _cudart_ver
      REGEX "^[ \t]*#[ \t]*define[ \t]+CUDART_VERSION[ \t]+1305[0-9]([ \t]|$)"
      LIMIT_COUNT 1
    )
    if (_cudart_ver)
      set(${out_var} TRUE PARENT_SCOPE)
    endif()
    return()
  endif()
  if (EXISTS "${candidate}/version.json")
    file(READ "${candidate}/version.json" _json_content)
    string(
      JSON _cuda_sdk_ver
      ERROR_VARIABLE _json_err
      GET "${_json_content}"
      cuda
      version
    )
    if (NOT _json_err AND _cuda_sdk_ver MATCHES "^13\\.5(\\.|$)")
      set(${out_var} TRUE PARENT_SCOPE)
      return()
    endif()
  endif()
endfunction()

function(_cuda_coop_tile_resolve_explicit_cuda_root out_var)
  set(${out_var} "" PARENT_SCOPE)
  set(_explicit_cuda_root "")
  if (
    DEFINED CUDA_COOP_TILE_CUDA_ROOT
    AND NOT "${CUDA_COOP_TILE_CUDA_ROOT}" STREQUAL ""
  )
    set(_explicit_cuda_root "${CUDA_COOP_TILE_CUDA_ROOT}")
  elseif (NOT "$ENV{CUDA_COOP_TILE_CUDA_ROOT}" STREQUAL "")
    set(_explicit_cuda_root "$ENV{CUDA_COOP_TILE_CUDA_ROOT}")
  endif()
  if (NOT "${_explicit_cuda_root}" STREQUAL "")
    _cuda_coop_tile_normalize_path("${_explicit_cuda_root}" _explicit_cuda_root)
    if (NOT IS_DIRECTORY "${_explicit_cuda_root}")
      message(
        FATAL_ERROR
        "CUDA_COOP_TILE_CUDA_ROOT does not name a CUDA toolkit directory: ${_explicit_cuda_root}"
      )
    endif()
    _cuda_coop_tile_is_cuda_13_5_root("${_explicit_cuda_root}" _explicit_is_13_5)
    if (NOT _explicit_is_13_5)
      message(
        FATAL_ERROR
        "CUDA_COOP_TILE_CUDA_ROOT must name a CUDA 13.5 toolkit with bin/tileiras: ${_explicit_cuda_root}"
      )
    endif()
    set(${out_var} "${_explicit_cuda_root}" PARENT_SCOPE)
  endif()
endfunction()

function(_cuda_coop_tile_resolve_compiler_cuda_root out_var)
  set(${out_var} "" PARENT_SCOPE)
  if (
    DEFINED CMAKE_CUDA_COMPILER_TOOLKIT_ROOT
    AND NOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}" STREQUAL ""
  )
    _cuda_coop_tile_normalize_path(
      "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}"
      _toolkit_root
    )
    set(${out_var} "${_toolkit_root}" PARENT_SCOPE)
    return()
  endif()
  if (NOT CUDA_COOP_TILE_BUILD_TESTS)
    return()
  endif()

  set(_compiler_path "")
  if (DEFINED CMAKE_CUDA_COMPILER AND NOT "${CMAKE_CUDA_COMPILER}" STREQUAL "")
    set(_compiler_path "${CMAKE_CUDA_COMPILER}")
  elseif (NOT "$ENV{CUDACXX}" STREQUAL "")
    set(_compiler_path "$ENV{CUDACXX}")
  endif()
  if ("${_compiler_path}" STREQUAL "")
    return()
  endif()

  set(_compiler_roots)
  _cuda_coop_tile_append_nvcc_roots(_compiler_roots "${_compiler_path}")
  foreach (_compiler_root IN LISTS _compiler_roots)
    _cuda_coop_tile_is_cuda_13_5_root("${_compiler_root}" _compiler_is_13_5)
    if (_compiler_is_13_5)
      set(${out_var} "${_compiler_root}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
endfunction()

function(_cuda_coop_tile_append_nvcc_roots list_var nvcc_exe)
  set(_out_list "${${list_var}}")
  _cuda_coop_tile_normalize_path("${nvcc_exe}" _norm_nvcc)
  if (NOT IS_ABSOLUTE "${_norm_nvcc}")
    find_program(
      _found_nvcc
      NAMES "${_norm_nvcc}"
      PATHS
      ENV PATH
      NO_DEFAULT_PATH
      NO_CACHE
    )
    if (_found_nvcc)
      _cuda_coop_tile_normalize_path("${_found_nvcc}" _norm_nvcc)
    else()
      set(_norm_nvcc "")
    endif()
    unset(_found_nvcc)
  endif()
  if (
    _norm_nvcc
    AND EXISTS "${_norm_nvcc}"
    AND NOT IS_DIRECTORY "${_norm_nvcc}"
  )
    cmake_path(GET _norm_nvcc PARENT_PATH _nvcc_bin)
    cmake_path(GET _nvcc_bin PARENT_PATH _nvcc_root)
    if (_nvcc_root)
      list(APPEND _out_list "${_nvcc_root}")
    endif()
    file(REAL_PATH "${_norm_nvcc}" _real_nvcc)
    cmake_path(GET _real_nvcc PARENT_PATH _real_nvcc_bin)
    cmake_path(GET _real_nvcc_bin PARENT_PATH _real_nvcc_root)
    if (_real_nvcc_root)
      list(APPEND _out_list "${_real_nvcc_root}")
    endif()
  endif()
  set(${list_var} "${_out_list}" PARENT_SCOPE)
endfunction()

function(_cuda_coop_tile_discover_cuda_13_5 out_var)
  set(${out_var} "" PARENT_SCOPE)
  _cuda_coop_tile_resolve_explicit_cuda_root(_explicit_cuda_root)
  if (NOT "${_explicit_cuda_root}" STREQUAL "")
    set(${out_var} "${_explicit_cuda_root}" PARENT_SCOPE)
    return()
  endif()

  set(_candidates)
  foreach (_var CUDA_ROOT CUDA_HOME CUDA_PATH CUDA_TOOLKIT_PATH)
    if (NOT "$ENV{${_var}}" STREQUAL "")
      _cuda_coop_tile_normalize_path("$ENV{${_var}}" _env_candidate)
      list(APPEND _candidates "${_env_candidate}")
    endif()
  endforeach()

  if (DEFINED CMAKE_CUDA_COMPILER AND NOT "${CMAKE_CUDA_COMPILER}" STREQUAL "")
    _cuda_coop_tile_append_nvcc_roots(_candidates "${CMAKE_CUDA_COMPILER}")
  endif()
  if (NOT "$ENV{CUDACXX}" STREQUAL "")
    _cuda_coop_tile_append_nvcc_roots(_candidates "$ENV{CUDACXX}")
  endif()

  find_program(_path_nvcc NAMES nvcc PATHS ENV PATH NO_DEFAULT_PATH NO_CACHE)
  if (_path_nvcc)
    _cuda_coop_tile_append_nvcc_roots(_candidates "${_path_nvcc}")
    unset(_path_nvcc)
  endif()

  if (NOT "$ENV{CUDA_PATH_V13_5}" STREQUAL "")
    _cuda_coop_tile_normalize_path("$ENV{CUDA_PATH_V13_5}" _v13_5_candidate)
    list(APPEND _candidates "${_v13_5_candidate}")
  endif()

  if (WIN32 AND NOT "$ENV{ProgramFiles}" STREQUAL "")
    _cuda_coop_tile_normalize_path("$ENV{ProgramFiles}" _program_files)
    list(
      APPEND _candidates
      "${_program_files}/NVIDIA GPU Computing Toolkit/CUDA/v13.5"
    )
    file(
      GLOB _win_ctks
      LIST_DIRECTORIES true
      "${_program_files}/NVIDIA GPU Computing Toolkit/CUDA/v13.5*"
    )
    if (_win_ctks)
      list(SORT _win_ctks ORDER DESCENDING)
      list(APPEND _candidates ${_win_ctks})
    endif()
  else()
    list(APPEND _candidates "/usr/local/cuda-13.5")
    file(GLOB _unix_ctks LIST_DIRECTORIES true "/usr/local/cuda-13.5*")
    if (_unix_ctks)
      list(SORT _unix_ctks ORDER DESCENDING)
      list(APPEND _candidates ${_unix_ctks})
    endif()
    list(APPEND _candidates "/usr/local/cuda")
  endif()

  foreach (_candidate IN LISTS _candidates)
    _cuda_coop_tile_is_cuda_13_5_root("${_candidate}" _is_13_5)
    if (_is_13_5)
      set(${out_var} "${_candidate}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
endfunction()
