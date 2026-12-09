# libcufp: the out-of-line build of the cuda:: floating-point component.
#
# <cuda/fpmp> and <cuda/fpemu> are header-only by default. A program compiled
# with CCCL_FPMP_LIB=1 calls extern "C" entry points instead of inlining every
# operation; this directory builds the library that defines those entry points.
#
# The project is self-contained and can be configured on its own:
#
#   cmake -S lib/fp -B <build> [-DCCCL_FP_ENABLE_DEVICE=ON]
#
# Targets:
#   cccl.fp.host     host archive                           libcufp_host.a
#   cccl.fp.static   device archive, relocatable code for   libcufp_static.a
#                    CMAKE_CUDA_ARCHITECTURES
#   cccl.fp.lto      device archive, LTO-IR for             libcufp_lto_cc<arch>.a
#                    CCCL_FP_LTO_ARCH
#
# cccl_fp_add_custom_objects() compiles the same sources with options supplied
# by the caller, for builds that none of the targets above covers.
cmake_minimum_required(VERSION 3.21)

project(CCCL_FP LANGUAGES CXX)

option(CCCL_FP_ENABLE_HOST "Build the host archive of libcufp." ON)
option(
  CCCL_FP_ENABLE_DEVICE
  "Build the device archives of libcufp (requires a CUDA compiler)."
  OFF
)
set(
  CCCL_FP_LTO_ARCH
  "80"
  CACHE STRING
  "Virtual architecture(s) of the LTO-IR in cccl.fp.lto, lowest first."
)

# cccl_fp_get_sources(<out_var>)
#
# Absolute paths of the library sources.
function(cccl_fp_get_sources out_var)
  set(sources)
  foreach (source IN ITEMS "src/fpemu_lib.cpp" "src/fpmp_lib.cpp")
    list(APPEND sources "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/${source}")
  endforeach()
  set(${out_var} "${sources}" PARENT_SCOPE)
endfunction()

# TEMPORARY, inherited from the prototype build: src/fpmp_lib.cpp is generated
# for several revisions of the headers and selects the kernels that exist with
# these macros. They go away once the source is generated from this tree.
function(_cccl_fp_get_level_definitions out_var)
  get_property(definitions GLOBAL PROPERTY _CCCL_FP_LEVEL_DEFINITIONS)
  if (NOT definitions)
    set(
      header_dir
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../libcudacxx/include/cuda/__fp"
    )
    file(GLOB headers "${header_dir}/*.h")
    foreach (
      probe
      IN
      ITEMS
        "CVT_LEVELS:__fpmp2_high_to_double"
        "REMAINDER_LEVELS:__fpmp2_high_fmod"
        "HIGH_SQRT_LEVELS:__fpmp2_high_sqrt"
        "HIGH_MATH_LEVELS:__fpmp2_high_sin"
    )
      string(REPLACE ":" ";" probe "${probe}")
      list(GET probe 0 name)
      list(GET probe 1 symbol)
      set(found 0)
      foreach (header IN LISTS headers)
        file(STRINGS "${header}" hit REGEX "${symbol}" LIMIT_COUNT 1)
        if (hit)
          set(found 1)
          break()
        endif()
      endforeach()
      list(APPEND definitions "FPDEV_CCCL_HAS_${name}=${found}")
    endforeach()
    set_property(GLOBAL PROPERTY _CCCL_FP_LEVEL_DEFINITIONS "${definitions}")
  endif()
  set(${out_var} "${definitions}" PARENT_SCOPE)
endfunction()

# What every build of the library needs, whatever its kind: the macros that turn
# the headers into definitions of the entry points, the include paths, and no
# fusing of a multiply and an add by the host compiler, which the error-free
# transformations do not survive.
function(_cccl_fp_configure_target target)
  set(fp_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  _cccl_fp_get_level_definitions(level_definitions)
  target_compile_definitions(
    ${target}
    PRIVATE _CCCL_FPMP_BUILD_LIB _CCCL_FPEMU_BUILD_LIB ${level_definitions}
  )
  target_include_directories(
    ${target}
    PRIVATE "${fp_dir}/src" "${fp_dir}/../../libcudacxx/include"
  )
  target_compile_options(
    ${target}
    PRIVATE
      $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-ffp-contract=off>
      $<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<NOT:$<PLATFORM_ID:Windows>>>:-Xcompiler=-ffp-contract=off>
  )
  set_target_properties(
    ${target}
    PROPERTIES
      CXX_STANDARD 17
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED ON
      CUDA_EXTENSIONS OFF
  )
endfunction()

# cccl_fp_add_custom_objects(<name> [LANGUAGE <CXX|CUDA>] [OPTIONS <string>])
#
# Creates the OBJECT library <name> from the sources of libcufp, compiled with
# what every build of the library needs (see _cccl_fp_configure_target) followed
# by the caller's options. Nothing else is added: no position independent code,
# no architecture, no archive step. $<TARGET_OBJECTS:<name>> is the result.
#
# LANGUAGE defaults to CXX. With CUDA the language must already be enabled, and
#   the sources are compiled as CUDA in the calling directory, so that directory
#   cannot also compile them as CXX.
# OPTIONS is one command-line string, appended after every other flag of the
#   target. It is passed on as written: a list would lose repeated entries.
function(cccl_fp_add_custom_objects name)
  cmake_parse_arguments(CFACO "" "LANGUAGE;OPTIONS" "" ${ARGN})
  if (NOT CFACO_LANGUAGE)
    set(CFACO_LANGUAGE CXX)
  endif()

  cccl_fp_get_sources(sources)
  add_library(${name} OBJECT ${sources})
  _cccl_fp_configure_target(${name})

  if (CFACO_LANGUAGE STREQUAL "CUDA")
    get_property(languages GLOBAL PROPERTY ENABLED_LANGUAGES)
    if (NOT CUDA IN_LIST languages)
      message(
        FATAL_ERROR
        "cccl_fp_add_custom_objects(${name} LANGUAGE CUDA) needs enable_language(CUDA)."
      )
    endif()
    set_source_files_properties(${sources} PROPERTIES LANGUAGE CUDA)
    set_target_properties(${name} PROPERTIES CUDA_ARCHITECTURES OFF)
  elseif (NOT CFACO_LANGUAGE STREQUAL "CXX")
    message(
      FATAL_ERROR
      "cccl_fp_add_custom_objects: LANGUAGE must be CXX or CUDA, got '${CFACO_LANGUAGE}'."
    )
  endif()

  if (CFACO_OPTIONS)
    target_compile_options(${name} PRIVATE "SHELL:${CFACO_OPTIONS}")
  endif()
endfunction()

if (CCCL_FP_ENABLE_HOST)
  cccl_fp_get_sources(_cccl_fp_sources)
  add_library(cccl.fp.host STATIC ${_cccl_fp_sources})
  _cccl_fp_configure_target(cccl.fp.host)
  set_target_properties(
    cccl.fp.host
    PROPERTIES
      OUTPUT_NAME cufp_host
      POSITION_INDEPENDENT_CODE ON
      ARCHIVE_OUTPUT_DIRECTORY "${CCCL_FP_BINARY_DIR}/lib"
  )
endif()

# The device archives compile the same sources as CUDA. The LANGUAGE property of
# a source file is scoped to a directory, hence the directory of their own.
if (CCCL_FP_ENABLE_DEVICE)
  add_subdirectory(device)
endif()
