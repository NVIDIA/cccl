# cccl_fp_add_custom_objects(), for a build of libfpmp that the targets of
# lib/fp do not cover.
#
# A project includes this file and calls the function. It does not add lib/fp
# as a subdirectory, so its build has none of the targets of lib/fp:
#
#   include(<cccl>/lib/fp/cmake/CCCLFpAddCustomObjects.cmake)
#   cccl_fp_add_custom_objects(my_objects)
#   target_compile_options(my_objects PRIVATE <compiler options>)
#
# lib/fp includes this file as well: its libraries are compiled with the same
# settings, those of cccl.fpmp.compiler_interface.
include_guard(GLOBAL)

# The minimum of lib/fp.
cmake_minimum_required(VERSION 4.0)

# What every build of the library needs:
# - _CCCL_FPMP_BUILD_LIB makes <cuda/fpmp> define the entry points.
# - -ffp-contract=off: the results are wrong if the compiler fuses a multiply
#   and an add into one instruction. It is added for GCC and Clang, and for
#   nvcc except on Windows: nvcc hands it to its host compiler. With any other
#   compiler, put its equivalent into CMAKE_CXX_FLAGS or CMAKE_CUDA_FLAGS.
add_library(cccl.fpmp.compiler_interface INTERFACE)
target_compile_definitions(
  cccl.fpmp.compiler_interface
  INTERFACE _CCCL_FPMP_BUILD_LIB
)
cmake_path(GET CMAKE_CURRENT_LIST_DIR PARENT_PATH _cccl_fp_dir)
target_include_directories(
  cccl.fpmp.compiler_interface
  INTERFACE "${_cccl_fp_dir}/src" "${_cccl_fp_dir}/../../libcudacxx/include"
)
unset(_cccl_fp_dir)
target_compile_options(
  cccl.fpmp.compiler_interface
  INTERFACE
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-ffp-contract=off>
    $<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<NOT:$<PLATFORM_ID:Windows>>>:-ffp-contract=off>
)

# cccl_fp_add_custom_objects(<name> [LANGUAGE <CXX|CUDA>])
#
# Creates the OBJECT library <name> from the source of the library, compiled
# as C++17 with the settings of cccl.fpmp.compiler_interface.
# $<TARGET_OBJECTS:<name>> is the result. The caller adds its own options with
# target_compile_options().
#
# LANGUAGE defaults to CXX. For CUDA the caller enables the language first,
#   because CMake does not allow enable_language() inside a function, and the
#   compiler must be nvcc. Device code that calls the entry points is linked
#   with relocatable device code: CUDA_SEPARABLE_COMPILATION on <name> and on
#   the target that calls them.
function(cccl_fp_add_custom_objects name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "LANGUAGE" "")
  if (arg_UNPARSED_ARGUMENTS)
    message(
      FATAL_ERROR
      "cccl_fp_add_custom_objects(${name}): unexpected arguments: ${arg_UNPARSED_ARGUMENTS}."
    )
  endif()

  if (NOT arg_LANGUAGE)
    set(arg_LANGUAGE "CXX")
  endif()

  if (NOT (arg_LANGUAGE STREQUAL "CUDA" OR arg_LANGUAGE STREQUAL "CXX"))
    message(
      FATAL_ERROR
      "cccl_fp_add_custom_objects: LANGUAGE must be CXX or CUDA, got '${arg_LANGUAGE}'."
    )
  endif()

  set(source "fpmp_lib.cpp")
  if (arg_LANGUAGE STREQUAL "CUDA")
    if (NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
      message(
        FATAL_ERROR
        "cccl_fp_add_custom_objects(${name} LANGUAGE CUDA) needs enable_language(CUDA) before the call, with nvcc as the compiler (CMAKE_CUDA_COMPILER_ID is '${CMAKE_CUDA_COMPILER_ID}')."
      )
    endif()
    set(source "fpmp_lib.cu")
  endif()

  # The caller is another project: the source is found from the place of this
  # file, and the language standard is set on the target.
  cmake_path(GET CMAKE_CURRENT_FUNCTION_LIST_DIR PARENT_PATH fp_dir)
  add_library(${name} OBJECT "${fp_dir}/src/${source}")
  target_link_libraries(
    ${name}
    PRIVATE $<BUILD_LOCAL_INTERFACE:cccl.fpmp.compiler_interface>
  )
  set_target_properties(
    ${name}
    PROPERTIES
      ${arg_LANGUAGE}_STANDARD 17
      ${arg_LANGUAGE}_STANDARD_REQUIRED ON
      ${arg_LANGUAGE}_EXTENSIONS OFF
  )
endfunction()
