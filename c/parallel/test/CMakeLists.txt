cccl_get_c2h()

function(cccl_c_parallel_add_test target_name_var source)
  get_filename_component(target_name "${source}" NAME_WE)
  string(
    REGEX REPLACE
    "test_([^.]*)"
    "cccl.c.parallel.test.\\1"
    target_name
    "${target_name}"
  )
  set(target_name_var ${target_name} PARENT_SCOPE)

  cccl_add_executable(
    ${target_name}
    ADD_CTEST
    NO_METATARGETS
    DIALECT 20
    SOURCES "${source}" "${CMAKE_CURRENT_LIST_DIR}/support/crash_report.cpp"
  )

  set_target_properties(${target_name} PROPERTIES CUDA_RUNTIME_LIBRARY STATIC)
  target_link_libraries(
    ${target_name}
    PRIVATE
      cccl.compiler_interface
      cccl.c.parallel
      CUDA::cudart_static
      CUDA::nvrtc
      cccl.c2h.main
  )

  if (WIN32)
    # crash_report.cpp symbolizes the faulting stack via dbghelp.
    target_link_libraries(${target_name} PRIVATE dbghelp)
    # Sources are already compiled with /Z7, but without /DEBUG the linker emits
    # no PDB and a crash report can only show module+offset. ~19 MB per test.
    target_link_options(${target_name} PRIVATE /DEBUG)
  endif()

  # Get the first CUDA include directory only
  list(GET CUDAToolkit_INCLUDE_DIRS 0 CUDA_FIRST_INCLUDE_DIR)
  target_compile_definitions(
    ${target_name}
    PRIVATE
      TEST_CUB_PATH="-I${CCCL_SOURCE_DIR}/cub"
      TEST_THRUST_PATH="-I${CCCL_SOURCE_DIR}/thrust"
      TEST_LIBCUDACXX_PATH="-I${CCCL_SOURCE_DIR}/libcudacxx/include"
      TEST_CTK_PATH="-I${CUDA_FIRST_INCLUDE_DIR}"
      TEST_INCLUDE_PATH="${CMAKE_CURRENT_SOURCE_DIR}"
  )
endfunction()

file(
  GLOB test_srcs
  RELATIVE "${CMAKE_CURRENT_LIST_DIR}"
  CONFIGURE_DEPENDS
  *.cu
  *.cpp
)

foreach (test_src IN LISTS test_srcs)
  cccl_c_parallel_add_test(test_target "${test_src}")
endforeach()

# The c2h runner initializes CUDA, which would hide a leaked primary context reference.
cccl_add_executable(
  cccl.c.parallel.test.context
  ADD_CTEST
  NO_METATARGETS
  DIALECT 20
  SOURCES context/primary_context.cpp
)
target_link_libraries(
  cccl.c.parallel.test.context
  PRIVATE
    cccl.compiler_interface
    cccl.c.parallel
    CUDA::cuda_driver
    Catch2::Catch2WithMain
)
