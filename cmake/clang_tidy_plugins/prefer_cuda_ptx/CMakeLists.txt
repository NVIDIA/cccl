list(APPEND CMAKE_MESSAGE_CONTEXT "prefer_cuda_ptx")

enable_language(CUDA)

function(_cccl_create_ptx_catalog_generator)
  macro(remove_flag_from_target _target _flag)
    get_target_property(_target_flags ${_target} COMPILE_OPTIONS)
    if (_target_flags)
      list(REMOVE_ITEM _target_flags ${_flag})
      set_target_properties(
        ${_target}
        PROPERTIES COMPILE_OPTIONS "${_target_flags}"
      )
    endif()
  endmacro()

  # Create a mega file which just includes all of the umbrella headers we care about
  # searching so we can run the catalog generator over it. It should flag any missing
  # traits. This is better (and less error-prone) than checking each header one by one.
  #
  # We do not ever intend to compile this file, we just need:
  #
  # 1. Something we can put in compile_commands.json so clang tooling knows how to compile
  #    libcu++.
  # 2. Something that automatically picks up any new header additions in cuda/ or
  #    cuda/std/.
  block(PROPAGATE dummy_file)
    set(dummy_file "${CMAKE_CURRENT_LIST_DIR}/dummy.cu")
    set(dummy_target cccl.tidy.prefer_cuda_ptx.dummy_target.no_compile)

    add_library("${dummy_target}" OBJECT EXCLUDE_FROM_ALL "${dummy_file}")
    target_compile_definitions("${dummy_target}" PRIVATE CCCL_ENABLE_FPTOOL)
    target_link_libraries(
      "${dummy_target}"
      PRIVATE libcudacxx::libcudacxx $<COMPILE_ONLY:CUDA::cuda_driver>
    )
  endblock()

  block(PROPAGATE generate_target)
    set(generate_target cccl.test.tidy.generate_ptx_catalog)
    add_executable("${generate_target}" generate_ptx_catalog.cpp)
    target_include_directories(
      "${generate_target}"
      PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../
        ${CLANG_INCLUDE_DIRS}
        ${LLVM_INCLUDE_DIRS}
    )
    target_compile_definitions(
      "${generate_target}"
      PRIVATE ${LLVM_DEFINITIONS_LIST}
    )
    target_link_libraries(
      "${generate_target}"
      PRIVATE ${CCCL_LLVM_LIBS} clangTooling clangASTMatchers
    )
    cccl_ensure_metatargets("${generate_target}")
  endblock()

  add_test(
    NAME "${generate_target}"
    COMMAND "${generate_target}" -p "${CMAKE_BINARY_DIR}" "${dummy_file}"
  )
  _cccl_add_build_fixture("${generate_target}")
  _cccl_test_requires_target("${generate_target}" "${generate_target}")

  add_custom_target(
    cccl.tidy.prefer_cuda_ptx.regenerate_catalog
    COMMAND
      "${generate_target}" -p "${CMAKE_BINARY_DIR}" "${dummy_file}"
      --mode=output --output="${CMAKE_CURRENT_LIST_DIR}/ptx_catalog.h"
    COMMENT "regenerating cccl-prefer-cuda-ptx ptx catalog"
  )
endfunction()

cccl_create_clang_tidy_plugin(prefer_cuda_ptx.cpp)

cccl_get_cudatoolkit()

_cccl_create_ptx_catalog_generator()

add_subdirectory(test)
