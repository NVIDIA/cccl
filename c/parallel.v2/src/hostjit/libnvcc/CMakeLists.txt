if (DEFINED LIBNVCC_CPM_CMAKE_PATH AND EXISTS "${LIBNVCC_CPM_CMAKE_PATH}")
  include("${LIBNVCC_CPM_CMAKE_PATH}")
else()
  find_file(
    LIBNVCC_CPM_CMAKE_PATH
    NAMES CPM.cmake
    PATHS ${CMAKE_MODULE_PATH}
    NO_DEFAULT_PATH
  )
  if (LIBNVCC_CPM_CMAKE_PATH)
    include("${LIBNVCC_CPM_CMAKE_PATH}")
  else()
    message(
      FATAL_ERROR
      "CPM.cmake not found. Set LIBNVCC_CPM_CMAKE_PATH or add it to CMAKE_MODULE_PATH."
    )
  endif()
endif()

if (MSVC AND CMAKE_BUILD_TYPE STREQUAL "Debug")
  message(
    FATAL_ERROR
    "libnvcc does not support Debug builds on Windows. "
    "The statically-linked LLVM Debug build is too large and causes stack "
    "overflows at runtime. Use MinSizeRel, Release, or RelWithDebInfo instead."
  )
endif()

set(
  LIBNVCC_LLVM_ROOT
  ""
  CACHE PATH
  "Environment of pixi.toml in this directory. If empty, LLVM is built from source."
)

if (LIBNVCC_LLVM_ROOT)
  # Clang's static libraries in this tree name the shared libLLVM as their
  # dependency. Link every archive by file instead: the linker takes the
  # objects that libnvcc needs.
  file(
    GLOB _libnvcc_llvm_libs
    "${LIBNVCC_LLVM_ROOT}/lib/libLLVM*.a"
    "${LIBNVCC_LLVM_ROOT}/lib/libclang*.a"
    "${LIBNVCC_LLVM_ROOT}/lib/liblld*.a"
  )
  set(
    _libnvcc_llvm_libs
    "$<LINK_GROUP:RESCAN,${_libnvcc_llvm_libs}>"
    # conda-forge builds LLVM with zlib and zstd.
    "${LIBNVCC_LLVM_ROOT}/lib/libz.a"
    "${LIBNVCC_LLVM_ROOT}/lib/libzstd.a"
  )
  set(_libnvcc_llvm_include_dirs "${LIBNVCC_LLVM_ROOT}/include")

  # The linker must be as new as the assembler that made these archives. The
  # GNU ld 2.40 of the wheel image changes their `push` of a GOT entry into a
  # call. Link with the GNU ld of the same environment. Not with its LLD, which
  # does not run the `.ctors` constructors of libnvfatbin_static.a.
  set(_libnvcc_llvm_link_options "-B${LIBNVCC_LLVM_ROOT}/bin")

  # conda-forge's LLD initializes every LLVM target, and that links every
  # backend into libnvcc. libnvcc uses X86 and NVPTX only: give the
  # initializers of the other targets an empty body.
  file(
    STRINGS "${LIBNVCC_LLVM_ROOT}/include/llvm/Config/Targets.def"
    _libnvcc_unused_targets
    REGEX "^LLVM_TARGET"
  )
  list(TRANSFORM _libnvcc_unused_targets REPLACE "LLVM_TARGET\\((.*)\\)" "\\1")
  list(REMOVE_ITEM _libnvcc_unused_targets X86 NVPTX)
  set(
    _libnvcc_unused_targets_cpp
    "${CMAKE_CURRENT_BINARY_DIR}/unused_targets.cpp"
  )
  file(WRITE "${_libnvcc_unused_targets_cpp}" "")
  set(
    _libnvcc_initializers
    TargetInfo
    Target
    TargetMC
    AsmPrinter
    AsmParser
  )
  foreach (_target IN LISTS _libnvcc_unused_targets)
    foreach (_part IN LISTS _libnvcc_initializers)
      file(
        APPEND "${_libnvcc_unused_targets_cpp}"
        "extern \"C\" __attribute__((visibility(\"hidden\"))) void LLVMInitialize${_target}${_part}() {}\n"
      )
    endforeach()
  endforeach()
  file(GLOB _libnvcc_clang_resource_dir "${LIBNVCC_LLVM_ROOT}/lib/clang/*")
  set(_libnvcc_clang_headers_dir "${_libnvcc_clang_resource_dir}/include")
else()
  if (DEFINED HOSTJIT_LLVM_VERSION AND NOT DEFINED LIBNVCC_LLVM_VERSION)
    set(_libnvcc_llvm_version_default "${HOSTJIT_LLVM_VERSION}")
  else()
    set(_libnvcc_llvm_version_default "llvmorg-22.1.1")
  endif()
  set(
    LIBNVCC_LLVM_VERSION
    "${_libnvcc_llvm_version_default}"
    CACHE STRING
    "LLVM release tag to fetch"
  )

  # The release tarball, not a git clone: CMake's shallow clone fetches every branch and tag.
  string(REPLACE "llvmorg-" "" _libnvcc_llvm_release "${LIBNVCC_LLVM_VERSION}")

  # List options must be set before CPMAddPackage
  set(LLVM_ENABLE_PROJECTS "clang;lld" CACHE STRING "" FORCE)
  set(LLVM_TARGETS_TO_BUILD "X86;NVPTX" CACHE STRING "" FORCE)

  CPMAddPackage(
    NAME llvm_project
    URL
      https://github.com/llvm/llvm-project/releases/download/${LIBNVCC_LLVM_VERSION}/llvm-project-${_libnvcc_llvm_release}.src.tar.xz
    SOURCE_SUBDIR llvm
    EXCLUDE_FROM_ALL YES
    OPTIONS
      "LLVM_BUILD_LLVM_C_DYLIB OFF"
      "LLVM_BUILD_TOOLS OFF"
      "LLVM_BUILD_UTILS OFF"
      "LLVM_BUILD_RUNTIME OFF"
      "LLVM_BUILD_RUNTIMES OFF"
      "LLVM_INCLUDE_BENCHMARKS OFF"
      "LLVM_INCLUDE_DOCS OFF"
      "LLVM_INCLUDE_EXAMPLES OFF"
      "LLVM_INCLUDE_RUNTIMES OFF"
      "LLVM_INCLUDE_TESTS OFF"
      "LLVM_INCLUDE_TOOLS ON"
      "LLVM_INCLUDE_UTILS OFF"
      "LLVM_ENABLE_DIA_SDK OFF"
      "LLVM_ENABLE_ZLIB OFF"
      "LLVM_ENABLE_ZSTD OFF"
      "LLVM_ENABLE_TERMINFO OFF"
      "LLVM_ENABLE_BINDINGS OFF"
      "CLANG_BUILD_TOOLS OFF"
      "CLANG_ENABLE_ARCMT OFF"
      "CLANG_ENABLE_STATIC_ANALYZER OFF"
  )

  # Ensure the clang resource directory exists
  file(
    MAKE_DIRECTORY "${llvm_project_BINARY_DIR}/lib/clang/${LLVM_VERSION_MAJOR}"
  )

  set(
    _libnvcc_llvm_libs
    # LLVM
    LLVMCore
    LLVMSupport
    LLVMIRReader
    LLVMMC
    LLVMObject
    LLVMX86CodeGen
    LLVMX86AsmParser
    LLVMX86Desc
    LLVMX86Info
    LLVMNVPTXCodeGen
    LLVMNVPTXDesc
    LLVMNVPTXInfo
    LLVMLinker
    LLVMPasses
    # Clang
    clangAST
    clangBasic
    clangCodeGen
    clangDriver
    clangFrontend
    clangFrontendTool
    clangLex
    clangParse
    clangSema
    clangEdit
    clangAnalysis
    clangRewrite
    clangSerialization
    # LLD
    $<IF:$<PLATFORM_ID:Windows>,lldCOFF,lldELF>
    lldCommon
  )
  set(
    _libnvcc_llvm_include_dirs
    ${llvm_project_SOURCE_DIR}/llvm/include
    ${llvm_project_BINARY_DIR}/include
    ${llvm_project_SOURCE_DIR}/clang/include
    ${llvm_project_BINARY_DIR}/tools/clang/include
    ${llvm_project_SOURCE_DIR}/lld/include
    ${llvm_project_BINARY_DIR}/tools/lld/include
  )
  set(
    _libnvcc_clang_resource_dir
    "${llvm_project_BINARY_DIR}/lib/clang/${LLVM_VERSION_MAJOR}"
  )
  set(_libnvcc_clang_headers_dir "${llvm_project_SOURCE_DIR}/clang/lib/Headers")
endif()

add_library(libnvcc SHARED compiler.cpp ${_libnvcc_unused_targets_cpp})

target_include_directories(
  libnvcc
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${_libnvcc_llvm_include_dirs}
)

target_compile_definitions(
  libnvcc
  PRIVATE
    CLANG_RESOURCE_DIR="${_libnvcc_clang_resource_dir}"
    CLANG_HEADERS_DIR="${_libnvcc_clang_headers_dir}"
    HOSTJIT_INCLUDE_DIR="${_hostjit_include_dir}"
)

# A toolkit is required because we need to call into nvfatbin/nvjitlink.
# FIXME: Statically link against those libraries individually rather than
# requiring a toolkit.
if (NOT CUDAToolkit_FOUND)
  message(FATAL_ERROR "libnvcc requires a CUDA toolkit")
endif()

target_include_directories(libnvcc PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
cmake_path(GET CUDAToolkit_BIN_DIR PARENT_PATH CUDA_TOOLKIT_ROOT_FROM_CMAKE)
target_compile_definitions(
  libnvcc
  PRIVATE
    CUDA_TOOLKIT_PATH="${CUDA_TOOLKIT_ROOT_FROM_CMAKE}"
    CUDA_SDK_VERSION="${CUDAToolkit_VERSION_MAJOR}.0"
)

# Link against LLVM/Clang/LLD
target_link_options(libnvcc PRIVATE ${_libnvcc_llvm_link_options})
target_link_libraries(libnvcc PRIVATE ${_libnvcc_llvm_libs})

if (CUDAToolkit_FOUND)
  target_link_libraries(libnvcc PRIVATE CUDA::cuda_driver)
  if (WIN32)
    # On Windows, static CUDA libs are built with /MT which conflicts with
    # the project's dynamic CRT (/MD). Use dynamic variants instead.
    target_link_libraries(libnvcc PRIVATE CUDA::nvJitLink CUDA::nvfatbin)
  else()
    # Prefer static CUDA libs on Linux for self-contained binaries. If the
    # toolchain (e.g. lite/pip CUDA installs or some Docker images) only ships
    # the dynamic variants, fall back to those rather than failing configure.
    foreach (_cudalib nvptxcompiler nvfatbin)
      if (TARGET "CUDA::${_cudalib}_static")
        target_link_libraries(libnvcc PRIVATE "CUDA::${_cudalib}_static")
      elseif (TARGET "CUDA::${_cudalib}")
        target_link_libraries(libnvcc PRIVATE "CUDA::${_cudalib}")
      else()
        message(
          FATAL_ERROR
          "libnvcc needs CUDA::${_cudalib}[_static] but neither variant was "
          "found by FindCUDAToolkit. Install the full CUDA toolkit "
          "(libnvfatbin-dev or equivalent)."
        )
      endif()
    endforeach()

    # nvJitLink is the exception: it must be linked *dynamically*. A statically
    # linked nvJitLink is frozen at the build image's CTK version, which can be
    # older than the LTO-IR (NVVM) container libnvcc's LLVM emits; nvJitLink
    # then rejects it at runtime with "NVVM_ERROR_INVALID_INPUT in
    # nvvmAddNVVMContainerToProgram, may need newer version of nvJitLink
    # library". Linking dynamically resolves libnvJitLink.so from the
    # nvidia-nvjitlink runtime package instead (auditwheel is configured to
    # exclude it from the wheel, so the installed package supplies it), which
    # tracks the newest published nvJitLink and stays compatible with the
    # container. There is deliberately no static fallback: it would build
    # successfully and then fail at run time.
    if (TARGET CUDA::nvJitLink)
      target_link_libraries(libnvcc PRIVATE CUDA::nvJitLink)
    else()
      message(
        FATAL_ERROR
        "libnvcc needs the shared CUDA::nvJitLink but FindCUDAToolkit did not "
        "find it. Install the full CUDA toolkit (libnvjitlink-dev or "
        "equivalent); the static variant is not a usable substitute."
      )
    endif()
  endif()
endif()

if (NOT MSVC)
  target_compile_options(libnvcc PRIVATE -fno-rtti)
endif()

if (NOT WIN32)
  # libnvcc statically links its own copies of LLVM, Clang and LLD. By default
  # every one of those tens of thousands of symbols is exported from the shared
  # object with default visibility. When another module in the same process also
  # exports LLVM symbols -- notably numba-cuda-mlir's libMLIRPythonCAPI.so, which
  # is loaded RTLD_GLOBAL and ships an ABI-incompatible LLVM -- the dynamic
  # linker can interpose libnvcc's *own* internal calls into that foreign LLVM,
  # crashing during code generation (e.g. SelectionDAG::getNode reaching a
  # mismatched MachinePointerInfo::getAddrSpace). Localize the symbols that come
  # from the static LLVM/Clang/LLD archives so libnvcc exports only its own
  # libnvcc* C API and all of its LLVM references bind internally.
  target_link_options(libnvcc PRIVATE LINKER:--exclude-libs,ALL)
endif()

set_target_properties(
  libnvcc
  PROPERTIES
    CXX_STANDARD 20
    PREFIX ""
    POSITION_INDEPENDENT_CODE ON
    WINDOWS_EXPORT_ALL_SYMBOLS ON
)

if (LIBNVCC_LIBRARY_OUTPUT_DIRECTORY)
  set_target_properties(
    libnvcc
    PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${LIBNVCC_LIBRARY_OUTPUT_DIRECTORY}"
      ARCHIVE_OUTPUT_DIRECTORY "${LIBNVCC_LIBRARY_OUTPUT_DIRECTORY}"
      RUNTIME_OUTPUT_DIRECTORY "${LIBNVCC_LIBRARY_OUTPUT_DIRECTORY}"
  )
endif()

# On Windows with multi-config generators (Visual Studio), exclude libnvcc from
# Debug builds — the LLVM Debug build causes stack overflows.
if (MSVC)
  set_target_properties(
    libnvcc
    PROPERTIES EXCLUDE_FROM_DEFAULT_BUILD_DEBUG TRUE
  )
endif()

if (NOT LIBNVCC_HEADER_INSTALL_DESTINATION)
  set(LIBNVCC_HEADER_INSTALL_DESTINATION "include/libnvcc")
endif()
if (NOT LIBNVCC_CLANG_HEADER_INSTALL_DESTINATION)
  set(LIBNVCC_CLANG_HEADER_INSTALL_DESTINATION "include/libnvcc/clang")
endif()

install(
  FILES "${CMAKE_CURRENT_SOURCE_DIR}/include/libnvcc/libnvcc.h"
  DESTINATION "${LIBNVCC_HEADER_INSTALL_DESTINATION}"
)

# --------------------------------------------------------------------------
# Install the Clang headers required by libnvcc consumers.
# --------------------------------------------------------------------------
# Clang CUDA headers we still use from the LLVM source tree.
# We DON'T install device_functions, math, or libdevice_declares — our local
# copies in cuda_minimal/ replace them.
set(
  _clang_cuda_headers_needed
  "${_libnvcc_clang_headers_dir}/__clang_cuda_math_forward_declares.h"
  "${_libnvcc_clang_headers_dir}/__clang_cuda_builtin_vars.h"
  "${_libnvcc_clang_headers_dir}/__clang_cuda_cmath.h"
  "${_libnvcc_clang_headers_dir}/__clang_cuda_intrinsics.h"
  "${_libnvcc_clang_headers_dir}/__clang_cuda_complex_builtins.h"
  "${_libnvcc_clang_headers_dir}/__clang_cuda_texture_intrinsics.h"
)
install(
  FILES ${_clang_cuda_headers_needed}
  DESTINATION "${LIBNVCC_CLANG_HEADER_INSTALL_DESTINATION}"
)

# Clang builtin C headers needed by our stubs and CUDA toolkit headers.
file(GLOB _clang_stddef_headers "${_libnvcc_clang_headers_dir}/__stddef_*.h")
set(
  _clang_c_headers
  "${_libnvcc_clang_headers_dir}/limits.h"
  "${_libnvcc_clang_headers_dir}/stddef.h"
  "${_libnvcc_clang_headers_dir}/stdint.h"
  "${_libnvcc_clang_headers_dir}/__stddef_header_macro.h"
  "${_libnvcc_clang_headers_dir}/float.h"
  "${_libnvcc_clang_headers_dir}/__float_header_macro.h"
  "${_libnvcc_clang_headers_dir}/inttypes.h"
  ${_clang_stddef_headers}
)
install(
  FILES ${_clang_c_headers}
  DESTINATION "${LIBNVCC_CLANG_HEADER_INSTALL_DESTINATION}"
)
