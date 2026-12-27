# This file defines the `cccl_build_compiler_targets()` function, which
# creates the following interface targets:
#
# cccl.compiler_interface
# - Interface target providing compiler-specific options needed to build
#   CCCL's tests, examples, etc. for the current CMAKE_CUDA_STANDARD.
#   This includes warning flags and the like.
#
# cccl.compiler_interface.libcxx
# - Only defined if CCCL_USE_LIBCXX is enabled. Interface target that selects
#   libc++ as the standard library. It is part of cccl.compiler_interface.
#   Dependencies that are compiled as part of the build link it directly:
#   they need the same standard library as CCCL's targets, but not the
#   warning flags.

# sccache cannot handle the -Fd option generating pdb files
set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT Embedded)

option(CCCL_ENABLE_EXCEPTIONS "Enable exceptions within CCCL libraries." ON)
option(CCCL_ENABLE_RTTI "Enable RTTI within CCCL libraries." ON)
option(CCCL_ENABLE_WERROR "Treat warnings as errors for CCCL targets." ON)
option(
  CCCL_ENABLE_PRAGMA_SYSTEM_HEADER
  "When OFF, disables the system header pragma in CCCL headers so that their warnings are visible."
  OFF
)
option(CCCL_ENABLE_PTXAS_WARNINGS "Enable ptxas warnings" OFF) # currently used only in CUB

option(CCCL_ENABLE_FASTMATH "Enable fast math for internal CCCL testing." OFF)
# Internal testing option; users should set CMAKE_CUDA_FLAGS instead.
mark_as_advanced(CCCL_ENABLE_FASTMATH)

function(
  cccl_build_compiler_interface
  interface_target
  cuda_compile_options
  cxx_compile_options
  compile_defs
)
  # We test to see if C++ compiler options exist using try-compiles in the CXX lang, and then reuse those flags as
  # -Xcompiler flags for CUDA targets. This requires that the CXX compiler and CUDA_HOST compilers are the same when
  # using nvcc.
  if (CCCL_TOPLEVEL_PROJECT AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    set(cuda_host_matches_cxx_compiler FALSE)
    if (CMAKE_VERSION VERSION_GREATER_EQUAL 3.31)
      set(
        host_info
        "${CMAKE_CUDA_HOST_COMPILER} (${CMAKE_CUDA_HOST_COMPILER_ID} ${CMAKE_CUDA_HOST_COMPILER_VERSION})"
      )
      set(
        cxx_info
        "${CMAKE_CXX_COMPILER} (${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})"
      )
      if (
        CMAKE_CUDA_HOST_COMPILER_ID STREQUAL CMAKE_CXX_COMPILER_ID
        AND
          CMAKE_CUDA_HOST_COMPILER_VERSION
            VERSION_EQUAL
            CMAKE_CXX_COMPILER_VERSION
      )
        set(cuda_host_matches_cxx_compiler TRUE)
      endif()
    else() # CMake < 3.31 doesn't have the CMAKE_CUDA_HOST_COMPILER_ID/VERSION variables
      set(host_info "${CMAKE_CUDA_HOST_COMPILER}")
      set(cxx_info "${CMAKE_CXX_COMPILER}")
      if (CMAKE_CUDA_HOST_COMPILER STREQUAL CMAKE_CXX_COMPILER)
        set(cuda_host_matches_cxx_compiler TRUE)
      endif()
    endif()

    if (NOT cuda_host_matches_cxx_compiler)
      message(
        FATAL_ERROR
        "CCCL developer builds require that CMAKE_CUDA_HOST_COMPILER matches "
        "CMAKE_CXX_COMPILER when using nvcc:\n"
        "CMAKE_CUDA_COMPILER: ${CMAKE_CUDA_COMPILER}\n"
        "CMAKE_CUDA_HOST_COMPILER: ${host_info}\n"
        "CMAKE_CXX_COMPILER: ${cxx_info}\n"
        "Rerun cmake with \"-DCMAKE_CUDA_HOST_COMPILER=${CMAKE_CXX_COMPILER}\".\n"
        "Alternatively, configure the CUDAHOSTCXX and CXX environment variables to match.\n"
      )
    endif()
  endif()

  add_library(${interface_target} INTERFACE)

  foreach (cuda_option IN LISTS cuda_compile_options)
    target_compile_options(
      ${interface_target}
      INTERFACE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:${cuda_option}>
    )
  endforeach()

  foreach (cxx_option IN LISTS cxx_compile_options)
    target_compile_options(
      ${interface_target}
      INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:${cxx_option}>
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=${cxx_option}>
    )
  endforeach()

  target_compile_definitions(${interface_target} INTERFACE ${compile_defs})
endfunction()

function(cccl_build_compiler_targets)
  set(cuda_compile_options)
  set(cxx_compile_options)
  set(cxx_compile_definitions)
  set(cxx_extension_options)

  list(APPEND cuda_compile_options "-Xcudafe=--display_error_number")
  list(APPEND cuda_compile_options "-Wno-deprecated-gpu-targets")
  # Some constexpr functions of libcu++ check for constant evaluation, but not all of their specializations can be
  # constexpr, e.g. the operators of `cuda::std::complex<__half>`. Users do not see these warnings, because the headers
  # are system headers, which _CCCL_NO_SYSTEM_HEADER below disables.
  list(APPEND cuda_compile_options "--diag-suppress=3060,3206")
  # libcu++ uses `static operator()` and `if consteval` before C++23 when the compiler supports them. Users do not see
  # these warnings either, because the headers are system headers.
  list(APPEND cuda_compile_options "--diag-suppress=342,3215")
  if (CCCL_ENABLE_WERROR)
    list(APPEND cuda_compile_options "-Xcudafe=--promote_warnings")
  endif()
  if (CCCL_ENABLE_TILE)
    list(APPEND cuda_compile_options "--enable-tile")
  endif()
  if (CCCL_ENABLE_FASTMATH)
    list(APPEND cuda_compile_options "--use_fast_math")
  endif()

  if (NOT CCCL_ENABLE_PRAGMA_SYSTEM_HEADER)
    # Ensure that we build our tests without treating ourself as system header
    list(APPEND cxx_compile_definitions "_CCCL_NO_SYSTEM_HEADER")
  endif()

  if (NOT CCCL_ENABLE_EXCEPTIONS)
    list(APPEND cxx_compile_definitions "CCCL_DISABLE_EXCEPTIONS")
  endif()

  if (NOT CCCL_ENABLE_RTTI)
    list(APPEND cxx_compile_definitions "CCCL_DISABLE_RTTI")
  endif()

  if ("MSVC" STREQUAL "${CMAKE_CXX_COMPILER_ID}")
    list(APPEND cuda_compile_options "--use-local-env")
    list(APPEND cxx_compile_options "/bigobj")
    list(APPEND cxx_compile_definitions "_ENABLE_EXTENDED_ALIGNED_STORAGE")
    list(APPEND cxx_compile_definitions "NOMINMAX")

    append_option_if_available("/W4" cxx_compile_options)
    # Treat all warnings as errors. This is only supported on Release builds,
    # as `nv_exec_check_disable` doesn't seem to work with MSVC debug iterators
    # and spurious warnings are emitted.
    # See NVIDIA/thrust#1273, NVBug 3129879.
    if (CCCL_ENABLE_WERROR)
      if (CMAKE_BUILD_TYPE STREQUAL "Release")
        append_option_if_available("/WX" cxx_compile_options)
      endif()
    endif()

    # Suppress overly-pedantic/unavoidable warnings brought in with /W4:
    # C4324: structure was padded due to alignment specifier
    append_option_if_available("/wd4324" cxx_compile_options)
    # C4505: unreferenced local function has been removed
    # The CUDA `host_runtime.h` header emits this for
    # `__cudaUnregisterBinaryUtil`.
    append_option_if_available("/wd4505" cxx_compile_options)
    # C4706: assignment within conditional expression
    # MSVC doesn't provide an opt-out for this warning when the assignment is
    # intentional. Clang will warn for these, but suppresses the warning when
    # double-parentheses are used around the assignment. We'll let Clang catch
    # unintentional assignments and suppress all such warnings on MSVC.
    append_option_if_available("/wd4706" cxx_compile_options)

    # MSVC STL assumes that `allocator_traits`'s allocator will use raw pointers,
    # and the `__DECLSPEC_ALLOCATOR` macro causes issues with thrust's universal
    # allocators:
    #   warning C4494: 'std::allocator_traits<_Alloc>::allocate' :
    #      Ignoring __declspec(allocator) because the function return type is not
    #      a pointer or reference
    # See https://github.com/microsoft/STL/issues/696
    append_option_if_available("/wd4494" cxx_compile_options)

    # Get error messages with a little arrow indicating the error location more exactly
    append_option_if_available("/diagnostics:caret" cxx_compile_options)

    if (MSVC_TOOLSET_VERSION LESS 143)
      # winbase.h(9572): warning C5105: macro expansion producing 'defined' has undefined behavior
      append_option_if_available("/wd5105" cxx_compile_options)
    endif()
  else()
    list(APPEND cuda_compile_options "-Wreorder")

    if (CCCL_ENABLE_WERROR)
      append_option_if_available("-Werror" cxx_compile_options)
    endif()

    append_option_if_available("-Wall" cxx_compile_options)
    append_option_if_available("-Wextra" cxx_compile_options)
    append_option_if_available("-Wreorder" cxx_compile_options)
    append_option_if_available("-Winit-self" cxx_compile_options)
    append_option_if_available("-Woverloaded-virtual" cxx_compile_options)
    append_option_if_available("-Wcast-qual" cxx_compile_options)
    append_option_if_available("-Wpointer-arith" cxx_compile_options)
    append_option_if_available("-Wunused-local-typedefs" cxx_compile_options)
    append_option_if_available("-Wvla" cxx_compile_options)

    # Clang-only
    append_option_if_available("-Wnvcc-compat" cxx_compile_options)
    append_option_if_available("-Wimplicit-fallthrough" cxx_compile_options)
    append_option_if_available(
      "-fdiagnostics-show-template-tree"
      cxx_compile_options
    )
    append_option_if_available("-Wignored-qualifiers" cxx_compile_options)
    append_option_if_available(
      "-Wmissing-field-initializers"
      cxx_compile_options
    )
    # Inundated with error: ISO C++11 requires at least one argument for the "..." in a
    # variadic macro for _CCCL_REQUIRES_EXPR(), so cannot enable this.
    #
    # append_option_if_available("-pedantic" cxx_compile_options)
    append_option_if_available("-Wsign-compare" cxx_compile_options)
    append_option_if_available(
      "-Warray-bounds-pointer-arithmetic"
      cxx_compile_options
    )
    append_option_if_available("-Wassign-enum" cxx_compile_options)
    append_option_if_available("-Wformat-pedantic" cxx_compile_options)
    append_option_if_available("-Walloc-size" cxx_compile_options)
    append_option_if_available("-Walloc-zero" cxx_compile_options)
    append_option_if_available("-Wtsan" cxx_compile_options)
    append_option_if_available("-Wenum-conversion" cxx_compile_options)
    append_option_if_available("-Wpacked" cxx_compile_options)
    # Clang and GCC
    append_option_if_available(
      "-ftemplate-backtrace-limit=0"
      cxx_compile_options
    )
    append_option_if_available("-fmacro-backtrace-limit=0" cxx_compile_options)
    # Disable GNU extensions (flag is clang only)
    append_option_if_available("-Wgnu" cxx_compile_options)
    append_option_if_available("-Wno-gnu-line-marker" cxx_compile_options) # WAR 3916341
    # Calling a variadic macro with zero args is a GNU extension until C++20,
    # but the THRUST_PP_ARITY macro is used with zero args. Need to see if this
    # is a real problem worth fixing.
    append_option_if_available(
      "-Wno-gnu-zero-variadic-macro-arguments"
      cxx_compile_options
    )

    # Strict warnings: catch shadowed variables, missing virtual destructors,
    # implicit float-to-double, and format string issues.
    # Note: -Wpedantic is intentionally omitted — nvcc's preprocessor emits
    # GCC-style line directives that trigger unavoidable pedantic warnings.
    # Note: -Wnull-dereference is intentionally omitted — GCC produces many
    # false positives in system headers (e.g. streambuf) when inlining user code.
    append_option_if_available("-Wshadow=local" cxx_compile_options)
    append_option_if_available("-Wnon-virtual-dtor" cxx_compile_options)
    append_option_if_available("-Wdouble-promotion" cxx_compile_options)
    append_option_if_available("-Wformat=2" cxx_compile_options)

    # clang added this to -Wall in LLVM 23, but it's basically unusable for GPU code
    # because NVCC will make all the kernel call stubs static. So we must disable it. See
    # https://github.com/llvm/llvm-project/issues/219968.
    append_option_if_available("-Wno-unused-template" cxx_compile_options)

    # This complains about functions in CUDA system headers when used with nvcc.
    append_option_if_available("-Wno-unused-function" cxx_compile_options)

    # See the NVCC options above.
    append_option_if_available(
      "--diag_suppress=is_constant_evaluated_in_nonconstexpr_context"
      cxx_compile_options
    )
    append_option_if_available(
      "--diag_suppress=if_consteval_in_nonconstexpr_function"
      cxx_compile_options
    )
    append_option_if_available(
      "--diag_suppress=static_member_operator_not_allowed"
      cxx_compile_options
    )
    append_option_if_available(
      "--diag_suppress=if_consteval_nonstandard"
      cxx_compile_options
    )

    # libcu++ uses features of later C++ standards when the compiler supports them as extensions. Users do not see
    # these warnings, because the headers are system headers. Clang before 17 spells -Wc++23-extensions as
    # -Wc++2b-extensions.
    append_option_if_available("-Wno-c++20-extensions" cxx_extension_options)
    append_option_if_available("-Wno-c++23-extensions" cxx_extension_options)
    append_option_if_available("-Wno-c++2b-extensions" cxx_extension_options)
    append_option_if_available("-Wno-c++26-extensions" cxx_extension_options)
    list(APPEND cxx_compile_options ${cxx_extension_options})
  endif()

  if ("GNU" STREQUAL "${CMAKE_CXX_COMPILER_ID}")
    if (CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 7.3)
      # GCC 7.3 complains about name mangling changes due to `noexcept`
      # becoming part of the type system; we don't care.
      append_option_if_available("-Wno-noexcept-type" cxx_compile_options)
    endif()
  endif()

  cccl_build_compiler_interface(
    cccl.compiler_interface
    "${cuda_compile_options}"
    "${cxx_compile_options}"
    "${cxx_compile_definitions}"
  )

  # Clang-cuda only:
  target_compile_options(
    cccl.compiler_interface
    INTERFACE
      $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-Xclang=-fcuda-allow-variadic-functions>
      $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-Wno-unknown-cuda-version>
  )
  foreach (cxx_option IN LISTS cxx_extension_options)
    target_compile_options(
      cccl.compiler_interface
      INTERFACE $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:${cxx_option}>
    )
  endforeach()

  if (CCCL_USE_LIBCXX)
    add_library(cccl.compiler_interface.libcxx INTERFACE)
    # The CUDA Toolkit headers reject libc++ on x86 unless `_ALLOW_UNSUPPORTED_LIBCPP` is defined.
    target_compile_definitions(
      cccl.compiler_interface.libcxx
      INTERFACE _ALLOW_UNSUPPORTED_LIBCPP=1
    )
    target_compile_options(
      cccl.compiler_interface.libcxx
      INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-stdlib=libc++>
        $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-stdlib=libc++>
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-stdlib=libc++>
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-Wno-unused-command-line-argument>
    )
    # CMake links with the host compiler, also when nvcc is the CUDA compiler.
    target_link_options(cccl.compiler_interface.libcxx INTERFACE -stdlib=libc++)
    # The `libc++.so` in the library directory of clang is not the linker script that also links libc++abi, and CMake
    # searches that directory before the system ones.
    target_link_libraries(cccl.compiler_interface.libcxx INTERFACE c++abi)

    target_link_libraries(
      cccl.compiler_interface
      INTERFACE cccl.compiler_interface.libcxx
    )
  endif()
endfunction()
