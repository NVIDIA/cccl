# libfpmp

`<cuda/fpmp>` is header-only by default. A program compiled with
`CCCL_FPMP_LIB=1` calls `extern "C"` entry points instead of inlining every
operation. This directory builds `libfpmp`, the library that defines those entry
points.

## Layout

```
lib/fp/
├── CMakeLists.txt         the libraries and the tests
├── cmake/
│   └── CCCLFpAddCustomObjects.cmake
│                          cccl_fp_add_custom_objects() and the settings of every build
├── codegen/
│   ├── gen_lib_src.py     writes src/fpmp_lib.cpp and src/fpmp_lib.cu
│   └── README.md          how to run and extend it
├── src/
│   ├── fpmp_lib.cpp       definitions of the fpmp entry points (generated)
│   ├── fpmp_lib.cu        includes fpmp_lib.cpp for the CUDA compiler (generated)
│   └── fpmp_lib.h         their declarations
└── test/
    ├── fpmp_host.cpp      a program that uses the host library
    └── fpmp_device.cu     a program that uses a device archive
```

The header in `src/` is private to the library. A program that uses the library
includes `<cuda/fpmp>` as usual; the declarations it needs come from there.

`src/fpmp_lib.cpp` and `src/fpmp_lib.cu` are generated and checked in. After a
change to `src/fpmp_lib.h`, write them again with
`python3 lib/fp/codegen/gen_lib_src.py`; see
[codegen/README.md](codegen/README.md).

## Building

The project is self-contained and needs CMake 4.0 or newer:

```bash
cmake -S lib/fp -B build -DCMAKE_BUILD_TYPE=Release -DCCCL_FP_ENABLE_DEVICE=ON
cmake --build build
cmake --install build --prefix <prefix>
```

The last command copies the libraries that were built to `<prefix>/lib`.

| Target | Output in `build/lib` | Contents |
|---|---|---|
| `cccl.fpmp.host` | `libfpmp_host.a`, or `libfpmp_host.so` with `-DBUILD_SHARED_LIBS=ON` | host code |
| `cccl.fpmp.static` | `libfpmp_static.a` | relocatable device code |
| `cccl.fpmp.lto` | `libfpmp_lto.a` | LTO-IR: the device link of the program generates the code and can inline the entry points |

`CCCL_FP_ENABLE_HOST` (default `ON`) and `CCCL_FP_ENABLE_DEVICE` (default `OFF`)
select what is built. The device archives carry the host code as well. They
need nvcc as the CUDA compiler.

The device archives are built for `CMAKE_CUDA_ARCHITECTURES`. LTO-IR of an
architecture serves the newer ones as well. In the LTO archive an architecture
such as `80` gives LTO-IR and PTX, and `80-real` LTO-IR alone: then every
program that links the archive is linked with `-dlto`.

A device archive has what the architectures it was compiled for can do. Two
groups of entry points need a newer architecture. A program that calls one of
them through an archive without it fails at the device link with an undefined
reference:

| Entry points | Requirement | `CMAKE_CUDA_ARCHITECTURES` of an archive that has them |
|---|---|---|
| fp64mp2 `atomicAdd` and `atomicSub` | `sm_90` or newer, and an archive built with nvcc of CUDA 12.4 or later (PTX ISA 8.4) | a list with `90` or newer, such as `"80;90"`, which serves the older architectures as before |
| conversions between fp64mp2 and binary128 in device code | every architecture of the archive is `sm_100` or newer | `100` |

The host library needs the math library, and on x86 hosts that have
libquadmath also that one: there the fp64mp2 math functions compute in binary128
through it. `libfpmp_host.so` names both, so a program links it alone. A program
that links `libfpmp_host.a` adds them: `-lfpmp_host -lquadmath -lm`. A CMake
target that links `cccl.fpmp.host` gets them from that target. The entry points
keep the default symbol visibility, so the shared library exports them also
where the build hides symbols (`-fvisibility=hidden`).

Every build of the library is compiled with `-ffp-contract=off`: its error-free
transformations give wrong results if the compiler fuses a multiply and an add.
The build adds the option for GCC and Clang, and for nvcc, which hands it to its
host compiler, except on Windows. Where the build does not add it, whoever
builds the library passes the equivalent of the compiler: in `CMAKE_CXX_FLAGS`
for the host library, and in `CMAKE_CUDA_FLAGS`, behind `-Xcompiler`, for the
host code of the device archives on Windows.

The macros of `<cuda/fpmp>` that select an implementation take effect where the
entry points are compiled: `CCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP`,
`CCCL_FPMP_OPTIMIZED_FPMP_TO_DOUBLE` and `CCCL_FPMP_FP128_MATH_FALLBACK`. A
program in library mode gets what the library was built with, so a value other
than the default goes to the build of the library, in `CMAKE_CXX_FLAGS` for the
host library and in `CMAKE_CUDA_FLAGS` for the device archives:

```bash
cmake -S lib/fp -B build -DCMAKE_CXX_FLAGS=-DCCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP=0
```

## Testing

`-DCCCL_FP_ENABLE_TESTING=ON` adds the tests of this project to the build; they
need Python 3.10. `ctest --test-dir build` runs them:

| Test | Checks |
|---|---|
| `cccl.fp.test.codegen.diff` | the sources in `src/` are what the generator writes |
| `cccl.fp.test.fpmp.host` | a program compiled with `CCCL_FPMP_LIB=1` and linked with the host library computes with fp32mp2 and fp64mp2 |
| `cccl.fp.test.fpmp.custom` | the same program with the objects of `cccl_fp_add_custom_objects()` in place of the host library |
| `cccl.fp.test.fpmp.static`, `cccl.fp.test.fpmp.lto` | the same for a kernel and host code linked with one device archive; the LTO one is linked with `-dlto` |

The device tests need a GPU that runs code of `CMAKE_CUDA_ARCHITECTURES`. CTest
reports them as skipped on a machine without a GPU. The unit tests of
`<cuda/fpmp>` in the libcu++ test suite cover the arithmetic; these tests cover
the libraries as a user links them.

`libcudacxx.test.cmake.fp_lib`, a CTest of the libcu++ test suite, configures
and builds this project as above with the compilers of that build, with the
device archives, for `sm_75`, where the CUDA compiler is nvcc. Where Python 3.10
is available it runs the tests above. The test is part of that suite where
CMake is 4.0 or newer. In CI a change under `lib/fp` runs the libcu++ jobs.

## Other builds

`cccl_fp_add_custom_objects(<name> [LANGUAGE <CXX|CUDA>])` creates an object
library from the source of `libfpmp` with the settings every build needs. It is
in `cmake/CCCLFpAddCustomObjects.cmake`, which needs CMake 4.0 or newer. A
project that needs a build none of the targets above covers includes that file,
calls the function, and gives the target its own options. It does not add this
directory, so its build has none of the targets above. Its options come before
the settings of the build on the command line, so `-ffp-contract=off` stays in
force:

```cmake
include(<cccl>/lib/fp/cmake/CCCLFpAddCustomObjects.cmake)
cccl_fp_add_custom_objects(my_objects)
target_compile_options(my_objects PRIVATE <compiler options>)
# $<TARGET_OBJECTS:my_objects> are the objects
```

With `LANGUAGE CUDA` the source is compiled by nvcc, and the calling project
enables the language first. The objects are a CUDA target like any other:
`CMAKE_CUDA_ARCHITECTURES`, or the `CUDA_ARCHITECTURES` property of the target,
selects the architectures. Objects that are linked with the device code that
calls the entry points need relocatable device code, and so does that code. Both
targets set `CUDA_SEPARABLE_COMPILATION`, and the one that calls the entry
points takes the objects as sources, which puts them into its device link:

```cmake
enable_language(CUDA)
cccl_fp_add_custom_objects(my_device_objects LANGUAGE CUDA)
set_target_properties(my_device_objects PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
# my_app has device code that calls the entry points
target_sources(my_app PRIVATE $<TARGET_OBJECTS:my_device_objects>)
set_target_properties(my_app PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
```
