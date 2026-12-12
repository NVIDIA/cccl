# libfpmp

`<cuda/fpmp>` is header-only by default. A program compiled with
`CCCL_FPMP_LIB=1` calls `extern "C"` entry points instead of inlining every
operation. This directory builds `libfpmp`, the library that defines those entry
points.

## Layout

```
lib/fp/
├── CMakeLists.txt         host libraries, cccl_fp_add_custom_objects()
├── device/CMakeLists.txt  device archives (the source compiled as CUDA)
├── codegen/
│   ├── gen_lib_src.py     writes src/*.cpp
│   └── README.md          how to run and extend it
└── src/
    ├── fpmp_lib.cpp       definitions of the fpmp entry points (generated)
    └── fpmp_lib.h         their declarations
```

The header in `src/` is private to the library. A program that uses the library
includes `<cuda/fpmp>` as usual; the declarations it needs come from there.

`src/fpmp_lib.cpp` is generated and checked in. After a change to
`src/fpmp_lib.h`, write it again with `python3 lib/fp/codegen/gen_lib_src.py`;
see [codegen/README.md](codegen/README.md).

The directory is laid out for one library per component of the headers that has
a library mode. `fpmp` is the only one today; `cccl_fp_get_components()` in
`CMakeLists.txt` lists them.

## Building

The project is self-contained:

```bash
cmake -S lib/fp -B build -DCMAKE_BUILD_TYPE=Release -DCCCL_FP_ENABLE_DEVICE=ON
cmake --build build
```

| Target | Output in `build/lib` | Contents |
|---|---|---|
| `cccl.fpmp.host` | `libfpmp_host.a` | host code |
| `cccl.fpmp.host.shared` | `libfpmp_host.so` | the same host code as a shared library (Linux only) |
| `cccl.fpmp.static` | `libfpmp_static.a` | relocatable device code for `CMAKE_CUDA_ARCHITECTURES` |
| `cccl.fpmp.lto` | `libfpmp_lto_cc<arch>.a` | LTO-IR for `CCCL_FP_LTO_ARCH` (default `80`), which the device linker carries forward to newer architectures, with the two exceptions below; PTX of the same architectures, for a program linked without `-dlto` |

`CCCL_FP_ENABLE_HOST` (default `ON`) and `CCCL_FP_ENABLE_DEVICE` (default `OFF`)
select what is built. The device archives carry the host code as well. They are
built with nvcc: the configuration stops if the CUDA compiler is another one.

A device archive has what the architectures it was compiled for can do. Two
groups of entry points need more than the default `compute_80` of the LTO
archive. A program that calls one of them through an archive without it fails
at the device link with an undefined reference:

| Entry points | Requirement | LTO archive that has them |
|---|---|---|
| fp64mp2 `atomicAdd` and `atomicSub` | `sm_90` or newer, and an archive built with nvcc of CUDA 12.4 or later (PTX ISA 8.4) | `-DCCCL_FP_LTO_ARCH="80;90"`, which serves the older architectures as before |
| conversions between fp64mp2 and binary128 in device code | every architecture of the archive is `sm_100` or newer | `-DCCCL_FP_LTO_ARCH=100` |

`libfpmp_static.a` follows `CMAKE_CUDA_ARCHITECTURES` in the same way.

The host libraries need the math library, and on x86 hosts that have
libquadmath also that one: there the fp64mp2 math functions compute in binary128
through it. `libfpmp_host.so` names both, so a program links it alone. A program
that links `libfpmp_host.a` adds them: `-lfpmp_host -lquadmath -lm`.

Every build of the library is compiled with `-ffp-contract=off`: its error-free
transformations give wrong results if the compiler fuses a multiply and an add.
The build adds the option for GCC and Clang, and hands it to the host compiler
of nvcc except on Windows. Where the build does not add it, whoever builds the
library passes the equivalent of the compiler: in `CMAKE_CXX_FLAGS` for the host
libraries, and in `CMAKE_CUDA_FLAGS`, behind `-Xcompiler`, for the host code of
the device archives on Windows.

The macros of `<cuda/fpmp>` that select an implementation take effect where the
entry points are compiled: `CCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP`,
`CCCL_FPMP_OPTIMIZED_FPMP_TO_DOUBLE` and `CCCL_FPMP_FP128_MATH_FALLBACK`. A
program in library mode gets what the library was built with, so a value other
than the default goes to the build of the library, in `CMAKE_CXX_FLAGS` for the
host libraries and in `CMAKE_CUDA_FLAGS` for the device archives:

```bash
cmake -S lib/fp -B build -DCMAKE_CXX_FLAGS=-DCCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP=0
```

## Testing

`libcudacxx.test.cmake.fp_lib`, a CTest of the libcu++ test suite, configures
and builds this project as above with the compilers of that build, with the
device archives where the CUDA compiler is nvcc. Where Python 3.10 is available
it also runs `cccl.fp.test.codegen.diff`, the check that `src/fpmp_lib.cpp` is
what the generator writes. In CI a change under `lib/fp` runs the libcu++ jobs.

## Other builds

`cccl_fp_add_custom_objects(<name> COMPONENT fpmp [LANGUAGE <CXX|CUDA>] [OPTIONS <string>])`
creates an object library from the source of `libfpmp` with the settings every
build needs, followed by the options of the caller. Those come last, so they win
over the settings of the build: they must not let the compiler fuse a multiply
and an add again (`-ffp-contract=fast`). A project that needs a build none of
the targets above covers adds this directory and calls it:

```cmake
add_subdirectory(<cccl>/lib/fp fp)
cccl_fp_add_custom_objects(my_objects COMPONENT fpmp OPTIONS "<compiler options>")
# $<TARGET_OBJECTS:my_objects> are the objects
```

With `LANGUAGE CUDA` the source is compiled by nvcc, and the calling project
enables the language first. The architecture and the kind of device code are the
caller's as well. Objects that are linked with the device code that calls the
entry points need relocatable device code, and so does that code. In CMake the
target that calls them sets `CUDA_SEPARABLE_COMPILATION` and takes the objects
as sources, which puts them into its device link:

```cmake
enable_language(CUDA)
cccl_fp_add_custom_objects(my_device_objects COMPONENT fpmp LANGUAGE CUDA OPTIONS "-arch=sm_90 -rdc=true")
# my_app has device code that calls the entry points
target_sources(my_app PRIVATE $<TARGET_OBJECTS:my_device_objects>)
set_target_properties(my_app PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
```
