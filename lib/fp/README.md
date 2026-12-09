# libcufp

`<cuda/fpmp>` and `<cuda/fpemu>` are header-only by default. A program compiled
with `CCCL_FPMP_LIB=1` calls `extern "C"` entry points instead of inlining every
operation. This directory builds the library that defines those entry points.

## Layout

```
lib/fp/
├── CMakeLists.txt         host archive, cccl_fp_add_custom_objects()
├── device/CMakeLists.txt  device archives (the sources compiled as CUDA)
├── codegen/
│   ├── gen_lib_src.py     writes src/*.cpp
│   └── README.md          how to run and extend it
└── src/
    ├── fpmp_lib.cpp       definitions of the fpmp entry points (generated)
    ├── fpmp_lib.h         their declarations
    ├── fpemu_lib.cpp      definitions of the fpemu entry points (generated)
    └── fpemu_lib.h        their declarations
```

The headers in `src/` are private to the library. A program that uses the
library includes `<cuda/fpmp>` as usual; the declarations it needs come from
there.

`src/*.cpp` are generated and checked in. After a change to `src/fpmp_lib.h`,
write them again with `python3 lib/fp/codegen/gen_lib_src.py`; see
[codegen/README.md](codegen/README.md).

## Building

The project is self-contained:

```bash
cmake -S lib/fp -B build -DCMAKE_BUILD_TYPE=Release -DCCCL_FP_ENABLE_DEVICE=ON
cmake --build build
```

| Target | Output in `build/lib` | Contents |
|---|---|---|
| `cccl.fp.host` | `libcufp_host.a` | host code |
| `cccl.fp.static` | `libcufp_static.a` | relocatable device code for `CMAKE_CUDA_ARCHITECTURES` |
| `cccl.fp.lto` | `libcufp_lto_cc<arch>.a` | LTO-IR for `CCCL_FP_LTO_ARCH` (default `80`), which the device linker carries forward to newer architectures |

`CCCL_FP_ENABLE_HOST` (default `ON`) and `CCCL_FP_ENABLE_DEVICE` (default `OFF`)
select what is built. The device archives carry the host code as well.

Every build of the library is compiled with `-ffp-contract=off`: its error-free
transformations give wrong results if the compiler fuses a multiply and an add.

## Other builds

`cccl_fp_add_custom_objects(<name> [LANGUAGE <CXX|CUDA>] [OPTIONS <string>])`
creates an object library from the same sources with the settings every build
needs, followed by the options of the caller. A project that needs a build none
of the targets above covers adds this directory and calls it:

```cmake
add_subdirectory(<cccl>/lib/fp cufp)
cccl_fp_add_custom_objects(my_objects OPTIONS "<compiler options>")
# $<TARGET_OBJECTS:my_objects> are the objects
```
