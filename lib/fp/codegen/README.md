# Generator of the fp library sources

`gen_lib_src.py` writes `lib/fp/src/fpmp_lib.cpp`, the source of `libfpmp`, and
`lib/fp/src/fpmp_lib.cu`, which includes it for the CUDA compiler. Both are
checked in, so building the library needs no Python. The script needs Python
3.10 or newer and nothing outside the standard library.

## Usage

```bash
python3 lib/fp/codegen/gen_lib_src.py           # write the sources
python3 lib/fp/codegen/gen_lib_src.py --check   # write nothing, compare
```

`--check` exits with 0 if the sources are what the generator writes, with 1 and
a diff if they are not, and with 2 if the input is wrong. `--output-dir <dir>`
writes or checks the sources in another directory.

The same from a build tree: `-DCCCL_FP_ENABLE_CODEGEN=ON` adds the target,
`-DCCCL_FP_ENABLE_TESTING=ON` the test:

```bash
cmake --build build --target cccl.fp.codegen
ctest --test-dir build -R cccl.fp.test.codegen.diff
```

Run the generator and commit the result after a change to `src/fpmp_lib.h` or
to the generator. The generated sources are not formatted by clang-format: they
carry `// clang-format off`.

## Adding an fpmp entry point

1. Declare it in `src/fpmp_lib.h`, with `_CCCL_FPMP_BUILTIN_DECL`.
2. Run the generator.

The definition calls the kernel named after the entry point:
`__fp32mp2_<op>(...)` calls `__fpmp2_<op><float>(...)`, and `__fp64mp2_<op>`
the `<double>` one. `_fpmp_forward()` holds the exceptions. A condition on
`_CCCL_FPMP_FP128_ENABLE` or `__CUDACC__` around a declaration is kept around
its definition.

The generator fails, and writes nothing, if a declaration is not understood, if
`<cuda/__fp/fpmp_math_impl_lib.h>` calls a math entry point that
`src/fpmp_lib.h` does not declare, or if an entry point is declared under two
different kept conditions: it is defined once, so one of them would be left
without a definition. In each case a program would not link against the
library.

## Adding a library

`COMPONENTS`, at the end of the script, has one `Wrappers` entry per library.
The source of a component gets one definition per entry point declared in
`src/<component>_lib.h`, and each definition calls a kernel of the headers.
`src/<component>_lib.cu` includes that source. `fpmp` is the only entry today.

A library for another component, `<cuda/fpemu>` for example, needs:

1. `src/fpemu_lib.h` with the declarations of its entry points.
2. An entry in `COMPONENTS`:

   ```python
   def _fpemu_forward(return_type: str, name: str, parameters: str) -> str:
       call = ...  # the kernel that implements `name`, called with _arguments(parameters)
       return f"{call};" if return_type == "void" else f"return {call};"


   FPEMU = Wrappers(
       component="fpemu",
       decorators=("_CCCL_FPEMU_BUILTIN_DECL",),
       symbol=r"__fp64emu_\w+",
       forward=_fpemu_forward,
       includes=("<cuda/fpemu>", "<fpemu_lib.h>"),
   )
   ```

   `kept_guards`, `before_includes`, `preamble`, `epilogue` and `expected` are
   optional; see the comments of `Wrappers`.
3. Its targets in `lib/fp/CMakeLists.txt`, next to those of `fpmp`.
