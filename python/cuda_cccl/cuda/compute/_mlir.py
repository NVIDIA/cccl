# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Central access point for the numba-cuda-mlir backend.

``cuda.compute`` JIT-compiles user operators and ``gpu_struct`` types to device
code via `numba-cuda-mlir <https://nvidia.github.io/numba-cuda-mlir/>`_, the
MLIR-based successor to numba-cuda.  Every numba-cuda-mlir symbol used by the
JIT/struct machinery is funneled through this module so the rest of the package
depends on a single, well-defined surface instead of importing from a dozen
``numba_cuda_mlir.*`` submodules directly.

One export reaches past that public surface: ``compile_to_llvm_ir``.
numba-cuda-mlir's ``cuda.compile`` emits only PTX or LTO-IR, but the v2
(HostJIT) backend links LLVM IR, so ``_jit._compile_op_to_llvm_ir`` drives the
internal pipeline one step further -- to optimized MLIR, then
``translate_to_llvmir``.  See those two functions for the rationale.
"""

from __future__ import annotations

import contextlib

# --- Compilation + type system -------------------------------------------------
from numba_cuda_mlir import compiler as _compiler
from numba_cuda_mlir import cuda, tools, types

# --- Low-level lowering: MLIR builder, dialects, pass manager -------------------
from numba_cuda_mlir._mlir import ir as mlir_ir
from numba_cuda_mlir._mlir.dialects import arith, llvm
from numba_cuda_mlir._mlir.dialects import gpu as _gpu
from numba_cuda_mlir._mlir.passmanager import PassManager

# --- High-level extension API (typing) -----------------------------------------
from numba_cuda_mlir.extending import (
    lower_cast,
    lowering_registry,
    overload,
    refresh_registries,
    typing_registry,
)
from numba_cuda_mlir.lowering_utilities import (
    complex_to_llvm_struct,
    convert,
    get_llvm_struct_for_complex,
    is_complex_type,
    llvm_struct_to_complex,
)

# --- LLVM IR extraction: optimization pipeline + MLIR-to-LLVM translation -------
from numba_cuda_mlir.lowering_utilities import context as _ctx
from numba_cuda_mlir.lowering_utilities.llvm_utils import (
    NVPTX64_DATALAYOUT,
    NVPTX64_TRIPLE,
    translate_to_llvmir_text,
)
from numba_cuda_mlir.mlir_optimization import get_base_pipeline

# --- Data models ----------------------------------------------------------------
from numba_cuda_mlir.models import PrimitiveModel, register_model
from numba_cuda_mlir.numba_cuda import types as _cuda_types
from numba_cuda_mlir.numba_cuda.core import errors
from numba_cuda_mlir.numba_cuda.core.compiler_lock import global_compiler_lock
from numba_cuda_mlir.numba_cuda.extending import as_numba_type, typeof_impl
from numba_cuda_mlir.numba_cuda.np import numpy_support
from numba_cuda_mlir.numba_cuda.typeconv import Conversion
from numba_cuda_mlir.numba_cuda.typing.templates import (
    AbstractTemplate,
    AttributeTemplate,
)
from numba_cuda_mlir.optimization import run_pre_codegen_patterns
from numba_cuda_mlir.tools import format_arch
from numba_cuda_mlir.typing import signature

bfloat16 = getattr(_cuda_types, "bfloat16", None)

__all__ = [
    "bfloat16",
    "cuda",
    "types",
    "errors",
    "signature",
    "lower_cast",
    "lowering_registry",
    "overload",
    "typing_registry",
    "as_numba_type",
    "typeof_impl",
    "Conversion",
    "AbstractTemplate",
    "AttributeTemplate",
    "PrimitiveModel",
    "register_model",
    "llvm",
    "convert",
    "convert_number",
    "is_complex_type",
    "get_llvm_struct_for_complex",
    "complex_to_llvm_struct",
    "llvm_struct_to_complex",
    "from_numpy_dtype",
    "as_numpy_dtype",
    "struct_field_position",
    "compile_to_llvm_ir",
    "compile_to_ltoir",
    "infer_return_type",
    "refresh_contexts",
    "global_compiler_lock",
]


# Inference depends only on the function and its argument types, so any target
# serves when there is no device to name one.
_INFERENCE_FALLBACK_CC = (7, 5)


@contextlib.contextmanager
def _target_without_a_device(cc):
    """Let the backend resolve a target when no device is available.

    numba-cuda-mlir's target resolver reads the host's compute capability even
    when the caller names a target, because it also decides which arch to link
    for.  Nothing is linked on these paths, but the query needs a driver, so
    compiling for a named target on a machine with no GPU fails -- which is
    exactly what building with an explicit ``compute_capability`` is for.

    Answer that query with the named target while there is no device to ask.
    """
    if cc is None:
        yield
        return
    try:
        tools.get_gpu_compute_capability(tuple)
    except Exception:
        pass
    else:
        yield
        return

    original = tools.get_gpu_compute_capability
    tools.get_gpu_compute_capability = lambda *args, **kwargs: tuple(cc)
    try:
        yield
    finally:
        tools.get_gpu_compute_capability = original


def convert_number(value, target_type, *, from_signed, to_signed):
    """Convert a scalar ``value`` to ``target_type``, honouring signedness.

    numba-cuda-mlir consults signedness only for integer-to-integer casts.  For
    integer-to-float and float-to-integer it always selects the signed
    instruction, so a large unsigned value converts to a negative one (a uint32
    of 3e9 becomes -1.29e9) and a float too large for the signed range
    saturates.  Emit those two conversions directly; everything else, including
    the integer widening that already respects the flag, goes to
    numba-cuda-mlir.

    ``from_signed`` describes the source and ``to_signed`` the target; each
    matters for the direction that reads it.
    """
    value_type = getattr(value, "type", None)
    if value_type is not None and value_type != target_type:
        if isinstance(value_type, mlir_ir.IntegerType) and isinstance(
            target_type, mlir_ir.FloatType
        ):
            if not from_signed:
                return arith.uitofp(out=target_type, in_=value)
        elif isinstance(value_type, mlir_ir.FloatType) and isinstance(
            target_type, mlir_ir.IntegerType
        ):
            if target_type.width == 1:
                # Converting a float to a bool asks whether it is non-zero, not
                # for the low bit of the value truncated to an integer, which is
                # what an fptoui to i1 gives.  Unordered so a NaN is true, as it
                # is in Python.  (The backend's integer-to-bool conversion
                # already compares against zero; its float one does not.)
                zero = arith.constant(value_type, 0.0)
                return arith.cmpf(arith.CmpFPredicate.UNE, value, zero)
            if not to_signed:
                return arith.fptoui(out=target_type, in_=value)
            # Going to an integer, it is the target's signedness that decides,
            # not the source's -- a float source reports itself unsigned, which
            # would otherwise ask for an unsigned conversion here.
            return convert(value, target_type, signed=True)
    return convert(value, target_type, signed=from_signed)


def refresh_contexts():
    """Re-read the extension registries into the global typing/target contexts.

    numba-cuda-mlir builds its typing and target contexts lazily on the first
    compile and then flags them initialized, never refreshing again.  A
    ``gpu_struct`` type registered after that point (its typing template, data
    model, attribute/getitem lowering, casts) would otherwise not be picked up,
    surfacing as ``Untyped global name '<Struct>'`` the next time an operator
    references it.  Call this once a new struct type has finished registering.

    Refreshing re-reads the registries into the contexts, passing through states
    where an entry another thread is looking up has been removed and not yet
    reinserted.  Hold the compiler lock, which the backend also holds while
    typing and lowering, so nothing can be doing either meanwhile.  The lock is
    reentrant, so refreshing from inside a compilation stays safe.
    """
    with global_compiler_lock:
        refresh_registries()


def from_numpy_dtype(dtype):
    """Numba-cuda-mlir scalar type for a NumPy ``dtype`` (replaces ``numba.from_dtype``)."""
    return numpy_support.from_dtype(dtype)


def as_numpy_dtype(numba_type):
    """NumPy dtype for a numba-cuda-mlir scalar type (replaces ``numba.np.numpy_support.as_dtype``)."""
    # numpy_support.as_dtype does not recognize the MLIR BF16 scalar.
    if bfloat16 is not None and numba_type == bfloat16:
        from . import types as cccl_types

        dtype = cccl_types.bfloat16.dtype
        if dtype is None:
            # Returning None here would make NumPy infer float64.
            raise TypeError("Converting bfloat16 to a NumPy dtype requires ml_dtypes.")
        return dtype
    return numpy_support.as_dtype(numba_type)


def struct_field_position(index):
    """MLIR position attribute for ``llvm.extractvalue``/``llvm.insertvalue`` at field ``index``."""
    return mlir_ir.DenseI64ArrayAttr.get([index])


def infer_return_type(pyfunc, arg_types):
    """Return the numba type ``pyfunc`` returns for ``arg_types``.

    Type inference needs no generated code, so this stops after lowering to
    MLIR.  Asking ``cuda.compile`` for an output format instead would run a full
    code generation whose result is discarded.
    """
    # Compiling through a dispatcher builds numba-cuda-mlir's typing and target
    # contexts on first use.  This entry point drives the compiler directly and
    # so has to build them itself; without that, inference cannot resolve even
    # builtin operators.  Refreshing again once they are built costs nothing.
    refresh_contexts()

    with _target_without_a_device(_INFERENCE_FALLBACK_CC):
        result = _compiler._compile_only(pyfunc, tuple(arg_types), {"device": True})
    return result.signature.return_type


def compile_to_ltoir(pyfunc, sig, abi_name: str, cc=None) -> bytes:
    """Compile a device function to LTO-IR, which the v1 (NVRTC) backend links.

    The function is emitted with a C ABI under the exact symbol ``abi_name``.
    ``cc`` is the target compute capability as ``(major, minor)``; when omitted
    numba-cuda-mlir falls back to querying the current device, which requires
    one to be present.
    """
    with _target_without_a_device(cc):
        ltoir, _ = cuda.compile(
            pyfunc,
            sig=sig,
            device=True,
            abi="c",
            abi_info={"abi_name": abi_name},
            output="ltoir",
            cc=cc,
        )
    return ltoir


def compile_to_llvm_ir(pyfunc, sig, abi_name: str, cc=None) -> str:
    """Compile a device function to LLVM IR text via numba-cuda-mlir.

    numba-cuda-mlir's public ``cuda.compile`` only emits PTX or LTO-IR.  The v2
    (HostJIT) backend needs LLVM IR, so we drive the internal pipeline one step
    further than ``ltoir``: compile to optimized MLIR, then translate the
    ``gpu.module`` to LLVM IR (the same ``translate_to_llvmir`` step the ltoir
    path runs internally, before libnvvm).  The caller passes this textual IR
    on as-is.

    The function is emitted with a C ABI under the exact symbol ``abi_name``.
    ``cc`` is the target compute capability as ``(major, minor)``; when omitted
    numba-cuda-mlir falls back to querying the current device, which requires a
    GPU to be present.

    The ``gpu.module`` is translated here rather than through an output format
    numba-cuda-mlir produces itself, so this works for every target arch.  No
    output format is requested: asking for ``ltoir`` would run a full LTO
    codegen whose result is then discarded, and the optimized MLIR this needs is
    the same either way.
    """
    target_options = {}
    if cc is not None:
        target_options["chip"] = format_arch(tuple(cc))

    target_options.update(
        device=True,
        abi="c",
        abi_info={"abi_name": abi_name},
        lto=False,
    )

    # Compile to MLIR and run the optimization pipeline over it directly.
    # Asking numba-cuda-mlir for optimized MLIR instead runs its whole
    # optimization step, which ends in a device code generation and link whose
    # result is discarded here. This is wasted work, and it makes the extraction fail
    # for a target arch the installed libnvvm predates.
    #
    # Driving the compiler directly skips the context initialization a
    # dispatcher performs on first use; see infer_return_type.
    refresh_contexts()

    # The backend holds global_compiler_lock only while it lowers Python to MLIR
    # (compile_mlir, reached through _compile_only). The passes and the LLVM
    # translation below run on the same shared MLIR context, and a compile on
    # another thread can rework that context's state while they run; the pass
    # manager then fails with "can't run 'builtin.module' pass manager on
    # 'builtin.module' op". Hold the lock across the whole extraction, as the
    # backend does for its own end-to-end compile. It is reentrant, so the
    # nested acquisition inside compile_mlir is fine.
    with global_compiler_lock, _target_without_a_device(cc), _ctx.get_context():
        cres = _compiler._compile_only(pyfunc, sig, target_options)
        module = cres.metadata["mlir_module"]
        PassManager.parse(get_base_pipeline()).run(module.operation)
        run_pre_codegen_patterns(module)
        gpu_modules = [op for op in module.body if isinstance(op, _gpu.GPUModuleOp)]
        if len(gpu_modules) != 1:
            raise RuntimeError(
                f"expected exactly one gpu.module while extracting LLVM IR for "
                f"'{abi_name}', found {len(gpu_modules)}"
            )
        gpu_mod = gpu_modules[0]
        gpu_mod.operation.attributes["llvm.data_layout"] = mlir_ir.StringAttr.get(
            NVPTX64_DATALAYOUT
        )
        gpu_mod.operation.attributes["llvm.target_triple"] = mlir_ir.StringAttr.get(
            NVPTX64_TRIPLE
        )
        # translate_to_llvmir hands back the LLVM module and context as raw
        # pointers for the caller to dispose; this wrapper prints the module and
        # disposes both.
        return translate_to_llvmir_text(gpu_mod.operation)
