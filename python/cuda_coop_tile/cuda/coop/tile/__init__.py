# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""CUB's block primitives for kernels written with cuTile.

Import the package next to ``cuda.tile`` and call its functions inside a
kernel:

.. code-block:: python

    import cuda.tile as ct

    import cuda.coop.tile as coop


    @ct.kernel
    def offsets_kernel(counts, offsets):
        tile = ct.bid(0)
        values = ct.load(counts, index=(tile,), shape=(256,))
        sums = coop.exclusive_sum(values)
        ct.store(offsets, index=(tile,), tile=sums)

Every primitive is called the same way:

* The tiles it reads are passed by position.
* Its controls follow by keyword.
* It returns a new tile, or a pair of tiles, and its inputs keep their values.

A primitive takes the shape and the element type from the tile it is given,
and both are fixed when the kernel is compiled. The reductions take tiles of
any rank. Every other primitive takes one-dimensional tiles whose length is a
multiple of 32. The compiler chooses the threads that run the kernel and
provides the scratch space each call needs, so a call names neither.

The element types are ``int8``, ``uint8``, ``int16``, ``uint16``, ``int32``,
``uint32``, ``int64``, ``uint64``, ``float16``, ``bfloat16``, ``float32`` and
``float64``. Each entry says which of them it takes.

Controls that select code are Python values, fixed when the kernel is
compiled: names such as ``scan_op`` and ``algorithm``, booleans such as
``descending``, and sizes such as ``bins``, ``decoded_items`` and
``block_threads``. A value such a control cannot take is rejected when the
kernel is compiled.

Controls that describe data can also be computed while the kernel runs: a
scan's ``prefix_value``, ``valid_items`` and ``k`` are examples. Such a
control takes one of three forms:

* A Python number. It is checked when the kernel is compiled. For a tile of
  integers it must be an integer that fits the element type, so ``1.0`` and
  ``True`` are rejected. For a floating-point tile it can be an integer or a
  float, and a finite number too large for the element type is rejected.
* A value the kernel computes or receives as an argument. It is converted to
  the type the control needs, without a check.
* A tile of one element, converted the same way.

Each entry says which forms its controls take, and what a runtime value
outside the range it gives does.

``methods`` passes controls as a flat tuple of names and values. The tuple
is a Python value, fixed when the kernel is compiled:

.. code-block:: python

    largest = coop.inclusive_scan(values, methods=("scan_op", "max"))

A keyword argument other than ``None`` takes precedence over the same name in
``methods``, and a name the function does not take is an error. A value
computed while the kernel runs is passed by keyword, because the tuple holds
only Python values. Each entry lists the names it takes.

Importing the package does not load cuTile. The first use of a primitive
does, and registers the primitives with the cuTile compiler. The functions
that locate the C++ headers and the TileLib work without cuTile. Compiling a
kernel needs ``cuda-tile`` and ``cuda-tile-preview`` in versions that match
this package.
"""

from collections.abc import Mapping as _Mapping
from threading import Lock as _Lock

from ._cpp import (
    CppTileConfig,
    get_cmake_dir,
    get_cpp_config,
    get_cpp_include_path,
    get_cpp_interface_path,
    get_cpp_tile_library_path,
)

_API_SYMBOLS = (
    "exclusive_sum",
    "inclusive_sum",
    "scan",
    "exclusive_scan",
    "inclusive_scan",
    "reduce",
    "sum",
    "merge_sort_keys",
    "merge_sort_pairs",
    "radix_sort_keys",
    "radix_sort_pairs",
    "histogram_256",
    "histogram",
    "run_length_decode",
    "run_length_decode_with_offsets",
    "discontinuity_flag_heads",
    "discontinuity_flag_tails",
    "discontinuity_flag_heads_and_tails",
    "adjacent_difference_subtract_left",
    "adjacent_difference_subtract_right",
    "exchange_striped_to_blocked",
    "exchange_blocked_to_striped",
    "shuffle_up",
    "shuffle_down",
    "shuffle_offset",
    "shuffle_rotate",
    "radix_rank_keys",
    "topk_max_keys",
    "topk_min_keys",
    "topk_max_pairs",
    "topk_min_pairs",
)

# The primitive tuple is shared with lazy loading; every entry is a string.
__all__ = [  # noqa: PLE0604
    *_API_SYMBOLS,
    "CppTileConfig",
    "get_cmake_dir",
    "get_cpp_config",
    "get_cpp_include_path",
    "get_cpp_interface_path",
    "get_cpp_tile_library_path",
    "register",
]

_loaded_api: _Mapping[str, object] | None = None
_load_api_lock = _Lock()


def _cuda_tile_import_failed(exc: ImportError) -> bool:
    name = getattr(exc, "name", None)
    return name == "cuda.tile" or bool(name and name.startswith("cuda.tile."))


def _missing_cuda_tile_error(exc: ImportError) -> ImportError:
    return ImportError(
        "cuda.coop.tile requires a compatible cuda-tile package for Python "
        "primitives. Install compatible cuda-tile and cuda-tile-preview "
        "packages with cuda-coop-tile. "
        "If cuda-tile is already installed, "
        "check that its compiler API is compatible with cuda-coop-tile."
    ).with_traceback(exc.__traceback__)


def _load_api() -> _Mapping[str, object]:
    global _loaded_api
    if _loaded_api is not None:
        return _loaded_api

    with _load_api_lock:
        if _loaded_api is not None:
            return _loaded_api

        try:
            from . import _api
            from ._register import register
        except ImportError as exc:
            if _cuda_tile_import_failed(exc):
                raise _missing_cuda_tile_error(exc) from exc
            raise

        register()
        values: dict[str, object] = {
            name: getattr(_api, name) for name in _API_SYMBOLS
        }
        values["register"] = register
        _loaded_api = values
        return values


def __getattr__(name: str) -> object:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = _load_api()[name]
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
