# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check MergeSort key order, value association, and preservation of inputs.

A host sort checks each valid prefix. Pair cases compare the input and
output key/value multisets without assuming a stable order for equal keys.
Other cases check rebuilt inputs, partial bounds, scratch reuse, groups
that skip the sort, invalid counts, and inlining in the final machine code.
"""

import re
import subprocess
import sys
from itertools import product

import cutlass
import ml_dtypes
import numpy as np
import pytest
from cuda.pathfinder import find_nvidia_binary_utility
from cutlass import cute
from cutlass.base_dsl.common import DSLRuntimeError
from cutlass.base_dsl.compiler import DumpDir, KeepCUBIN

import cuda.coop.cutlass as coop
from tests.runtime_support import (
    FLOAT_DTYPES,
    NUMPY_DTYPES,
    cutlass_dtype,
    device_array,
    dtype_limits,
    is_float_dtype,
    parametrize_sweep,
    values_for,
)
from tests.runtime_support import (
    rebuilt as rebuilt_payload,
)
from tests.support.paths import TESTS_ROOT

pytestmark = [pytest.mark.backend_cutlass, pytest.mark.runtime, pytest.mark.gpu]


def _run(
    *,
    dtype=np.int32,
    value_dtype=np.float64,
    items_per_thread=3,
    width=64,
    pairs=True,
    partial=False,
    count=None,
    descending=False,
    rebuilt="none",
    inferred=False,
    block=(8, 4, 2),
    reuse=False,
    sharing="shared",
    manual_sync=False,
    alignment=64,
    capacity=None,
    compile_options=(),
    selected_groups=False,
    infinite_sentinel=False,
):
    """Launch one block and check each group's sorted tile.

    Here ``width=64`` selects the block, whose size comes from ``block``.
    Width 32 selects physical warps; smaller widths select logical warps. A
    partial tile defaults to two fewer valid items than its capacity. Padding
    uses the dtype maximum for ascending order and minimum for descending
    order, or the matching infinity when requested.

    Only the valid prefix is compared with a host sort; remaining positions
    are unspecified. Pair checks compare key/value associations without
    requiring equal keys to stay in input order. After sorting, the kernel
    copies the original ThreadData keys and values into check buffers.

    Reuse cases call the sort three times on the same inputs. When groups are
    selected, even groups sort and odd groups must keep their original keys.
    """

    key_type, value_type = cutlass_dtype(dtype), cutlass_dtype(value_dtype)
    threads = int(np.prod(block))
    size = threads * items_per_thread
    group_size = threads if width == 64 else width
    tile = group_size * items_per_thread
    count = tile - 2 if count is None else count
    info = dtype_limits(dtype)
    sentinel = np.dtype(dtype).type(info.min if descending else info.max).item()
    if infinite_sentinel:
        sentinel = float("-inf" if descending else "inf")

    @cute.kernel
    def kernel(
        source: cute.Pointer,
        payload: cute.Pointer,
        output: cute.Pointer,
        associations: cute.Pointer,
        check_keys: cute.Pointer,
        check_values: cute.Pointer,
        valid: cutlass.Int64,
        repeats: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        x, y, z = cute.arch.thread_idx()
        thread = x + block[0] * (y + block[1] * z)
        sources = cute.recast_tensor(
            cute.make_tensor(source, cute.make_layout(size)), key_type
        )
        inputs = cute.recast_tensor(
            cute.make_tensor(payload, cute.make_layout(size)), value_type
        )
        outputs = cute.recast_tensor(
            cute.make_tensor(output, cute.make_layout(size)), key_type
        )
        associated = cute.recast_tensor(
            cute.make_tensor(associations, cute.make_layout(size)), value_type
        )
        key_checks = cute.recast_tensor(
            cute.make_tensor(check_keys, cute.make_layout(size)), key_type
        )
        value_checks = cute.recast_tensor(
            cute.make_tensor(check_values, cute.make_layout(size)), value_type
        )
        if cutlass.const_expr(width == 64):
            group = coop.this_block()
        elif cutlass.const_expr(width == 32):
            group = coop.this_warp()
        else:
            group = coop.this_warp().group_by(width)
        keys = coop.ThreadData(
            items_per_thread,
            dtype=None if inferred else key_type,
            alignment=alignment,
        )
        values = coop.ThreadData(
            items_per_thread,
            dtype=None if inferred else value_type,
            alignment=alignment,
        )
        for item in cutlass.range_constexpr(items_per_thread):
            keys[item] = sources[thread * items_per_thread + item]
            values[item] = inputs[thread * items_per_thread + item]
        if cutlass.const_expr(rebuilt in {"keys", "both"}):
            key_input = rebuilt_payload(keys)
        else:
            key_input = keys
        if cutlass.const_expr(rebuilt in {"values", "both"}):
            value_input = rebuilt_payload(values)
        else:
            value_input = values
        if cutlass.const_expr(reuse and width == 64):
            storage = coop.TempStorage(
                size_in_bytes=capacity,
                alignment=alignment,
                sharing=sharing,
                auto_sync=not manual_sync,
            )
        else:
            storage = None
        result, result_values = keys, values
        for iteration in range(repeats):
            if not selected_groups or (thread // group_size) % 2 == 0:
                if cutlass.const_expr(pairs):
                    if cutlass.const_expr(partial):
                        result, result_values = coop.merge_sort_pairs(
                            group,
                            key_input,
                            value_input,
                            descending=descending,
                            valid_items=valid,
                            oob_default=sentinel,
                            temp_storage=storage,
                        )
                    else:
                        result, result_values = coop.merge_sort_pairs(
                            group,
                            key_input,
                            value_input,
                            descending=descending,
                            temp_storage=storage,
                        )
                else:
                    if cutlass.const_expr(partial):
                        result = coop.merge_sort_keys(
                            group,
                            key_input,
                            descending=descending,
                            valid_items=valid,
                            oob_default=sentinel,
                            temp_storage=storage,
                        )
                    else:
                        result = coop.merge_sort_keys(
                            group,
                            key_input,
                            descending=descending,
                            temp_storage=storage,
                        )
                if cutlass.const_expr(reuse and width == 64 and manual_sync):
                    storage.sync()
        for item in cutlass.range_constexpr(items_per_thread):
            outputs[thread * items_per_thread + item] = result[item]
            associated[thread * items_per_thread + item] = result_values[item]
            key_checks[thread * items_per_thread + item] = keys[item]
            value_checks[thread * items_per_thread + item] = values[item]

    @cute.jit
    def launch(
        source: cute.Pointer,
        payload: cute.Pointer,
        output: cute.Pointer,
        associations: cute.Pointer,
        check_keys: cute.Pointer,
        check_values: cute.Pointer,
        valid: cutlass.Int64,
        repeats: cutlass.Int32,
        items_per_thread: cutlass.Constexpr,
    ):
        kernel(
            source,
            payload,
            output,
            associations,
            check_keys,
            check_values,
            valid,
            repeats,
            items_per_thread,
        ).launch(grid=1, block=block)

    source = values_for(dtype, size, shift=17)
    if infinite_sentinel:
        source[::tile] = sentinel
    payload = (np.arange(size) % 101).astype(value_dtype)
    if is_float_dtype(value_dtype):
        payload += np.dtype(value_dtype).type(0.25)
    observed, associated = np.zeros_like(source), np.zeros_like(payload)
    preserved_keys, preserved_values = (
        np.zeros_like(source),
        np.zeros_like(payload),
    )
    with (
        device_array(source) as src,
        device_array(payload) as val,
        device_array(observed) as out,
        device_array(associated) as assoc,
        device_array(preserved_keys) as keys_check,
        device_array(preserved_values) as values_check,
    ):
        args = (
            src,
            val,
            out,
            assoc,
            keys_check,
            values_check,
            cutlass.Int64(count),
            cutlass.Int32(3 if reuse else 1),
        )
        compiled = (
            cute.compile[compile_options](launch, *args, items_per_thread)
            if compile_options
            else cute.compile(launch, *args, items_per_thread)
        )
        compiled(*args)
    np.testing.assert_array_equal(preserved_keys, source)
    np.testing.assert_array_equal(preserved_values, payload)
    for start in range(0, size, tile):
        if selected_groups and (start // tile) % 2:
            np.testing.assert_array_equal(
                observed[start : start + tile], source[start : start + tile]
            )
            continue
        valid_count = count if partial else tile
        expected = np.sort(source[start : start + valid_count])
        if descending:
            expected = expected[::-1]
        np.testing.assert_array_equal(
            observed[start : start + valid_count], expected
        )
        if pairs:
            actual = sorted(
                zip(
                    observed[start : start + valid_count].tolist(),
                    associated[start : start + valid_count].tolist(),
                )
            )
            original = sorted(
                zip(
                    source[start : start + valid_count].tolist(),
                    payload[start : start + valid_count].tolist(),
                )
            )
            assert actual == original


@parametrize_sweep(
    "items_per_thread, pairs, dtype",
    product((1, 4), (False, True), NUMPY_DTYPES),
    pr_cases={
        (1, False, np.int8),
        (4, True, np.uint8),
        (1, True, np.int16),
        (4, False, np.uint16),
        (1, False, np.int32),
        (4, True, np.uint32),
        (1, False, np.int64),
        (4, True, np.uint64),
        (1, False, np.float32),
        (4, True, np.float64),
        (4, False, np.float16),
        (1, True, ml_dtypes.bfloat16),
    },
)
def test_numeric_keys(dtype, pairs, items_per_thread):
    _run(dtype=dtype, pairs=pairs, items_per_thread=items_per_thread)


@parametrize_sweep(
    "prefix, descending, width",
    product(
        ("zero", "one", "interior", "full"),
        (False, True),
        (1, 2, 4, 8, 16, 32, 64),
    ),
    pr_cases={
        ("zero", False, 1),
        ("one", True, 2),
        ("interior", False, 4),
        ("full", True, 8),
        ("zero", True, 16),
        ("one", False, 32),
        ("interior", True, 64),
    },
)
def test_group_prefix(width, descending, prefix):
    count = {"zero": 0, "one": 1, "interior": width * 3 - 1, "full": width * 3}[
        prefix
    ]
    _run(width=width, partial=True, count=count, descending=descending)


@pytest.mark.parametrize("rebuilt", ("keys", "values", "both"))
@pytest.mark.parametrize("inferred", (False, True))
def test_rebuilt_inputs(rebuilt, inferred):
    _run(rebuilt=rebuilt, inferred=inferred, width=8, partial=True)


@pytest.mark.parametrize(
    "value_dtype", (np.int8, np.uint16, np.float32, np.uint64)
)
def test_independent_value_type(value_dtype):
    _run(value_dtype=value_dtype, width=32, partial=True)


@pytest.mark.parametrize("dtype", NUMPY_DTYPES)
@pytest.mark.parametrize("descending", (False, True))
def test_partial_key_types(dtype, descending):
    _run(dtype=dtype, partial=True, descending=descending)


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("descending", (False, True))
@pytest.mark.parametrize("width", (8, 64))
@pytest.mark.parametrize("pairs", (False, True))
def test_infinite_partial_bound(dtype, descending, width, pairs):
    """Keep a valid infinite key even when padding uses the same infinity.

    The first valid item of each tile equals the selected sentinel. The valid
    prefix and pair-association checks must still preserve it, distinguishing
    real input from padding for either sort direction.
    """

    _run(
        dtype=dtype,
        descending=descending,
        width=width,
        pairs=pairs,
        partial=True,
        infinite_sentinel=True,
    )


def test_rebuilt_keys_only():
    _run(pairs=False, rebuilt="keys", inferred=True)


def test_subclass_keys_sort_stored_items():
    # ThreadData is not meant to be subclassed. Primitives read the stored
    # items, not an overridden __getitem__.
    class ScaledKeys(coop.ThreadData):
        def __getitem__(self, index):
            return super().__getitem__(index) * cutlass.Int32(10)

    @cute.kernel
    def kernel(destination: cute.Pointer):
        block = coop.this_block()
        key = cutlass.Int32(32 - cute.arch.thread_idx()[0])
        keys = ScaledKeys.from_values(key)
        coop.store(block, destination, coop.merge_sort_keys(block, keys))

    @cute.jit
    def launch(destination: cute.Pointer):
        kernel(destination).launch(grid=1, block=32)

    output = np.zeros(32, dtype=np.int32)
    with device_array(output) as destination:
        launch(destination)
    np.testing.assert_array_equal(output, np.arange(1, 33))


@pytest.mark.parametrize("block", ((16, 1, 1), (8, 8, 1), (4, 4, 4)))
def test_block_dimensions(block):
    _run(block=block, partial=True)


@pytest.mark.parametrize("sharing", ("shared", "exclusive"))
def test_storage_alignment_minimum(sharing):
    """Treat one-byte caller alignment as a minimum for native sort scratch.

    Shared and exclusive descriptors reserve enough capacity but request less
    alignment than the sort needs. The repeated sort must still produce valid
    results with correctly placed scratch.
    """

    _run(reuse=True, sharing=sharing, alignment=1, capacity=8192)


@pytest.mark.parametrize("sharing", ("shared", "exclusive"))
@pytest.mark.parametrize("manual_sync", (False, True))
def test_reuse_storage(sharing, manual_sync):
    """Reuse each sort call site's scratch across runtime iterations.

    Exclusive storage gives a call site its own slice, which is still reused
    on the next iteration. Manual mode supplies the barrier after the call;
    automatic mode delegates that reuse barrier to the provider.
    """

    _run(reuse=True, sharing=sharing, manual_sync=manual_sync, alignment=128)


@pytest.mark.parametrize("width", (1, 8, 32))
def test_selected_warp_groups(width):
    """Run complete alternating groups while their siblings skip the sort.

    Repeating the call exercises group-local scratch reuse. Skipped groups
    retain their original keys. Active groups must sort without requiring
    their inactive siblings to join synchronization.
    """

    _run(width=width, reuse=True, selected_groups=True)


def test_undersized_storage():
    with pytest.raises(
        (ValueError, DSLRuntimeError), match="size|capacity|bytes|storage"
    ):
        _run(reuse=True, capacity=1)


@pytest.mark.parametrize("width", (8, 64))
def test_final_cubin(tmp_path, width):
    """Check inlining after validating a partial block or logical-warp sort.

    The numerical harness runs before SASS inspection. Provider symbols and
    generic LD/ST must be absent, and logical-warp code must omit BAR.SYNC.
    Compiler warp-synchronization helper calls may remain. No allocation size
    or particular warp sequence is required.
    """

    tool = find_nvidia_binary_utility("cuobjdump")
    if tool is None:
        pytest.skip("cuobjdump is required for final linked code inspection")
    _run(
        width=width,
        partial=True,
        compile_options=(KeepCUBIN(True), DumpDir(str(tmp_path))),
    )
    cubins = list(tmp_path.rglob("*.cubin"))
    assert cubins
    for cubin in cubins:
        sass = subprocess.check_output(
            [tool, "--dump-sass", str(cubin)], text=True
        )
        assert "cuda_coop_cutlass_merge_sort_" not in sass
        assert re.search(r"\b(?:LD|ST)(?:\.[A-Z0-9_]+)*\b", sass) is None
        if width < 64:
            assert re.search(r"\bBAR\.SYNC\b", sass) is None


@pytest.mark.parametrize("count", (-1, 193, 1 << 32))
def test_runtime_count_traps(count):
    """Run invalid counts in children to protect the test's CUDA context.

    A device trap leaves the CUDA context unusable. Each count therefore runs
    in a separate child. The counts are negative, one above the 192-item tile,
    and 2**32, which would wrap to valid zero if narrowed before validation.
    The child imports the same package as the parent. A nonzero exit must
    include a CUDA trap or launch-failure message, so unrelated Python errors
    cannot pass.
    """

    script = (
        "import sys, types\n"
        f"sys.path[:] = {sys.path!r}\n"
        "tests = types.ModuleType('tests')\n"
        f"tests.__path__ = {[str(TESTS_ROOT)]!r}\n"
        "sys.modules['tests'] = tests\n"
        "import cuda.coop.cutlass as coop\n"
        f"assert coop.__file__ == {coop.__file__!r}\n"
        "from tests.runtime.test_merge_sort import _run\n"
        f"_run(partial=True, count={count})\n"
        "raise AssertionError('invalid count did not trap')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode != 0, output
    assert any(
        error in output
        for error in (
            "ILLEGAL_INSTRUCTION",
            "LAUNCH_FAILED",
            "illegal instruction",
            "launch failed",
            "CUDA Driver call failed: 715",
            "CUDA Driver call failed: 719",
        )
    ), output
