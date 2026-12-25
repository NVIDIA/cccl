# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import math

import numpy as np
import pytest
from _utils.device_array import DeviceArray

import cuda.compute
from cuda.compute import (
    ConstantIterator,
    CountingIterator,
    deserialize,
    make_histogram_even,
    serialize,
)
from cuda.compute._utils.temp_storage_buffer import TempStorageBuffer

try:
    from cuda.compute._build_info import USING_V2
except ImportError:
    USING_V2 = False

DTYPE_LIST = [
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.float16,
    np.float32,
    np.float64,
]


def get_mark(dt, log_size):
    if log_size + np.log2(np.dtype(dt).itemsize) < 21:
        return tuple()
    return pytest.mark.large


def type_to_problem_sizes(dtype):
    if dtype in [np.uint8, np.int8]:
        return [8, 10, 12, 14]
    elif dtype in [np.float16, np.uint16, np.int16]:
        return [10, 12, 14, 16]
    elif dtype in [np.uint32, np.int32, np.float32]:
        return [12, 14, 16, 18]
    elif dtype in [np.uint64, np.int64, np.float64]:
        return [12, 14, 16, 18]
    else:
        raise ValueError("Unsupported dtype")


dtype_size_pairs = [
    pytest.param(dt, 2**log_size, marks=get_mark(dt, log_size))
    for dt in DTYPE_LIST
    for log_size in type_to_problem_sizes(dt)
]


def random_int_array(size, dtype):
    if np.issubdtype(dtype, np.integer):
        if dtype in [np.uint8, np.int8]:
            max_val = 126
        else:
            max_val = 1024
        return np.random.randint(0, max_val, size=size).astype(dtype)
    else:
        # For floating point, generate values in similar range
        return (np.random.random(size) * 1024).astype(dtype)


def compute_reference_histogram(h_samples, num_levels, lower_level, upper_level):
    # Filter samples within range [lower_level, upper_level)
    valid_mask = (h_samples >= lower_level) & (h_samples < upper_level)
    valid_samples = h_samples[valid_mask]

    if len(valid_samples) == 0:
        return np.zeros(num_levels - 1, dtype=np.int32)

    # Compute bin indices for valid samples using float arithmetic
    bin_indices = (
        (valid_samples.astype(np.float64) - lower_level)
        * (num_levels - 1)
        / (upper_level - lower_level)
    ).astype(int)

    # Ensure indices are within valid range [0, num_levels-2]
    bin_indices = np.clip(bin_indices, 0, num_levels - 2)

    # Use bincount to get histogram
    histogram = np.bincount(bin_indices, minlength=num_levels - 1)

    return histogram.astype(np.int32)


@pytest.mark.no_verify_sass(reason="LDL/STL instructions emitted for this test.")
@pytest.mark.parametrize("dtype,num_samples", dtype_size_pairs)
def test_device_histogram_basic_use(dtype, num_samples):
    if dtype in [np.uint8, np.int8]:
        max_level = 126.0
        max_level_count = 127
    else:
        max_level = 1024.0
        max_level_count = 1025

    num_levels = max_level_count
    lower_level = dtype(0.0)
    upper_level = dtype(max_level)

    h_samples = random_int_array(num_samples, dtype)
    d_samples = DeviceArray.from_numpy(h_samples)

    d_histogram = DeviceArray.from_numpy(np.zeros(num_levels - 1, dtype=np.int32))

    cuda.compute.histogram_even(
        d_samples=d_samples,
        d_histogram=d_histogram,
        num_output_levels=num_levels,
        lower_level=lower_level,
        upper_level=upper_level,
        num_samples=num_samples,
    )

    h_expected = compute_reference_histogram(
        h_samples, num_levels, lower_level, upper_level
    )
    h_result = d_histogram.copy_to_host()

    np.testing.assert_array_equal(h_result, h_expected)


@pytest.mark.no_verify_sass(reason="LDL/STL instructions emitted for this test.")
def test_device_histogram_sample_iterator():
    max_level_count = 1025
    num_levels = max_level_count
    num_bins = num_levels - 1

    samples_per_bin = 10
    adjusted_total_samples = num_bins * samples_per_bin

    counting_it = CountingIterator(np.int32(0))

    d_histogram = DeviceArray.from_numpy(np.zeros(num_levels - 1, dtype=np.int32))

    # Set up levels so that values 0 to adjusted_total_samples-1 are evenly distributed
    lower_level = np.int32(0.0)
    upper_level = np.int32(adjusted_total_samples)

    cuda.compute.histogram_even(
        d_samples=counting_it,
        d_histogram=d_histogram,
        num_output_levels=num_levels,
        lower_level=lower_level,
        upper_level=upper_level,
        num_samples=adjusted_total_samples,
    )

    # Each bin should have exactly samples_per_bin elements
    h_expected = np.full(num_bins, samples_per_bin, dtype=np.int32)
    h_result = d_histogram.copy_to_host()

    np.testing.assert_array_equal(h_result, h_expected)


def test_device_histogram_single_sample():
    h_samples = np.array([5.0], dtype=np.float32)
    d_samples = DeviceArray.from_numpy(h_samples)

    num_levels = 5
    lower_level = np.float32(0.0)
    upper_level = np.float32(10.0)

    d_histogram = DeviceArray.from_numpy(np.zeros(num_levels - 1, dtype=np.int32))

    cuda.compute.histogram_even(
        d_samples=d_samples,
        d_histogram=d_histogram,
        num_output_levels=num_levels,
        lower_level=lower_level,
        upper_level=upper_level,
        num_samples=1,
    )

    # Sample 5.0 should go into bin 2 (bins: [0,2.5), [2.5,5), [5,7.5), [7.5,10))
    h_expected = np.array([0, 0, 1, 0], dtype=np.int32)
    h_result = d_histogram.copy_to_host()

    np.testing.assert_array_equal(h_result, h_expected)


def test_device_histogram_out_of_range():
    h_samples = np.array([-1.0, 0.5, 5.5, 10.5, 15.0], dtype=np.float32)
    d_samples = DeviceArray.from_numpy(h_samples)

    num_levels = 3  # 2 bins: [0,5), [5,10)
    lower_level = np.float32(0.0)
    upper_level = np.float32(10.0)

    d_histogram = DeviceArray.from_numpy(np.zeros(num_levels - 1, dtype=np.int32))

    cuda.compute.histogram_even(
        d_samples=d_samples,
        d_histogram=d_histogram,
        num_output_levels=num_levels,
        lower_level=lower_level,
        upper_level=upper_level,
        num_samples=len(h_samples),
    )

    # Only 0.5 (bin 0) and 5.5 (bin 1) should be counted
    # -1.0, 10.5, and 15.0 are out of range
    h_expected = np.array([1, 1], dtype=np.int32)
    h_result = d_histogram.copy_to_host()

    np.testing.assert_array_equal(h_result, h_expected)


def test_device_histogram_with_stream(cuda_stream):
    h_samples = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    d_samples = DeviceArray.from_numpy(h_samples, stream=cuda_stream)

    num_levels = 5  # 4 bins: [0,2), [2,4), [4,6), [6,8)
    lower_level = np.float32(0.0)
    upper_level = np.float32(8.0)

    d_histogram = DeviceArray.from_numpy(
        np.zeros(num_levels - 1, dtype=np.int32), stream=cuda_stream
    )

    cuda.compute.histogram_even(
        d_samples=d_samples,
        d_histogram=d_histogram,
        num_output_levels=num_levels,
        lower_level=lower_level,
        upper_level=upper_level,
        num_samples=len(h_samples),
        stream=cuda_stream,
    )

    h_result = d_histogram.copy_to_host(stream=cuda_stream)

    # Expected: bin 0: [1.0, 2.0), bin 1: [2.0, 4.0), bin 2: [4.0, 6.0), bin 3: [6.0, 8.0)
    # Values: 1.0->bin0, 2.0->bin1, 3.0->bin1, 4.0->bin2, 5.0->bin2, 6.0->bin3, 7.0->bin3, 8.0->out_of_range
    h_expected = np.array([1, 2, 2, 2], dtype=np.int32)

    np.testing.assert_array_equal(h_result, h_expected)


@pytest.mark.no_verify_sass(reason="LDL/STL instructions emitted for this test.")
def test_device_histogram_with_constant_iterator():
    constant_it = ConstantIterator(np.float32(3.0))

    num_samples = 10
    num_levels = 5  # 4 bins: [0,2), [2,4), [4,6), [6,8)
    lower_level = np.float32(0.0)
    upper_level = np.float32(8.0)

    d_histogram = DeviceArray.from_numpy(np.zeros(num_levels - 1, dtype=np.int32))

    cuda.compute.histogram_even(
        d_samples=constant_it,
        d_histogram=d_histogram,
        num_output_levels=num_levels,
        lower_level=lower_level,
        upper_level=upper_level,
        num_samples=num_samples,
    )

    h_result = d_histogram.copy_to_host()

    # Expected: All 10 samples have value 3.0, which falls in bin 1 [2,4)
    h_expected = np.array([0, 10, 0, 0], dtype=np.int32)

    np.testing.assert_array_equal(h_result, h_expected)


def test_histogram_even():
    num_samples = 10
    h_samples = np.array(
        [2.2, 6.1, 7.1, 2.9, 3.5, 0.3, 2.9, 2.1, 6.1, 999.5], dtype="float32"
    )
    d_samples = DeviceArray.from_numpy(h_samples)
    num_levels = 7
    d_histogram = DeviceArray.empty(num_levels - 1, np.int32)
    lower_level = np.float32(0)
    upper_level = np.float32(12)

    # Run histogram with automatic temp storage allocation
    cuda.compute.histogram_even(
        d_samples=d_samples,
        d_histogram=d_histogram,
        num_output_levels=num_levels,
        lower_level=lower_level,
        upper_level=upper_level,
        num_samples=num_samples,
    )

    # Check the result is correct
    h_actual_histogram = d_histogram.copy_to_host()
    # Calculate expected histogram using numpy
    h_expected_histogram, _ = np.histogram(
        h_samples, bins=num_levels - 1, range=(lower_level, upper_level)
    )
    h_expected_histogram = h_expected_histogram.astype("int32")

    np.testing.assert_array_equal(h_actual_histogram, h_expected_histogram)


def test_histogram_cache_bug_crosses_256_bin_threshold():
    # GH:#7622
    # Regression test for a bug where the histogram build artifact for
    # num_bins <= 256 would be reused for larger bin counts, resulting
    # in invalid shared memory accesses, because a different shared
    # memory strategy is used for num_bins > 256.
    num_samples = 128
    h_num_output_levels = np.array([0], dtype=np.int32)
    h_lower_level = np.array([0], dtype=np.int32)
    h_upper_level = np.array([0], dtype=np.int32)

    # First: 128 bins (uses shared memory, privatized_smem_bins=256)
    num_bins_1 = 128
    h_num_output_levels[0] = num_bins_1 + 1
    h_lower_level[0] = 0
    h_upper_level[0] = num_bins_1

    h_samples = np.random.randint(0, num_bins_1, size=num_samples, dtype=np.int32)
    d_samples = DeviceArray.from_numpy(h_samples)
    d_histogram = DeviceArray.from_numpy(np.zeros(num_bins_1, dtype=np.int32))

    hist = cuda.compute.make_histogram_even(
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
    )
    temp_bytes = hist(
        temp_storage=None,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
    )
    temp_storage = DeviceArray.empty(temp_bytes, np.uint8)
    hist(
        temp_storage=temp_storage,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
    )
    assert int(d_histogram.copy_to_host().sum()) == num_samples

    num_bins_2 = 2048
    h_num_output_levels[0] = num_bins_2 + 1
    h_lower_level[0] = 0
    h_upper_level[0] = num_bins_2

    h_samples = np.random.randint(0, num_bins_2, size=num_samples, dtype=np.int32)
    d_samples = DeviceArray.from_numpy(h_samples)
    d_histogram = DeviceArray.from_numpy(np.zeros(num_bins_2, dtype=np.int32))

    hist2 = cuda.compute.make_histogram_even(
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
    )

    temp_bytes2 = hist2(
        temp_storage=None,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
    )
    temp_storage2 = DeviceArray.empty(temp_bytes2, np.uint8)
    hist2(
        temp_storage=temp_storage2,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
    )
    assert int(d_histogram.copy_to_host().sum()) == num_samples


@pytest.mark.thread_unsafe(
    reason="Clears the process-wide caches and asserts wrapper identity, which a concurrent instance's clear breaks."
)
def test_histogram_cache_reuses_artifact_when_bounds_change():
    cuda.compute.clear_all_caches()

    num_samples = 8
    num_levels = 5
    d_samples = DeviceArray.from_numpy(np.arange(num_samples, dtype=np.float32))
    d_histogram = DeviceArray.empty(num_levels - 1, np.int32)
    h_num_output_levels = np.array([num_levels], dtype=np.int32)

    h_lower_level_1 = np.array([0], dtype=np.float32)
    h_upper_level_1 = np.array([8], dtype=np.float32)
    h_lower_level_2 = np.array([10], dtype=np.float32)
    h_upper_level_2 = np.array([18], dtype=np.float32)

    hist1 = cuda.compute.make_histogram_even(
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level_1,
        h_upper_level=h_upper_level_1,
        num_samples=num_samples,
    )
    hist2 = cuda.compute.make_histogram_even(
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level_2,
        h_upper_level=h_upper_level_2,
        num_samples=num_samples,
    )
    assert hist1 is hist2

    d_samples = DeviceArray.from_numpy(np.arange(10, 18, dtype=np.float32))
    d_histogram.copy_from_host(np.zeros(num_levels - 1, dtype=np.int32))
    temp_bytes = hist2(
        temp_storage=None,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level_2,
        h_upper_level=h_upper_level_2,
        num_samples=num_samples,
    )
    temp_storage = DeviceArray.empty(temp_bytes, np.uint8)
    hist2(
        temp_storage=temp_storage,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level_2,
        h_upper_level=h_upper_level_2,
        num_samples=num_samples,
    )
    np.testing.assert_array_equal(
        d_histogram.copy_to_host(), np.array([2, 2, 2, 2], dtype=np.int32)
    )


@pytest.mark.thread_unsafe(
    reason="Clears the process-wide caches and asserts wrapper identity, which a concurrent instance's clear breaks."
)
def test_histogram_cache_reuses_artifact_for_same_offset_width():
    cuda.compute.clear_all_caches()

    num_levels = 5
    d_histogram = DeviceArray.empty(num_levels - 1, np.int32)
    h_num_output_levels = np.array([num_levels], dtype=np.int32)
    h_lower_level = np.array([0], dtype=np.float32)
    h_upper_level = np.array([12], dtype=np.float32)

    hist1 = cuda.compute.make_histogram_even(
        d_samples=DeviceArray.from_numpy(np.arange(8, dtype=np.float32)),
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=8,
    )
    hist2 = cuda.compute.make_histogram_even(
        d_samples=DeviceArray.from_numpy(np.arange(12, dtype=np.float32)),
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=12,
    )
    assert hist1 is hist2

    # Build-only call that crosses v1's offset-width threshold without
    # allocating or executing that many samples.
    large_num_samples = math.ceil(
        np.iinfo(np.int32).max / np.dtype(np.float32).itemsize
    )
    hist3 = cuda.compute.make_histogram_even(
        d_samples=DeviceArray.from_numpy(np.arange(12, dtype=np.float32)),
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=large_num_samples,
    )
    # v2 always compiles 64-bit offsets, so it shares one build; v1 selects
    # the offset type at build time.
    if USING_V2:
        assert hist3 is hist1
    else:
        assert hist3 is not hist1

    d_samples = DeviceArray.from_numpy(np.arange(12, dtype=np.float32))
    d_histogram.copy_from_host(np.zeros(num_levels - 1, dtype=np.int32))
    temp_bytes = hist2(
        temp_storage=None,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=12,
    )
    temp_storage = DeviceArray.empty(temp_bytes, np.uint8)
    hist2(
        temp_storage=temp_storage,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=12,
    )
    np.testing.assert_array_equal(
        d_histogram.copy_to_host(), np.array([3, 3, 3, 3], dtype=np.int32)
    )


@pytest.mark.thread_unsafe(
    reason="Clears the process-wide caches and asserts wrapper identity, which a concurrent instance's clear breaks."
)
def test_histogram_cache_reuses_artifact_across_level_counts():
    # GH:#11418
    cuda.compute.clear_all_caches()

    num_samples = 64
    h_samples = np.random.randint(0, 2048, size=num_samples, dtype=np.int32)
    d_samples = DeviceArray.from_numpy(h_samples)
    h_lower_level = np.array([0], dtype=np.int32)
    h_upper_level = np.array([2048], dtype=np.int32)

    def make(num_levels):
        return cuda.compute.make_histogram_even(
            d_samples=d_samples,
            d_histogram=DeviceArray.empty(num_levels - 1, np.int32),
            h_num_output_levels=np.array([num_levels], dtype=np.int32),
            h_lower_level=h_lower_level,
            h_upper_level=h_upper_level,
            num_samples=num_samples,
        )

    # Level counts within the same privatized shared-memory regime share a
    # build on both backends.
    hist_5 = make(5)
    hist_9 = make(9)
    assert hist_5 is hist_9

    # Crossing the 256-bin threshold changes the v1 kernel; v2 takes the level
    # count at launch and keeps sharing one build.
    hist_129 = make(129)
    hist_2049 = make(2049)
    if USING_V2:
        assert hist_129 is hist_2049
        assert hist_129 is hist_5
    else:
        assert hist_129 is not hist_2049

    # The shared builds must honour each call's own level count.
    for hist, num_levels in ((hist_9, 9), (hist_2049, 2049)):
        h_num_output_levels = np.array([num_levels], dtype=np.int32)
        d_histogram = DeviceArray.from_numpy(np.zeros(num_levels - 1, dtype=np.int32))
        temp_bytes = hist(
            temp_storage=None,
            d_samples=d_samples,
            d_histogram=d_histogram,
            h_num_output_levels=h_num_output_levels,
            h_lower_level=h_lower_level,
            h_upper_level=h_upper_level,
            num_samples=num_samples,
        )
        temp_storage = DeviceArray.empty(temp_bytes, np.uint8)
        hist(
            temp_storage=temp_storage,
            d_samples=d_samples,
            d_histogram=d_histogram,
            h_num_output_levels=h_num_output_levels,
            h_lower_level=h_lower_level,
            h_upper_level=h_upper_level,
            num_samples=num_samples,
        )
        h_expected, _ = np.histogram(h_samples, bins=num_levels - 1, range=(0, 2048))
        np.testing.assert_array_equal(
            d_histogram.copy_to_host(), h_expected.astype(np.int32)
        )


@pytest.mark.parametrize("strided_arg", ["d_samples", "d_histogram"])
def test_histogram_even_rejects_non_contiguous_on_cache_hit(strided_arg):
    class DeviceArrayView:
        def __init__(self, size, step):
            h_base = np.zeros(size * step, dtype=np.int32)
            self._base = DeviceArray.from_numpy(h_base)
            self.__cuda_array_interface__ = {
                **self._base.__cuda_array_interface__,
                "shape": (size,),
                "strides": (step * h_base.itemsize,),
            }

    num_samples = 8

    def make(num_levels, strided_arg=None):
        def view(name, size):
            return DeviceArrayView(size, 2 if name == strided_arg else 1)

        return cuda.compute.make_histogram_even(
            d_samples=view("d_samples", num_samples),
            d_histogram=view("d_histogram", num_levels - 1),
            h_num_output_levels=np.array([num_levels], dtype=np.int32),
            h_lower_level=np.array([0], dtype=np.int32),
            h_upper_level=np.array([8], dtype=np.int32),
            num_samples=num_samples,
        )

    # Warm the cache with contiguous arrays of the same type.
    make(5)

    with pytest.raises(ValueError, match="Non-contiguous arrays are not supported."):
        make(9, strided_arg)


@pytest.mark.thread_unsafe(
    reason="Clears the process-wide caches, which a concurrent instance could refill."
)
@pytest.mark.parametrize("warm_cache", [False, True])
@pytest.mark.parametrize("view_order", ["C", "F"])
def test_histogram_even_accepts_size_one_axis_with_any_stride(view_order, warm_cache):
    class DeviceArrayView:
        def __init__(self, h_array, canonical):
            self.base = DeviceArray.from_numpy(h_array)
            shape = (1, h_array.size)
            strides = (h_array.nbytes if canonical else 0, h_array.itemsize)
            if view_order == "F":
                shape, strides = shape[::-1], strides[::-1]
            self.__cuda_array_interface__ = {
                **self.base.__cuda_array_interface__,
                "shape": shape,
                "strides": strides,
            }

    cuda.compute.clear_all_caches()
    h_samples = np.arange(8, dtype=np.int32)

    def run(canonical):
        d_histogram = DeviceArrayView(np.zeros(4, dtype=np.int32), canonical)
        cuda.compute.histogram_even(
            d_samples=DeviceArrayView(h_samples, canonical),
            d_histogram=d_histogram,
            num_output_levels=5,
            lower_level=np.int32(0),
            upper_level=np.int32(8),
            num_samples=h_samples.size,
        )
        np.testing.assert_array_equal(d_histogram.base.copy_to_host(), [2] * 4)

    if warm_cache:
        run(canonical=True)
    run(canonical=False)


def test_histogram_even_nested_call_from_stream_protocol(cuda_stream):
    h_samples = np.arange(8, dtype=np.int32)
    d_samples = DeviceArray.from_numpy(h_samples, stream=cuda_stream)

    def run(d_histogram, stream):
        cuda.compute.histogram_even(
            d_samples=d_samples,
            d_histogram=d_histogram,
            num_output_levels=len(d_histogram) + 1,
            lower_level=np.int32(0),
            upper_level=np.int32(8),
            num_samples=h_samples.size,
            stream=stream,
        )

    d_outer = DeviceArray.from_numpy(np.zeros(4, dtype=np.int32), stream=cuda_stream)
    d_inner = DeviceArray.from_numpy(np.zeros(8, dtype=np.int32), stream=cuda_stream)

    class NestingStream:
        def __cuda_stream__(self):
            run(d_inner, cuda_stream)
            return cuda_stream.__cuda_stream__()

    run(d_outer, NestingStream())

    np.testing.assert_array_equal(d_outer.copy_to_host(stream=cuda_stream), [2] * 4)
    np.testing.assert_array_equal(d_inner.copy_to_host(stream=cuda_stream), [1] * 8)


@pytest.mark.parametrize(
    "nesting_arg",
    [
        "temp_storage",
        "d_samples",
        "d_histogram",
        "h_num_output_levels",
        "h_lower_level",
        "h_upper_level",
        "num_samples",
    ],
)
def test_histogram_even_nested_call_from_argument(nesting_arg):
    h_samples = np.arange(8, dtype=np.int32)
    d_samples = DeviceArray.from_numpy(h_samples)
    d_outer = DeviceArray.from_numpy(np.zeros(4, dtype=np.int32))
    d_inner = DeviceArray.from_numpy(np.zeros(8, dtype=np.int32))
    # The nested call must not reuse the outer samples pointer, or a stale
    # binding would go unnoticed.
    d_inner_samples = DeviceArray.from_numpy(np.zeros(8, dtype=np.int32))

    class Nesting:
        on_read = None

        def notify_read(self):
            on_read, self.on_read = self.on_read, None
            if on_read is not None:
                on_read()

    class NestingArray(Nesting):
        def __init__(self, base):
            self._base = base
            self.nbytes = base.nbytes

        @property
        def __cuda_array_interface__(self):
            self.notify_read()
            return self._base.__cuda_array_interface__

    class NestingHostArray(Nesting, np.ndarray):
        @property
        def data(self):
            self.notify_read()
            return super().data

    class NestingInt(Nesting):
        def __init__(self, value):
            self._value = value

        def __int__(self):
            self.notify_read()
            return self._value

    def host_array(value):
        return np.array([value], dtype=np.int32).view(NestingHostArray)

    def launch_args(d_samples, d_histogram):
        num_output_levels = d_histogram.nbytes // np.dtype(np.int32).itemsize + 1
        return {
            "d_samples": d_samples,
            "d_histogram": d_histogram,
            "h_num_output_levels": host_array(num_output_levels),
            "h_lower_level": host_array(0),
            "h_upper_level": host_array(8),
            "num_samples": h_samples.size,
        }

    # The nested call launches the same wrapper, on arrays of the same type.
    outer = launch_args(NestingArray(d_samples), NestingArray(d_outer))
    inner = launch_args(NestingArray(d_inner_samples), NestingArray(d_inner))

    histogram = make_histogram_even(**outer)
    outer["temp_storage"] = NestingArray(
        DeviceArray.empty(histogram(temp_storage=None, **outer), np.uint8)
    )
    inner["temp_storage"] = DeviceArray.empty(
        histogram(temp_storage=None, **inner), np.uint8
    )

    nested_calls = []

    def run_nested():
        nested_calls.append(nesting_arg)
        histogram(**inner)

    outer["num_samples"] = NestingInt(h_samples.size)
    outer[nesting_arg].on_read = run_nested
    histogram(**outer)

    assert nested_calls == [nesting_arg]
    np.testing.assert_array_equal(d_outer.copy_to_host(), [2] * 4)
    np.testing.assert_array_equal(d_inner.copy_to_host(), [8] + [0] * 7)


def test_histogram_even_accepts_arrays_without_strides():
    class DeviceArrayWithoutStrides:
        def __init__(self, h_array):
            self.base = DeviceArray.from_numpy(h_array)
            self.__cuda_array_interface__ = {
                key: value
                for key, value in self.base.__cuda_array_interface__.items()
                if key != "strides"
            }

    d_samples = DeviceArrayWithoutStrides(np.arange(8, dtype=np.int32))

    # The second call reuses the build of the first one.
    for num_bins in (4, 8):
        d_histogram = DeviceArrayWithoutStrides(np.zeros(num_bins, dtype=np.int32))
        cuda.compute.histogram_even(
            d_samples=d_samples,
            d_histogram=d_histogram,
            num_output_levels=num_bins + 1,
            lower_level=np.int32(0),
            upper_level=np.int32(8),
            num_samples=8,
        )
        np.testing.assert_array_equal(
            d_histogram.base.copy_to_host(), [8 // num_bins] * num_bins
        )


def test_make_histogram_even_rejects_mismatched_bound_dtypes():
    num_samples = 8
    d_samples = DeviceArray.from_numpy(np.arange(num_samples, dtype=np.int32))
    d_histogram = DeviceArray.empty(4, np.int32)

    with pytest.raises(TypeError, match="must have the same dtype"):
        cuda.compute.make_histogram_even(
            d_samples=d_samples,
            d_histogram=d_histogram,
            h_num_output_levels=np.array([5], dtype=np.int32),
            h_lower_level=np.array([0], dtype=np.int32),
            h_upper_level=np.array([8], dtype=np.float32),
            num_samples=num_samples,
        )


def _run(
    histogram,
    *,
    d_samples,
    d_histogram,
    h_num_output_levels,
    h_lower_level,
    h_upper_level,
    num_samples,
):
    bytes_needed = histogram(
        temp_storage=None,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
    )
    tmp = TempStorageBuffer(bytes_needed, None)
    histogram(
        temp_storage=tmp,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
    )


@pytest.mark.serialization
def test_serialize_deserialize_histogram_even_round_trip():
    num_samples = 10
    h_samples = np.array(
        [2.2, 6.1, 7.1, 2.9, 3.5, 0.3, 2.9, 2.1, 6.1, 999.5], dtype="float32"
    )
    d_samples = DeviceArray.from_numpy(h_samples)
    num_levels = 7
    d_histogram = DeviceArray.empty(num_levels - 1, "int32")
    h_num_output_levels = np.array([num_levels], dtype=np.int32)
    h_lower_level = np.array([0.0], dtype=np.float32)
    h_upper_level = np.array([12.0], dtype=np.float32)

    builder = make_histogram_even(
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
    )
    blob = serialize(builder)
    assert len(blob) > 0

    loaded = deserialize(blob)
    _run(
        loaded,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
    )

    expected, _ = np.histogram(
        h_samples,
        bins=num_levels - 1,
        range=(float(h_lower_level[0]), float(h_upper_level[0])),
    )
    np.testing.assert_array_equal(d_histogram.copy_to_host(), expected.astype(np.int32))
