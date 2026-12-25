# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import math
from typing import Union, cast

import numpy as np

from .. import _bindings, types
from .. import _cccl_interop as cccl
from .._caching import cache_build_results, cache_with_registered_key_functions
from .._cccl_interop import (
    bind_cccl_iterator_state,
    get_cccl_iterator_state,
    to_cccl_value_state,
)
from .._serialization import BUILD_RESULTS, ITER, U64, VALUE, Serializable
from .._utils.protocols import (
    get_data_pointer,
    is_contiguous,
    is_device_array,
    validate_and_get_stream,
)
from .._utils.temp_storage_buffer import TempStorageBuffer
from ..typing import DeviceArrayLike, IteratorT

try:
    from .._build_info import USING_V2  # type: ignore[import-not-found]
except ImportError:
    USING_V2 = False

# CUB's detail::histogram::max_privatized_smem_bins.
_MAX_PRIVATIZED_SMEM_BINS = 256


class _Histogram(Serializable):
    __slots__ = [
        "_bound_build_result",
        "num_rows",
        "d_samples_cccl",
        "d_histogram_cccl",
        "h_num_output_levels_cccl",
        "h_lower_level_cccl",
        "h_upper_level_cccl",
        "build_results",
    ]

    __serialization_schema__ = (
        ("num_rows", U64),
        ("d_samples_cccl", ITER),
        ("d_histogram_cccl", ITER),
        ("h_num_output_levels_cccl", VALUE),
        ("h_lower_level_cccl", VALUE),
        ("h_upper_level_cccl", VALUE),
        ("build_results", BUILD_RESULTS(_bindings.DeviceHistogramBuildResult)),
    )

    def __init__(
        self,
        d_samples: DeviceArrayLike | IteratorT,
        d_histogram: DeviceArrayLike,
        h_num_output_levels: np.ndarray,
        h_lower_level: np.ndarray,
        h_upper_level: np.ndarray,
        num_samples: int,
        compute_capability=None,
    ):
        num_channels = 1
        num_active_channels = 1
        is_evenly_segmented = True
        self.num_rows = 1
        num_levels = h_num_output_levels[0]
        row_stride_samples = num_samples

        self.d_samples_cccl = cccl.to_cccl_input_iter(d_samples)
        self.d_histogram_cccl = cccl.to_cccl_output_iter(d_histogram)
        self.h_num_output_levels_cccl = cccl.to_cccl_value(h_num_output_levels)
        self.h_lower_level_cccl = cccl.to_cccl_value(h_lower_level)
        self.h_upper_level_cccl = cccl.to_cccl_value(h_upper_level)

        self.build_results, self._bound_build_result = cache_build_results(
            _bindings.DeviceHistogramBuildResult,
            d_samples,
            d_histogram,
            int(num_levels),
            h_lower_level.dtype,
            num_samples,
            is_evenly_segmented,
            compute_capability=compute_capability,
            builder=lambda: cccl.build_for_ccs(
                _bindings.DeviceHistogramBuildResult,
                num_channels,
                num_active_channels,
                self.d_samples_cccl,
                num_levels,
                self.d_histogram_cccl,
                self.h_lower_level_cccl.type,
                self.num_rows,
                row_stride_samples,
                is_evenly_segmented,
                compute_capability=compute_capability,
            ),
        )

    def __call__(
        self,
        *,
        temp_storage,
        d_samples: DeviceArrayLike | IteratorT,
        d_histogram: DeviceArrayLike,
        h_num_output_levels: np.ndarray,
        h_lower_level: np.ndarray,
        h_upper_level: np.ndarray,
        num_samples: int,
        stream=None,
    ):
        # Select (and lazily load) the build result for the current device.
        loaded_build_result = cccl.resolve_build_result(
            self.build_results, self._bound_build_result
        )

        # Reading or converting an argument can run a nested histogram that shares
        # this wrapper, so do that for every argument before binding any launch
        # state.
        stream_handle = validate_and_get_stream(stream)

        if temp_storage is None:
            temp_storage_bytes = 0
            d_temp_storage = 0
        else:
            temp_storage_bytes = int(temp_storage.nbytes)
            # Note: this is slightly slower, but supports all ndarray-like objects as long as they support CAI
            # TODO: switch to use gpumemoryview once it's ready
            d_temp_storage = int(get_data_pointer(temp_storage))

        d_samples_state = get_cccl_iterator_state(self.d_samples_cccl, d_samples)
        d_histogram_state = get_cccl_iterator_state(self.d_histogram_cccl, d_histogram)
        h_num_output_levels_state = to_cccl_value_state(h_num_output_levels)
        h_lower_level_state = to_cccl_value_state(h_lower_level)
        h_upper_level_state = to_cccl_value_state(h_upper_level)
        num_samples = int(num_samples)

        bind_cccl_iterator_state(self.d_samples_cccl, d_samples_state)
        bind_cccl_iterator_state(self.d_histogram_cccl, d_histogram_state)
        self.h_num_output_levels_cccl.state = h_num_output_levels_state
        self.h_lower_level_cccl.state = h_lower_level_state
        self.h_upper_level_cccl.state = h_upper_level_state

        temp_storage_bytes = loaded_build_result.compute_even(
            d_temp_storage,
            temp_storage_bytes,
            self.d_samples_cccl,
            self.d_histogram_cccl,
            self.h_num_output_levels_cccl,
            self.h_lower_level_cccl,
            self.h_upper_level_cccl,
            num_samples,
            self.num_rows,
            num_samples,
            stream_handle,
        )

        return temp_storage_bytes


@cache_with_registered_key_functions
def _make_histogram_even_impl(
    d_samples: DeviceArrayLike | IteratorT,
    d_histogram: DeviceArrayLike,
    level_dtype,
    uses_64bit_offset: bool,
    uses_privatized_smem: bool,
    compute_capability=None,
):
    """Internal cached implementation of make_histogram_even.

    The uses_64bit_offset and uses_privatized_smem parameters ensure
    kernels compiled for different offset and bin count regimes aren't reused.
    The exact level and sample counts are runtime values and stay out of the
    key.
    """
    # v1 only needs num_output_levels to select privatized_smem_bins, so use a
    # representative value for the requested bin count regime. The actual
    # level count is passed at launch.
    if uses_privatized_smem:
        num_output_levels_val = 2
    else:
        num_output_levels_val = _MAX_PRIVATIZED_SMEM_BINS + 2
    h_num_output_levels = np.array([num_output_levels_val], dtype=np.int32)

    # Bounds are runtime values. These placeholders only provide storage for
    # cccl_value_t wrappers; build receives only the level type.
    h_lower_level = np.zeros(1, dtype=level_dtype)
    h_upper_level = np.ones(1, dtype=level_dtype)

    # v1 only needs num_samples to select the generated offset type, so use a
    # representative value for the requested offset-width regime.
    if uses_64bit_offset:
        sample_size = cccl.get_value_type(d_samples).size
        int_max = np.iinfo(np.int32).max
        # Smallest representative sample count that still selects long long
        # offsets in v1's build-time offset type check.
        build_num_samples = math.ceil(int_max / sample_size)
    else:
        build_num_samples = 1

    return _Histogram(
        d_samples,
        d_histogram,
        h_num_output_levels,
        h_lower_level,
        h_upper_level,
        build_num_samples,
        compute_capability=compute_capability,
    )


def make_histogram_even(
    *,
    d_samples: DeviceArrayLike | IteratorT,
    d_histogram: DeviceArrayLike,
    h_num_output_levels: np.ndarray,
    h_lower_level: np.ndarray,
    h_upper_level: np.ndarray,
    num_samples: int,
    compute_capability=None,
):
    """Implements a device-wide histogram that places ``d_samples`` into evenly-spaced bins.

    Example:
        Below, ``make_histogram_even`` is used to create a histogram object that can be reused.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/histogram/histogram_object.py
          :language: python
          :start-after: # example-begin

    Args:
        d_samples: Device array or iterator containing the input samples to be histogrammed
        d_histogram: Device array to store the histogram
        h_num_output_levels: Host array containing the number of output levels
        h_lower_level: Host array containing the lower level
        h_upper_level: Host array containing the upper level
        num_samples: Number of samples to be histogrammed
        compute_capability: Compute capability, or list of capabilities, to
            build for ahead of time. Accepts a packed int (e.g. ``90``), a
            ``(major, minor)`` pair, a string (e.g. ``"9.0"``), or a list
            thereof. When ``None`` (the default), the current device's
            architecture is used.

    Returns:
        A callable object that can be used to perform the histogram
    """
    # The cache key does not include the array layout, so a cache hit would skip
    # the contiguity check made at build time.
    for array in (d_samples, d_histogram):
        if is_device_array(array) and not is_contiguous(cast(DeviceArrayLike, array)):
            raise ValueError("Non-contiguous arrays are not supported.")

    # Extract compile-relevant cache inputs from arrays.
    num_output_levels_val = int(h_num_output_levels[0])
    if h_lower_level.dtype != h_upper_level.dtype:
        raise TypeError(
            "h_lower_level and h_upper_level must have the same dtype; "
            f"got {h_lower_level.dtype} and {h_upper_level.dtype}"
        )
    level_dtype = h_lower_level.dtype

    sample_value_type = cccl.get_value_type(d_samples)

    if _bindings.TypeEnum.BFLOAT16 in (
        sample_value_type.info.typenum,
        types.from_numpy_dtype(level_dtype).info.typenum,
    ):
        raise NotImplementedError(
            "histogram_even is disabled for bfloat16 samples and levels: a "
            "known CUB bug produces incorrect bins for bfloat16; "
            "see https://github.com/NVIDIA/cccl/issues/10940"
        )

    if USING_V2:
        # v2 (c/parallel.v2/src/histogram.cu) always compiles 64-bit offsets
        # and takes the level count and row sizing at launch, so one build
        # serves every level count and sample count. The flags are fixed
        # placeholders.
        uses_64bit_offset = False
        uses_privatized_smem = True
    else:
        # Mirrors v1 c/parallel/src/histogram.cu offset_cpp selection:
        # (num_rows * row_stride_samples * sample_size) < INT_MAX selects int,
        # otherwise long long. cuda.compute currently builds one-row
        # histograms, so row_stride_samples is num_samples.
        sample_size = sample_value_type.size
        int_max = np.iinfo(np.int32).max
        uses_64bit_offset = num_samples * sample_size >= int_max

        # Mirrors CUB's even-histogram dispatch:
        # detail::histogram::max_privatized_smem_bins is 256, and
        # dispatch_histogram.cuh uses PRIVATIZED_SMEM_BINS=256 for <=256 bins
        # and 0 for >256 bins. This is the only build-time use v1 makes of
        # the level count.
        num_bins = num_output_levels_val - 1
        uses_privatized_smem = num_bins <= _MAX_PRIVATIZED_SMEM_BINS

    return _make_histogram_even_impl(
        d_samples,
        d_histogram,
        level_dtype,
        uses_64bit_offset,
        uses_privatized_smem,
        compute_capability=compute_capability,
    )


def histogram_even(
    *,
    d_samples: DeviceArrayLike | IteratorT,
    d_histogram: DeviceArrayLike,
    num_output_levels: int,
    lower_level: Union[np.floating, np.integer],
    upper_level: Union[np.floating, np.integer],
    num_samples: int,
    stream=None,
):
    """
    Performs device-wide histogram computation with evenly-spaced bins.

    This function automatically handles temporary storage allocation and execution.

    Example:
        Below, ``histogram_even`` is used to compute a histogram with evenly-spaced bins.

        .. literalinclude:: ../../python/cuda_cccl/tests/compute/examples/histogram/histogram_even_basic.py
            :language: python
            :start-after: # example-begin
            :caption: Basic histogram example.

    Args:
        d_samples: Device array or iterator containing the input sequence of data samples
        d_histogram: Device array to store the computed histogram
        num_output_levels: Number of histogram bin levels (num_bins = num_output_levels - 1)
        lower_level: Lower sample value bound (inclusive)
        upper_level: Upper sample value bound (exclusive)
        num_samples: Number of input samples
        stream: CUDA stream for the operation (optional)
    """
    # Histogram can accept multiple channels, with one value per channel for
    # each of these parameters. The API only supports one channel for now but we
    # pass arrays to make_histogram_even to support multiple channels in the
    # future.
    h_num_output_levels = np.array([num_output_levels], dtype=np.int32)
    h_lower_level = np.array([lower_level], dtype=type(lower_level))
    h_upper_level = np.array([upper_level], dtype=type(upper_level))

    histogram = make_histogram_even(
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
    )
    temp_storage_bytes = histogram(
        temp_storage=None,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
        stream=stream,
    )
    temp_storage = TempStorageBuffer(temp_storage_bytes, stream)
    histogram(
        temp_storage=temp_storage,
        d_samples=d_samples,
        d_histogram=d_histogram,
        h_num_output_levels=h_num_output_levels,
        h_lower_level=h_lower_level,
        h_upper_level=h_upper_level,
        num_samples=num_samples,
        stream=stream,
    )
