# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Describe CUB's fresh and cumulative block histograms.

Both specializations use a one-dimensional block and mutable per-thread
copies of the samples for CUB's sort algorithm. The fresh histogram adapter
counts into private shared bins, waits for all updates, and distributes
bins round-robin across the threads. Composite adds directly to the shared
bins supplied by the caller and needs only CUB's scratch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .._algorithm import Algorithm, TypeDefinition
from .._types import (
    INT32,
    Array,
    Dependency,
    TemplateParameter,
    TempStorageParameter,
)
from ._common import normalize_block_dim, normalize_positive_int

HISTOGRAM_SAMPLE_DTYPES = frozenset(
    {"uint8", "int32", "uint32", "int64", "uint64"}
)
HISTOGRAM_COUNTER_DTYPES = frozenset({"int32", "uint32", "int64", "uint64"})


def validate_histogram_dtype(dtype: Any, *, counter: bool = False) -> Any:
    """Check sample or counter dtypes without importing a compiler.

    Compare names without case distinctions so NumPy and CuTe spellings share
    the same supported set. Python int maps to the core int32 descriptor;
    other accepted selectors remain unchanged for specialization. Samples
    and counters have separate allowed sets: a uint8 sample is a bin index,
    but counters need at least 32 bits for the bounded block sample count.
    """

    if dtype is int:
        dtype = INT32
    name = getattr(dtype, "name", getattr(dtype, "__name__", dtype))
    if isinstance(name, str):
        name = name.lower()
    allowed = HISTOGRAM_COUNTER_DTYPES if counter else HISTOGRAM_SAMPLE_DTYPES
    if name not in allowed:
        parameter = "counter_dtype" if counter else "samples"
        raise TypeError(
            f"histogram {parameter} dtype must be one of {sorted(allowed)}"
        )
    return dtype


def normalize_histogram_algorithm(algorithm: Any) -> str:
    """Accept the CUB counting strategy by its exact public name."""

    if not isinstance(algorithm, str) or algorithm not in {"atomic", "sort"}:
        raise ValueError("histogram algorithm must be 'atomic' or 'sort'")
    return algorithm


def validate_histogram_ignore_oob(ignore_oob: Any) -> bool:
    """Require a compile-time Python bool for out-of-bounds sample skipping."""

    if not isinstance(ignore_oob, bool):
        raise TypeError("histogram ignore_oob must be a bool")
    return ignore_oob


BLOCK_HISTOGRAM_COMPOSITE_TYPE = TypeDefinition(
    name="BlockHistogramCompositeCoop",
    code=r"""
namespace cub {
template <typename SampleT, int BlockDimX, int ItemsPerThread, int Bins,
          BlockHistogramAlgorithm Algorithm>
class BlockHistogramCompositeCoop
{
  static constexpr int tile_size = BlockDimX * ItemsPerThread;
  using radix_sort_t = BlockRadixSort<SampleT, BlockDimX, ItemsPerThread>;
  using discontinuity_t = BlockDiscontinuity<SampleT, BlockDimX>;

  struct empty_storage_t
  {};

  union sort_storage_t
  {
    typename radix_sort_t::TempStorage sort;
    struct
    {
      typename discontinuity_t::TempStorage flag;
      unsigned int run_begin[Bins];
      unsigned int run_end[Bins];
    } discontinuities;
  };

  _CCCL_DEVICE_API _CCCL_FORCEINLINE static bool valid_bin(SampleT sample)
  {
    if constexpr (::cuda::std::is_signed_v<SampleT>)
    {
      if (sample < SampleT{0})
      {
        return false;
      }
    }
    using unsigned_sample_t = ::cuda::std::make_unsigned_t<SampleT>;
    return static_cast<unsigned long long>(static_cast<unsigned_sample_t>(sample))
         < static_cast<unsigned long long>(Bins);
  }

  struct discontinuity_op
  {
    sort_storage_t& storage;

    _CCCL_DEVICE_API _CCCL_FORCEINLINE bool operator()(
        const SampleT& a, const SampleT& b, int b_index) const
    {
      if (a != b)
      {
        if (valid_bin(b))
        {
          storage.discontinuities.run_begin[static_cast<int>(b)] =
              static_cast<unsigned int>(b_index);
        }
        if (valid_bin(a))
        {
          storage.discontinuities.run_end[static_cast<int>(a)] =
              static_cast<unsigned int>(b_index);
        }
        return true;
      }
      return false;
    }
  };

public:
  using TempStorage = ::cuda::std::conditional_t<
      Algorithm == BLOCK_HISTO_SORT, sort_storage_t, empty_storage_t>;

private:
  TempStorage& storage;

public:
  _CCCL_DEVICE_API _CCCL_FORCEINLINE explicit BlockHistogramCompositeCoop(
      TempStorage& temp_storage)
      : storage(temp_storage) {}

  template <typename CounterT>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void InitHistogram(CounterT histogram[Bins])
  {
    const int linear_tid = static_cast<int>(threadIdx.x);
    int histo_offset = 0;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (; histo_offset + BlockDimX <= Bins; histo_offset += BlockDimX)
    {
      histogram[histo_offset + linear_tid] = CounterT{0};
    }
    if ((Bins % BlockDimX != 0) && (histo_offset + linear_tid < Bins))
    {
      histogram[histo_offset + linear_tid] = CounterT{0};
    }
  }

  template <typename CounterT>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Composite(
      SampleT (&samples)[ItemsPerThread], CounterT histogram[Bins])
  {
    if constexpr (Algorithm == BLOCK_HISTO_ATOMIC)
    {
      using atomic_counter_t = ::cuda::std::conditional_t<
          sizeof(CounterT) == 8, unsigned long long, unsigned int>;
      auto* const atomic_histogram = reinterpret_cast<atomic_counter_t*>(histogram);
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        if (valid_bin(samples[i]))
        {
#if !defined(__clang__)
          atomicAdd_block(atomic_histogram + static_cast<int>(samples[i]), 1);
#else
          ::atomicAdd(atomic_histogram + static_cast<int>(samples[i]), 1);
#endif
        }
      }
    }
    else
    {
      SampleT items[ItemsPerThread];
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        items[i] = samples[i];
      }
      const int linear_tid = static_cast<int>(threadIdx.x);
      radix_sort_t(storage.sort).Sort(items);
      __syncthreads();

      int histo_offset = 0;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (; histo_offset + BlockDimX <= Bins; histo_offset += BlockDimX)
      {
        storage.discontinuities.run_begin[histo_offset + linear_tid] =
            static_cast<unsigned int>(tile_size);
        storage.discontinuities.run_end[histo_offset + linear_tid] =
            static_cast<unsigned int>(tile_size);
      }
      if ((Bins % BlockDimX != 0) && (histo_offset + linear_tid < Bins))
      {
        storage.discontinuities.run_begin[histo_offset + linear_tid] =
            static_cast<unsigned int>(tile_size);
        storage.discontinuities.run_end[histo_offset + linear_tid] =
            static_cast<unsigned int>(tile_size);
      }
      __syncthreads();

      int flags[ItemsPerThread];
      discontinuity_t(storage.discontinuities.flag).FlagHeads(
          flags, items, discontinuity_op{storage});
      if (linear_tid == 0 && valid_bin(items[0]))
      {
        storage.discontinuities.run_begin[static_cast<int>(items[0])] = 0u;
      }
      __syncthreads();

      histo_offset = 0;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (; histo_offset + BlockDimX <= Bins; histo_offset += BlockDimX)
      {
        const int bin = histo_offset + linear_tid;
        const CounterT count = static_cast<CounterT>(
            storage.discontinuities.run_end[bin]
            - storage.discontinuities.run_begin[bin]);
        histogram[bin] += count;
      }
      if ((Bins % BlockDimX != 0) && (histo_offset + linear_tid < Bins))
      {
        const int bin = histo_offset + linear_tid;
        const CounterT count = static_cast<CounterT>(
            storage.discontinuities.run_end[bin]
            - storage.discontinuities.run_begin[bin]);
        histogram[bin] += count;
      }
    }
  }

  template <typename CounterT>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Histogram(
      SampleT (&samples)[ItemsPerThread], CounterT histogram[Bins])
  {
    InitHistogram(histogram);
    __syncthreads();
    Composite(samples, histogram);
  }
};
} // namespace cub
""".strip(),  # noqa: E501 - Embedded C++ source.
)


BLOCK_HISTOGRAM_TYPE = TypeDefinition(
    name="BlockHistogramCoop",
    code=r"""
namespace cub {
template <typename SampleT, int BlockDimX, int ItemsPerThread, int Bins,
          BlockHistogramAlgorithm Algorithm>
class BlockHistogramCompositeCoop;

template <typename SampleT, int BlockDimX, int ItemsPerThread, int Bins,
          int BinsPerThread, typename CounterT, BlockHistogramAlgorithm Algorithm,
          bool IgnoreOob = false>
class BlockHistogramCoop
{
  using histogram_t = ::cuda::std::conditional_t<
      IgnoreOob,
      BlockHistogramCompositeCoop<SampleT, BlockDimX, ItemsPerThread, Bins, Algorithm>,
      BlockHistogram<SampleT, BlockDimX, ItemsPerThread, Bins, Algorithm>>;
  // CUDA's block atomicAdd supports unsigned 64-bit counters. A fresh
  // histogram contains at most BlockDimX * ItemsPerThread samples, which
  // the planner bounds by INT_MAX, so conversion to any exposed counter
  // type is exact.
  using internal_counter_t = ::cuda::std::conditional_t<sizeof(CounterT) == 8,
                                                      unsigned long long, unsigned int>;
public:
  struct TempStorage
  {
    typename histogram_t::TempStorage scratch;
    internal_counter_t counters[Bins];
  };
private:
  TempStorage& storage;
public:
  _CCCL_DEVICE_API _CCCL_FORCEINLINE explicit BlockHistogramCoop(TempStorage& temp_storage)
      : storage(temp_storage) {}

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Histogram(
      SampleT (&samples)[ItemsPerThread], CounterT (&counts)[BinsPerThread])
  {
    SampleT items[ItemsPerThread];
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      items[i] = samples[i];
    }
    histogram_t(storage.scratch).Histogram(items, storage.counters);
    __syncthreads();
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < BinsPerThread; ++i)
    {
      const int bin = static_cast<int>(threadIdx.x) + i * BlockDimX;
      counts[i] = bin < Bins ? static_cast<CounterT>(storage.counters[bin]) : CounterT{0};
    }
  }
};
} // namespace cub
""".strip(),  # noqa: E501 - Embedded C++ source.
)


@dataclass(frozen=True)
class BlockHistogramSpecialization:
    """Pair a CUB compilation description with input and output geometry.

    Input items_per_thread and output bins_per_thread are independent, so the
    result need not have the samples' shape. Current planners use only
    ``specialization``; the shared result contract carries the counter extent.
    """

    specialization: Algorithm
    block_dim: tuple[int, int, int]
    items_per_thread: int
    bins: int
    bins_per_thread: int


def _normalize_histogram_geometry(block_dim, items_per_thread, bins):
    block_dim = normalize_block_dim(block_dim)
    if block_dim[1:] != (1, 1):
        raise ValueError("histogram supports only one-dimensional blocks")
    items_per_thread = normalize_positive_int(
        "items_per_thread", items_per_thread
    )
    bins = normalize_positive_int("bins", bins)
    return block_dim, items_per_thread, bins


def make_block_histogram_specialization(
    *,
    sample_dtype: Any,
    block_dim: tuple[int, int, int],
    items_per_thread: int,
    bins: int,
    bins_per_thread: int = 1,
    counter_dtype: Any = INT32,
    algorithm: str = "atomic",
    ignore_oob: bool = False,
) -> BlockHistogramSpecialization:
    """Validate histogram geometry and describe the specialized CUB adapter.

    Require a one-dimensional block and enough output slots to cover every
    bin. The samples per block (block size times items_per_thread) and output
    slots per block (block size times bins_per_thread) must fit a signed
    32-bit integer. Also validate both dtypes, the algorithm name, and the
    out-of-bounds filtering flag. The input size bounds fresh bin counts, so
    the wrapper can safely convert its unsigned internal counters to any
    exposed counter dtype.

    The Algorithm takes sample and counter arrays with independent dtypes and
    extents. Its shared storage contains both CUB scratch and intermediate bin
    counters. The wrapper copies bins into striped per-thread output and
    writes zero into output slots beyond the bin count.
    """

    block_dim, items_per_thread, bins = _normalize_histogram_geometry(
        block_dim, items_per_thread, bins
    )
    bins_per_thread = normalize_positive_int("bins_per_thread", bins_per_thread)
    if bins > block_dim[0] * bins_per_thread:
        raise ValueError(
            "histogram bins_per_thread must provide capacity for every bin"
        )
    if (
        max(
            bins,
            block_dim[0] * bins_per_thread,
            block_dim[0] * items_per_thread,
        )
        > (1 << 31) - 1
    ):
        raise ValueError(
            "histogram tile and output sizes must fit a signed 32-bit integer"
        )
    sample_dtype = validate_histogram_dtype(sample_dtype)
    counter_dtype = validate_histogram_dtype(counter_dtype, counter=True)
    algorithm = normalize_histogram_algorithm(algorithm)
    ignore_oob = validate_histogram_ignore_oob(ignore_oob)
    includes = (
        (
            "cub/block/block_discontinuity.cuh",
            "cub/block/block_histogram.cuh",
            "cub/block/block_radix_sort.cuh",
            "cuda/std/__type_traits/conditional.h",
            "cuda/std/type_traits",
        )
        if ignore_oob
        else (
            "cub/block/block_histogram.cuh",
            "cuda/std/__type_traits/conditional.h",
            "cuda/std/type_traits",
        )
    )
    specialization = Algorithm(
        struct_name="BlockHistogramCoop",
        method_name="Histogram",
        c_name="block_histogram",
        includes=includes,
        template_parameters=tuple(
            TemplateParameter(name)
            for name in (
                "SampleT",
                "BLOCK_DIM_X",
                "ITEMS_PER_THREAD",
                "BINS",
                "BINS_PER_THREAD",
                "CounterT",
                "ALGORITHM",
                "IGNORE_OOB",
            )
        ),
        parameters=(
            (
                TempStorageParameter(),
                Array(
                    Dependency("SampleT"),
                    Dependency("ITEMS_PER_THREAD"),
                    name="samples",
                ),
                Array(
                    Dependency("CounterT"),
                    Dependency("BINS_PER_THREAD"),
                    name="counts",
                    is_output=True,
                    is_return=False,
                ),
            ),
        ),
        type_definitions=(
            BLOCK_HISTOGRAM_COMPOSITE_TYPE,
            BLOCK_HISTOGRAM_TYPE,
        )
        if ignore_oob
        else (BLOCK_HISTOGRAM_TYPE,),
        template_arguments={
            "SampleT": sample_dtype,
            "BLOCK_DIM_X": block_dim[0],
            "ITEMS_PER_THREAD": items_per_thread,
            "BINS": bins,
            "BINS_PER_THREAD": bins_per_thread,
            "CounterT": counter_dtype,
            "ALGORITHM": "::cub::BLOCK_HISTO_ATOMIC"
            if algorithm == "atomic"
            else "::cub::BLOCK_HISTO_SORT",
            "IGNORE_OOB": "true" if ignore_oob else "false",
        },
        metadata={
            "scope": "block",
            "primitive": "histogram",
            "algorithm": algorithm,
            "ignore_oob": ignore_oob,
        },
    )
    return BlockHistogramSpecialization(
        specialization, block_dim, items_per_thread, bins, bins_per_thread
    )


def make_block_histogram_composite_specialization(
    *,
    sample_dtype,
    block_dim,
    items_per_thread,
    bins,
    counter_dtype,
    algorithm,
    ignore_oob: bool = False,
) -> Algorithm:
    """Describe a CUB Composite into caller-owned, contiguous shared bins."""
    block_dim, items_per_thread, bins = _normalize_histogram_geometry(
        block_dim, items_per_thread, bins
    )
    if max(bins, block_dim[0] * items_per_thread) > (1 << 31) - 1:
        raise ValueError(
            "histogram tile and bin count must fit a signed 32-bit integer"
        )
    sample_dtype = validate_histogram_dtype(sample_dtype)
    counter_dtype = validate_histogram_dtype(counter_dtype, counter=True)
    algorithm = normalize_histogram_algorithm(algorithm)
    ignore_oob = validate_histogram_ignore_oob(ignore_oob)
    if algorithm == "sort" and block_dim[0] * items_per_thread > 65535:
        raise ValueError(
            "histogram sort supports at most 65535 samples per block"
        )
    arguments = {
        "SampleT": sample_dtype,
        "BLOCK_DIM_X": block_dim[0],
        "ITEMS_PER_THREAD": items_per_thread,
        "BINS": bins,
        "ALGORITHM": "::cub::BLOCK_HISTO_ATOMIC"
        if algorithm == "atomic"
        else "::cub::BLOCK_HISTO_SORT",
    }
    includes = (
        (
            "cub/block/block_discontinuity.cuh",
            "cub/block/block_histogram.cuh",
            "cub/block/block_radix_sort.cuh",
            "cuda/std/__type_traits/conditional.h",
            "cuda/std/type_traits",
        )
        if ignore_oob
        else ("cub/block/block_histogram.cuh",)
    )
    return Algorithm(
        struct_name="BlockHistogramCompositeCoop"
        if ignore_oob
        else "BlockHistogram",
        method_name="Composite",
        c_name="block_histogram_composite",
        includes=includes,
        template_parameters=tuple(
            TemplateParameter(name) for name in arguments
        ),
        parameters=(
            (
                TempStorageParameter(),
                Array(
                    Dependency("SampleT"),
                    Dependency("ITEMS_PER_THREAD"),
                    name="samples",
                ),
                Array(
                    counter_dtype,
                    Dependency("BINS"),
                    name="counters",
                    is_inout=True,
                    is_return=False,
                ),
            ),
        ),
        type_definitions=(BLOCK_HISTOGRAM_COMPOSITE_TYPE,)
        if ignore_oob
        else (),
        template_arguments=arguments,
        metadata={
            "scope": "block",
            "primitive": "histogram_composite",
            "algorithm": algorithm,
            "ignore_oob": ignore_oob,
        },
    )
