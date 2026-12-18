# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Describe checked window and whole-stream CUB run-length decoding.

The C++ driver first scans run lengths into offsets. Along with each prefix,
it tracks invalid lengths, overflow, and active positive-length run positions.
When a zero-length run precedes a positive run, it compacts positive runs ahead
of trailing zero padding before building CUB's decoder. Window calls prepare
that table for one returned tile; bulk calls prepare it once and keep it for
all windows.

The scan, optional compaction table, and decoder share a scratch union, with
barriers between their lifetimes. Bulk decoding checks destination capacities
before writing and masks its final window. This module describes that driver
and its wrapper arguments; compilation and GPU execution belong to the
provider.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

from .._algorithm import Algorithm, TypeDefinition
from .._bindings import ArgumentBinding, BindingKind
from .._types import (
    INT64,
    UINT32,
    UINT64,
    Array,
    CxxFunction,
    Dependency,
    Pointer,
    Reference,
    TemplateParameter,
    TempStorageParameter,
    Value,
)
from ._common import normalize_block_dim, normalize_positive_int

# The scan combines counts with validation and compaction metadata. Saturating
# at one past the allowed total keeps the scan arithmetic safe while preserving
# an overflow signal. active counts positive-length runs, and interior_zero
# detects when positive runs follow zero-length runs and must be compacted
# before CUB decoding. Reserve enough wide-integer range for one decode window
# beyond a valid total.
BLOCK_RUN_LENGTH_DECODE_DRIVER = TypeDefinition(
    name="BlockRunLengthDecodeCoop",
    code=r"""
namespace cub {
template <typename ItemT, typename LengthT, typename OffsetT, typename ControlT,
          int BlockThreads, int RunsPerThread, int DecodedItemsPerThread>
class BlockRunLengthDecodeCoop
{
  using wide_t = unsigned long long;
  static constexpr unsigned int block_runs = static_cast<unsigned int>(BlockThreads) * RunsPerThread;
  static constexpr wide_t window_size = wide_t{BlockThreads} * DecodedItemsPerThread;
  static constexpr wide_t wide_limit = ::cuda::std::numeric_limits<wide_t>::max() - window_size;
  static constexpr wide_t output_limit = ::cuda::std::numeric_limits<OffsetT>::max();
  static constexpr wide_t max_total = output_limit < wide_limit ? output_limit : wide_limit;
  static constexpr wide_t overflow = max_total + 1;

  struct run_state
  {
    wide_t count;
    unsigned int active;
    bool has_zero;
    bool interior_zero;
    bool invalid;
  };

  struct append_runs
  {
    _CCCL_DEVICE_API _CCCL_FORCEINLINE run_state operator()(const run_state& a, const run_state& b) const
    {
      const wide_t count = b.count > overflow - a.count ? overflow : a.count + b.count;
      return {count, a.active + b.active, a.has_zero || b.has_zero,
              a.interior_zero || b.interior_zero || (a.has_zero && b.active != 0u),
              a.invalid || b.invalid};
    }
  };

  struct compact_table
  {
    ItemT values[block_runs];
    wide_t offsets[block_runs];
  };

  struct alignas(compact_table) raw_compact_table
  {
    unsigned char bytes[sizeof(compact_table)];
  };

  using scan_t = ::cub::BlockScan<run_state, BlockThreads>;
  using decoder_t = ::cub::BlockRunLengthDecode<ItemT, BlockThreads, RunsPerThread,
                                               DecodedItemsPerThread, wide_t>;

public:
  union TempStorage
  {
    typename scan_t::TempStorage scan;
    raw_compact_table compact;
    typename decoder_t::TempStorage decode;
  };

private:
  TempStorage& storage;

  template <typename T>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE static bool negative(T value)
  {
    if constexpr (::cuda::std::is_signed_v<T>)
    {
      return value < 0;
    }
    return false;
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE run_state scan_lengths(
      LengthT (&lengths)[RunsPerThread], run_state (&prefix)[RunsPerThread])
  {
    run_state input[RunsPerThread];
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < RunsPerThread; ++i)
    {
      const bool is_negative = negative(lengths[i]);
      const wide_t count = is_negative ? wide_t{0} : static_cast<wide_t>(lengths[i]);
      const bool is_invalid = is_negative || count > max_total;
      input[i] = {count > max_total ? overflow : count,
                  (!is_negative && count != 0) ? 1u : 0u,
                  !is_negative && count == 0,
                  false,
                  is_invalid};
    }
    run_state total;
    scan_t(storage.scan).ExclusiveScan(
        input, prefix, run_state{0, 0u, false, false, false}, append_runs{}, total);
    if (total.invalid || total.count > max_total)
    {
      asm volatile("trap;");
    }
    // The scan and prepared decoder occupy the same allocation, successively.
    __syncthreads();
    return total;
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void prepare_runs(
      ItemT (&values)[RunsPerThread],
      LengthT (&lengths)[RunsPerThread],
      const run_state (&prefix)[RunsPerThread],
      const run_state& total,
      ItemT (&prepared_values)[RunsPerThread],
      wide_t (&offsets)[RunsPerThread])
  {
    if (!total.interior_zero)
    {
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < RunsPerThread; ++i)
      {
        prepared_values[i] = values[i];
        offsets[i] = prefix[i].count;
      }
      return;
    }
    auto& table = *reinterpret_cast<compact_table*>(storage.compact.bytes);
    const unsigned int thread_base = static_cast<unsigned int>(threadIdx.x) * RunsPerThread;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < RunsPerThread; ++i)
    {
      if (lengths[i] != 0)
      {
        const unsigned int dst = prefix[i].active;
        table.values[dst] = values[i];
        table.offsets[dst] = prefix[i].count;
      }
      const unsigned int slot = thread_base + static_cast<unsigned int>(i);
      if (slot >= total.active)
      {
        table.values[slot] = ItemT{};
        table.offsets[slot] = total.count;
      }
    }
    __syncthreads();
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < RunsPerThread; ++i)
    {
      const unsigned int slot = thread_base + static_cast<unsigned int>(i);
      prepared_values[i] = table.values[slot];
      offsets[i] = table.offsets[slot];
    }
    __syncthreads();
  }

  template <bool WriteOffsets>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void into(
      ItemT (&values)[RunsPerThread], LengthT (&lengths)[RunsPerThread],
      ItemT* destination, long long capacity, ControlT destination_offset,
      OffsetT& result, OffsetT* relative_offsets, long long relative_capacity)
  {
    if (negative(destination_offset) || capacity < 0)
    {
      asm volatile("trap;");
    }
    const wide_t start = static_cast<wide_t>(destination_offset);
    run_state prefix[RunsPerThread];
    const run_state total_state = scan_lengths(lengths, prefix);
    const wide_t total = total_state.count;
    // Validate both buffers before the first output write, without overflowing start + total.
    if (start > static_cast<wide_t>(capacity) || total > static_cast<wide_t>(capacity) - start)
    {
      asm volatile("trap;");
    }
    if constexpr (WriteOffsets)
    {
      if (relative_capacity < 0 || start > static_cast<wide_t>(relative_capacity)
          || total > static_cast<wide_t>(relative_capacity) - start)
      {
        asm volatile("trap;");
      }
    }
    result = static_cast<OffsetT>(total);
    if (total == 0)
    {
      return;
    }
    ItemT prepared_values[RunsPerThread];
    wide_t offsets[RunsPerThread];
    prepare_runs(values, lengths, prefix, total_state, prepared_values, offsets);
    decoder_t decoder(storage.decode, prepared_values, offsets);
    // Prepared tables stay live through the loop; no other collective aliases them.
    for (wide_t base = 0; base < total; base += window_size)
    {
      ItemT decoded[DecodedItemsPerThread];
      wide_t relative[DecodedItemsPerThread];
      decoder.RunLengthDecode(decoded, relative, base);
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < DecodedItemsPerThread; ++i)
      {
        const wide_t index = wide_t{threadIdx.x} * DecodedItemsPerThread + i;
        if (index < total - base)
        {
          destination[start + base + index] = decoded[i];
          if constexpr (WriteOffsets)
          {
            relative_offsets[start + base + index] = static_cast<OffsetT>(relative[i]);
          }
        }
      }
    }
  }

public:
  _CCCL_DEVICE_API _CCCL_FORCEINLINE explicit BlockRunLengthDecodeCoop(TempStorage& value) : storage(value) {}

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Window(
      ItemT (&values)[RunsPerThread], LengthT (&lengths)[RunsPerThread],
      ItemT (&decoded)[DecodedItemsPerThread], OffsetT (&result)[1],
      OffsetT (&relative)[DecodedItemsPerThread], ControlT window_offset)
  {
    if (negative(window_offset))
    {
      asm volatile("trap;");
    }
    const wide_t start = static_cast<wide_t>(window_offset);
    run_state prefix[RunsPerThread];
    const run_state total_state = scan_lengths(lengths, prefix);
    const wide_t total = total_state.count;
    result[0] = static_cast<OffsetT>(total);
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < DecodedItemsPerThread; ++i)
    {
      decoded[i] = ItemT{};
      relative[i] = ::cuda::std::numeric_limits<OffsetT>::max();
    }
    // CUB never sees an empty or out-of-range window, nor overflowing tail arithmetic.
    if (start >= total)
    {
      return;
    }
    ItemT prepared_values[RunsPerThread];
    wide_t offsets[RunsPerThread];
    prepare_runs(values, lengths, prefix, total_state, prepared_values, offsets);
    decoder_t decoder(storage.decode, prepared_values, offsets);
    wide_t wide_relative[DecodedItemsPerThread];
    decoder.RunLengthDecode(decoded, wide_relative, start);
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < DecodedItemsPerThread; ++i)
    {
      const wide_t index = wide_t{threadIdx.x} * DecodedItemsPerThread + i;
      if (index < total - start)
      {
        relative[i] = static_cast<OffsetT>(wide_relative[i]);
      }
      else
      {
        decoded[i] = ItemT{};
      }
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Into(
      ItemT (&values)[RunsPerThread], LengthT (&lengths)[RunsPerThread],
      ItemT* destination, long long capacity, ControlT destination_offset,
      OffsetT& result)
  {
    into<false>(values, lengths, destination, capacity, destination_offset, result, nullptr, 0);
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void IntoWithOffsets(
      ItemT (&values)[RunsPerThread], LengthT (&lengths)[RunsPerThread],
      ItemT* destination, long long capacity,
      OffsetT* relative_offsets, long long relative_capacity,
      ControlT destination_offset, OffsetT& result)
  {
    into<true>(values, lengths, destination, capacity, destination_offset, result,
               relative_offsets, relative_capacity);
  }
};
} // namespace cub
""".strip(),  # noqa: E501 - Embedded C++ source.
)


@dataclass(frozen=True)
class BlockRunLengthDecodeSpecialization:
    """Pair the decoder Algorithm with its independent input and window extents.

    runs_per_thread counts compressed runs. decoded_items_per_thread counts
    expanded values produced by one window, so it need not match the input
    extent. The normalized block shape and both extents are kept with the
    Algorithm for callers that inspect the description.
    """

    specialization: Algorithm
    block_dim: tuple[int, int, int]
    runs_per_thread: int
    decoded_items_per_thread: int


_DEFAULT_OFFSET = ArgumentBinding.static(0)


def make_block_run_length_decode_specialization(
    *,
    item_dtype: Any,
    run_length_dtype: Any,
    block_dim: tuple[int, int, int],
    runs_per_thread: int,
    decoded_items_per_thread: int,
    decoded_offset_dtype: Any = UINT32,
    control_dtype: Any = UINT64,
    offset: ArgumentBinding = _DEFAULT_OFFSET,
    bulk: bool = False,
    relative_offsets: bool = False,
) -> BlockRunLengthDecodeSpecialization:
    """Describe a checked decode window or a whole-stream destination write.

    Validate one-dimensional block geometry and fixed run/window extents. A
    known offset becomes an unsigned C++ constant after range validation; a
    runtime offset remains an argument with control_dtype. Dtype support is
    the frontend's responsibility.

    Window calls write a decoded array, a one-element total-size array, and
    relative offsets. Bulk calls instead receive destination pointers and wide
    capacities, and return the total through an output reference. The optional
    relative-offset destination selects the separate IntoWithOffsets method.
    These call shapes let frontends expose their public results while the
    same C++ driver owns validation, table preparation, and decoding.
    """
    block_dim = normalize_block_dim(block_dim)
    if block_dim[1:] != (1, 1):
        raise ValueError(
            "run_length_decode supports only one-dimensional blocks"
        )
    runs = normalize_positive_int("runs_per_thread", runs_per_thread)
    decoded = normalize_positive_int(
        "decoded_items_per_thread", decoded_items_per_thread
    )
    if max(runs, decoded) * block_dim[0] > (1 << 31) - 1:
        raise ValueError(
            "run_length_decode tile extents must fit signed 32-bit integers"
        )
    if (
        not isinstance(offset, ArgumentBinding)
        or offset.kind is BindingKind.OMITTED
    ):
        raise TypeError("run_length_decode offset requires an integer binding")
    if offset.kind is BindingKind.STATIC:
        if isinstance(offset.value, bool) or not isinstance(
            offset.value, Integral
        ):
            raise TypeError("run_length_decode offset must be an integer")
        if not 0 <= offset.value <= (1 << 64) - 1:
            raise ValueError(
                "run_length_decode offset must fit an unsigned 64-bit integer"
            )
        control = CxxFunction(f"{int(offset.value)}ULL", UINT64, name="offset")
    else:
        control = Value(control_dtype, name="offset")
    parameters = [
        TempStorageParameter(),
        Array(Dependency("ItemT"), runs, name="run_values"),
        Array(Dependency("LengthT"), runs, name="run_lengths"),
    ]
    if bulk:
        parameters.extend(
            (
                Pointer(
                    Dependency("ItemT"),
                    name="destination",
                    is_output=True,
                    is_return=False,
                    is_array_pointer=True,
                ),
                Value(INT64, name="capacity"),
            )
        )
        if relative_offsets:
            parameters.extend(
                (
                    Pointer(
                        Dependency("OffsetT"),
                        name="relative_offsets",
                        is_output=True,
                        is_return=False,
                        is_array_pointer=True,
                    ),
                    Value(INT64, name="relative_capacity"),
                )
            )
        parameters.append(control)
        parameters.append(
            Reference(
                Dependency("OffsetT"),
                name="total",
                is_output=True,
                is_return=True,
            )
        )
        method = "IntoWithOffsets" if relative_offsets else "Into"
    else:
        parameters.extend(
            (
                Array(
                    Dependency("ItemT"),
                    decoded,
                    name="decoded",
                    is_output=True,
                    is_return=False,
                ),
                Array(
                    Dependency("OffsetT"),
                    1,
                    name="total",
                    is_output=True,
                    is_return=False,
                ),
                Array(
                    Dependency("OffsetT"),
                    decoded,
                    name="relative",
                    is_output=True,
                    is_return=False,
                ),
                control,
            )
        )
        method = "Window"
    arguments = {
        "ItemT": item_dtype,
        "LengthT": run_length_dtype,
        "OffsetT": decoded_offset_dtype,
        "ControlT": control_dtype,
        "BlockThreads": block_dim[0],
        "RunsPerThread": runs,
        "DecodedItemsPerThread": decoded,
    }
    specialization = Algorithm(
        struct_name="BlockRunLengthDecodeCoop",
        method_name=method,
        c_name="block_run_length_decode_into"
        if bulk
        else "block_run_length_decode",
        includes=(
            "cub/block/block_run_length_decode.cuh",
            "cub/block/block_scan.cuh",
            "cuda/std/limits",
            "cuda/std/type_traits",
        ),
        template_parameters=tuple(
            TemplateParameter(name) for name in arguments
        ),
        parameters=(tuple(parameters),),
        type_definitions=(BLOCK_RUN_LENGTH_DECODE_DRIVER,),
        output_by_reference=bulk,
        template_arguments=arguments,
        metadata={
            "scope": "block",
            "primitive": "run_length_decode",
            "bulk": bulk,
        },
    )
    return BlockRunLengthDecodeSpecialization(
        specialization, block_dim, runs, decoded
    )
