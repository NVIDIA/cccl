# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Build compiler-neutral specializations of CUB's private block TopK.

A compatibility shim gives the method-template calls fixed entry points.
It checks wide count arguments before narrowing them to CUB's integer type.
Zero counts skip the native call. This avoids CUB's nonempty partial-tile
requirement even when no items are requested.
An ordered shim adds optional radix sorting of the selected prefix and
deterministic lowest-index tie-breaking for integer value payloads.
The native call modifies its payloads; public APIs must provide working copies
to preserve their inputs. Constructing a specialization does not run a kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

from .._algorithm import Algorithm, TypeDefinition
from .._bindings import ArgumentBinding, BindingKind
from .._types import (
    INT64,
    Array,
    CxxFunction,
    Dependency,
    TemplateParameter,
    TempStorageParameter,
    Value,
)
from ._common import normalize_block_dim, normalize_positive_int

# CUB has no public BlockTopK class. Keep method-template calls and their
# checked wide-integer boundary in one compatibility shim.
BLOCK_TOPK_TYPE = TypeDefinition(
    name="BlockTopKCoop",
    code=r"""
namespace cub {
template <typename KeyT, int BlockDimX, int ItemsPerThread, typename ValueT>
class BlockTopKCoop : public detail::block_topk<KeyT, BlockDimX, ItemsPerThread, ValueT>
{
  using base_t = detail::block_topk<KeyT, BlockDimX, ItemsPerThread, ValueT>;
  _CCCL_DEVICE_API _CCCL_FORCEINLINE bool validate_counts(long long k, long long num_valid)
  {
    constexpr long long tile_size = BlockDimX * ItemsPerThread;
    if (k < 0 || k > tile_size || num_valid < 0 || num_valid > tile_size)
    {
      asm volatile("trap;");
    }
    // CUB asserts that partial tiles are nonempty, even before its k check.
    return k != 0 && num_valid != 0;
  }
public:
  using base_t::base_t;
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void min_keys_full(KeyT (&keys)[ItemsPerThread],
    long long k, long long num_valid)
  {
    if (!validate_counts(k, num_valid))
    {
      return;
    }
    this->template min_keys<true>(keys, static_cast<int>(k), static_cast<int>(num_valid));
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void min_keys_partial(KeyT (&keys)[ItemsPerThread],
    long long k, long long num_valid)
  {
    if (!validate_counts(k, num_valid))
    {
      return;
    }
    this->template min_keys<false>(keys, static_cast<int>(k), static_cast<int>(num_valid));
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void min_pairs_full(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread],
    long long k, long long num_valid)
  {
    if (!validate_counts(k, num_valid))
    {
      return;
    }
    this->template min_pairs<true>(keys, values, static_cast<int>(k), static_cast<int>(num_valid));
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void min_pairs_partial(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread],
    long long k, long long num_valid)
  {
    if (!validate_counts(k, num_valid))
    {
      return;
    }
    this->template min_pairs<false>(keys, values, static_cast<int>(k), static_cast<int>(num_valid));
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void max_keys_full(KeyT (&keys)[ItemsPerThread],
    long long k, long long num_valid)
  {
    if (!validate_counts(k, num_valid))
    {
      return;
    }
    this->template max_keys<true>(keys, static_cast<int>(k), static_cast<int>(num_valid));
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void max_keys_partial(KeyT (&keys)[ItemsPerThread],
    long long k, long long num_valid)
  {
    if (!validate_counts(k, num_valid))
    {
      return;
    }
    this->template max_keys<false>(keys, static_cast<int>(k), static_cast<int>(num_valid));
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void max_pairs_full(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread],
    long long k, long long num_valid)
  {
    if (!validate_counts(k, num_valid))
    {
      return;
    }
    this->template max_pairs<true>(keys, values, static_cast<int>(k), static_cast<int>(num_valid));
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void max_pairs_partial(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread],
    long long k, long long num_valid)
  {
    if (!validate_counts(k, num_valid))
    {
      return;
    }
    this->template max_pairs<false>(keys, values, static_cast<int>(k), static_cast<int>(num_valid));
  }
};
} // namespace cub
""".strip(),  # noqa: E501 - Embedded C++ source.
)

BLOCK_TOPK_ORDERED_TYPE = TypeDefinition(
    name="BlockTopKOrderedCoop",
    code=r"""
namespace cub {
namespace detail {
template <typename KeyT, int BlockDimX, int ItemsPerThread, typename ValueT, bool Sorted, bool LowestIndexTieBreak>
struct BlockTopKOrderedStorage;

template <typename KeyT, int BlockDimX, int ItemsPerThread, typename ValueT>
struct BlockTopKOrderedStorage<KeyT, BlockDimX, ItemsPerThread, ValueT, true, false>
{
  union
  {
    typename detail::block_topk<KeyT, BlockDimX, ItemsPerThread, ValueT>::TempStorage base_topk;
    typename BlockRadixSort<KeyT, BlockDimX, ItemsPerThread, ValueT>::TempStorage key_sort;
  };
};

template <typename KeyT, int BlockDimX, int ItemsPerThread, typename ValueT>
struct BlockTopKOrderedStorage<KeyT, BlockDimX, ItemsPerThread, ValueT, false, true>
{
  static constexpr int tile_size = BlockDimX * ItemsPerThread;
  union
  {
    typename detail::block_topk<KeyT, BlockDimX, ItemsPerThread, NullType>::TempStorage key_topk;
    typename detail::block_topk<ValueT, BlockDimX, ItemsPerThread, NullType>::TempStorage val_topk;
    typename BlockScan<unsigned long long, BlockDimX>::TempStorage scan;
    KeyT exchange_keys[tile_size];
    ValueT exchange_values[tile_size];
  };
};

template <typename KeyT, int BlockDimX, int ItemsPerThread, typename ValueT>
struct BlockTopKOrderedStorage<KeyT, BlockDimX, ItemsPerThread, ValueT, true, true>
{
  static constexpr int tile_size = BlockDimX * ItemsPerThread;
  union
  {
    typename detail::block_topk<KeyT, BlockDimX, ItemsPerThread, NullType>::TempStorage key_topk;
    typename detail::block_topk<ValueT, BlockDimX, ItemsPerThread, NullType>::TempStorage val_topk;
    typename BlockScan<unsigned long long, BlockDimX>::TempStorage scan;
    KeyT exchange_keys[tile_size];
    ValueT exchange_values[tile_size];
    typename BlockRadixSort<ValueT, BlockDimX, ItemsPerThread, KeyT>::TempStorage val_key_sort;
    typename BlockRadixSort<KeyT, BlockDimX, ItemsPerThread, ValueT>::TempStorage key_sort;
  };
};
} // namespace detail

template <typename KeyT, int BlockDimX, int ItemsPerThread, typename ValueT, bool Sorted, bool LowestIndexTieBreak>
class BlockTopKOrderedCoop
{
  static constexpr int tile_size = BlockDimX * ItemsPerThread;
  using storage_t                = detail::BlockTopKOrderedStorage<
    KeyT,
    BlockDimX,
    ItemsPerThread,
    ValueT,
    Sorted,
    LowestIndexTieBreak>;
  using scan_t = BlockScan<unsigned long long, BlockDimX>;

  struct max_u64_op
  {
    _CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned long long
    operator()(unsigned long long a, unsigned long long b) const
    {
      return a < b ? b : a;
    }
  };

  struct min_u64_op
  {
    _CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned long long
    operator()(unsigned long long a, unsigned long long b) const
    {
      return b < a ? b : a;
    }
  };

  storage_t& storage;
  int linear_tid;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE static bool validate_counts(long long k, long long num_valid)
  {
    constexpr long long max_items = tile_size;
    if (k < 0 || k > max_items || num_valid < 0 || num_valid > max_items)
    {
      asm volatile("trap;");
    }
    return k != 0 && num_valid != 0;
  }

  template <typename T>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE static typename Traits<T>::UnsignedBits to_ranked_bits(T val)
  {
    using bits_t = typename Traits<T>::UnsignedBits;
    bits_t bits  = Traits<T>::TwiddleIn(::cuda::std::bit_cast<bits_t>(val));
    if constexpr (::cuda::is_floating_point_v<T>)
    {
      const bits_t minus_zero =
        Traits<T>::TwiddleIn(static_cast<bits_t>(bits_t(1) << (8 * sizeof(bits_t) - 1)));
      const bits_t plus_zero = Traits<T>::TwiddleIn(bits_t(0));
      if (bits == minus_zero)
      {
        bits = plus_zero;
      }
    }
    return bits;
  }

  template <typename T, bool MaxSentinel>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE static T pad_sentinel()
  {
    using bits_t         = typename Traits<T>::UnsignedBits;
    const bits_t ordered = MaxSentinel ? static_cast<bits_t>(~bits_t(0)) : bits_t(0);
    return ::cuda::std::bit_cast<T>(Traits<T>::TwiddleOut(ordered));
  }

  template <bool IsMin>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void sort_selected_keys(KeyT (&keys)[ItemsPerThread], int selected)
  {
    if constexpr (Sorted)
    {
      if (selected <= 1)
      {
        return;
      }
      __syncthreads();
      const KeyT sentinel = pad_sentinel<KeyT, IsMin>();
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        if (linear_tid * ItemsPerThread + i >= selected)
        {
          keys[i] = sentinel;
        }
      }
      using key_sort_t = BlockRadixSort<KeyT, BlockDimX, ItemsPerThread, ValueT>;
      if constexpr (IsMin)
      {
        key_sort_t(storage.key_sort).Sort(keys);
      }
      else
      {
        key_sort_t(storage.key_sort).SortDescending(keys);
      }
    }
  }

  template <bool IsMin>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  sort_selected_pairs(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int selected)
  {
    if constexpr (Sorted)
    {
      if (selected <= 1)
      {
        return;
      }
      __syncthreads();
      if constexpr (LowestIndexTieBreak)
      {
        const ValueT val_sentinel = pad_sentinel<ValueT, true>();
        _CCCL_PRAGMA_UNROLL_FULL()
        for (int i = 0; i < ItemsPerThread; ++i)
        {
          if (linear_tid * ItemsPerThread + i >= selected)
          {
            values[i] = val_sentinel;
          }
        }
        BlockRadixSort<ValueT, BlockDimX, ItemsPerThread, KeyT>(storage.val_key_sort).Sort(values, keys);
        __syncthreads();
      }
      const KeyT key_sentinel = pad_sentinel<KeyT, IsMin>();
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        if (linear_tid * ItemsPerThread + i >= selected)
        {
          keys[i] = key_sentinel;
        }
      }
      using key_sort_t = BlockRadixSort<KeyT, BlockDimX, ItemsPerThread, ValueT>;
      if constexpr (IsMin)
      {
        key_sort_t(storage.key_sort).Sort(keys, values);
      }
      else
      {
        key_sort_t(storage.key_sort).SortDescending(keys, values);
      }
    }
  }

  template <bool IsMin, bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  select_lowest_index_pairs(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int k, int valid)
  {
    const int selected = k < valid ? k : valid;
    if (selected >= valid)
    {
      return;
    }

    using key_bits_t      = typename Traits<KeyT>::UnsignedBits;
    using val_bits_t      = typename Traits<ValueT>::UnsignedBits;
    using key_only_topk_t = detail::block_topk<KeyT, BlockDimX, ItemsPerThread, NullType>;
    using val_only_topk_t = detail::block_topk<ValueT, BlockDimX, ItemsPerThread, NullType>;

    KeyT work_keys[ItemsPerThread];
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      work_keys[i] = keys[i];
    }
    if constexpr (IsMin)
    {
      key_only_topk_t(storage.key_topk).template min_keys<IsFullTile>(work_keys, selected, valid);
    }
    else
    {
      key_only_topk_t(storage.key_topk).template max_keys<IsFullTile>(work_keys, selected, valid);
    }
    __syncthreads();

    unsigned long long thread_extreme = IsMin ? 0ull : ~0ull;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      if (linear_tid * ItemsPerThread + i < selected)
      {
        const auto ranked = static_cast<unsigned long long>(to_ranked_bits(work_keys[i]));
        thread_extreme    = IsMin ? max_u64_op{}(thread_extreme, ranked) : min_u64_op{}(thread_extreme, ranked);
      }
    }
    unsigned long long dummy_scan   = 0ull;
    unsigned long long boundary_u64 = 0ull;
    if constexpr (IsMin)
    {
      scan_t(storage.scan).InclusiveScan(thread_extreme, dummy_scan, max_u64_op{}, boundary_u64);
    }
    else
    {
      scan_t(storage.scan).InclusiveScan(thread_extreme, dummy_scan, min_u64_op{}, boundary_u64);
    }
    __syncthreads();
    const key_bits_t boundary_key = static_cast<key_bits_t>(boundary_u64);

    bool is_strict[ItemsPerThread];
    bool is_tied[ItemsPerThread];
    unsigned long long packed_flags[ItemsPerThread];
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      const int pos        = linear_tid * ItemsPerThread + i;
      const bool item_live = IsFullTile || (pos < valid);
      const key_bits_t rk  = to_ranked_bits(keys[i]);
      is_strict[i]         = item_live && (IsMin ? (rk < boundary_key) : (rk > boundary_key));
      is_tied[i]           = item_live && (rk == boundary_key);
      packed_flags[i]      = (static_cast<unsigned long long>(is_tied[i]) << 32)
                      | static_cast<unsigned long long>(is_strict[i]);
    }
    unsigned long long packed_ranks[ItemsPerThread];
    unsigned long long packed_total = 0ull;
    scan_t(storage.scan).ExclusiveSum(packed_flags, packed_ranks, packed_total);
    __syncthreads();

    const int strict_total = static_cast<int>(packed_total & 0xFFFFFFFFull);
    const int tied_total   = static_cast<int>(packed_total >> 32);
    const int need         = selected - strict_total;

    int dst_slot[ItemsPerThread];
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      const int strict_rank = static_cast<int>(packed_ranks[i] & 0xFFFFFFFFull);
      const int tied_rank   = static_cast<int>(packed_ranks[i] >> 32);
      dst_slot[i]           = is_strict[i] ? strict_rank : -1;
      if (need >= tied_total && is_tied[i])
      {
        dst_slot[i] = strict_total + tied_rank;
      }
    }

    if (need < tied_total)
    {
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        if (is_tied[i])
        {
          storage.exchange_values[static_cast<int>(packed_ranks[i] >> 32)] = values[i];
        }
      }
      __syncthreads();

      ValueT cv[ItemsPerThread];
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        const int pos = linear_tid * ItemsPerThread + i;
        cv[i]         = (pos < tied_total) ? storage.exchange_values[pos] : ValueT{};
      }
      __syncthreads();

      val_only_topk_t(storage.val_topk).template min_keys<false>(cv, need, tied_total);
      __syncthreads();

      unsigned long long thread_val_extreme = 0ull;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        if (linear_tid * ItemsPerThread + i < need)
        {
          const auto ranked_val = static_cast<unsigned long long>(to_ranked_bits(cv[i]));
          thread_val_extreme    = max_u64_op{}(thread_val_extreme, ranked_val);
        }
      }
      unsigned long long dummy_val_scan   = 0ull;
      unsigned long long val_boundary_u64 = 0ull;
      scan_t(storage.scan).InclusiveScan(thread_val_extreme, dummy_val_scan, max_u64_op{}, val_boundary_u64);
      __syncthreads();
      const val_bits_t val_boundary = static_cast<val_bits_t>(val_boundary_u64);

      bool val_strict[ItemsPerThread];
      bool val_equal[ItemsPerThread];
      unsigned long long val_flags[ItemsPerThread];
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        const val_bits_t vb = to_ranked_bits(values[i]);
        val_strict[i]       = is_tied[i] && (vb < val_boundary);
        val_equal[i]        = is_tied[i] && (vb == val_boundary);
        val_flags[i]        = (static_cast<unsigned long long>(val_equal[i]) << 32)
                     | static_cast<unsigned long long>(val_strict[i]);
      }
      unsigned long long val_ranks[ItemsPerThread];
      unsigned long long val_totals = 0ull;
      scan_t(storage.scan).ExclusiveSum(val_flags, val_ranks, val_totals);
      __syncthreads();

      const int val_strict_total = static_cast<int>(val_totals & 0xFFFFFFFFull);
      const int val_equal_need   = need - val_strict_total;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        if (val_strict[i])
        {
          dst_slot[i] = strict_total + static_cast<int>(val_ranks[i] & 0xFFFFFFFFull);
        }
        else if (val_equal[i])
        {
          const int eq_rank = static_cast<int>(val_ranks[i] >> 32);
          if (eq_rank < val_equal_need)
          {
            dst_slot[i] = strict_total + val_strict_total + eq_rank;
          }
        }
      }
    }

    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      if (dst_slot[i] >= 0)
      {
        storage.exchange_keys[dst_slot[i]] = keys[i];
      }
    }
    __syncthreads();
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      const int pos = linear_tid * ItemsPerThread + i;
      if (pos < selected)
      {
        keys[i] = storage.exchange_keys[pos];
      }
    }
    __syncthreads();
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      if (dst_slot[i] >= 0)
      {
        storage.exchange_values[dst_slot[i]] = values[i];
      }
    }
    __syncthreads();
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      const int pos = linear_tid * ItemsPerThread + i;
      if (pos < selected)
      {
        values[i] = storage.exchange_values[pos];
      }
    }
  }

  template <bool IsMin, bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  run_keys(KeyT (&keys)[ItemsPerThread], long long k, long long num_valid)
  {
    if (!validate_counts(k, num_valid))
    {
      return;
    }
    const int k_int = static_cast<int>(k);
    const int valid = IsFullTile ? tile_size : static_cast<int>(num_valid);
    using base_t    = detail::block_topk<KeyT, BlockDimX, ItemsPerThread, ValueT>;
    if constexpr (IsMin)
    {
      base_t(storage.base_topk).template min_keys<IsFullTile>(keys, k_int, valid);
    }
    else
    {
      base_t(storage.base_topk).template max_keys<IsFullTile>(keys, k_int, valid);
    }
    sort_selected_keys<IsMin>(keys, k_int < valid ? k_int : valid);
  }

  template <bool IsMin, bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  run_pairs(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], long long k, long long num_valid)
  {
    if (!validate_counts(k, num_valid))
    {
      return;
    }
    const int k_int = static_cast<int>(k);
    const int valid = IsFullTile ? tile_size : static_cast<int>(num_valid);
    if constexpr (LowestIndexTieBreak)
    {
      select_lowest_index_pairs<IsMin, IsFullTile>(keys, values, k_int, valid);
    }
    else
    {
      using base_t = detail::block_topk<KeyT, BlockDimX, ItemsPerThread, ValueT>;
      if constexpr (IsMin)
      {
        base_t(storage.base_topk).template min_pairs<IsFullTile>(keys, values, k_int, valid);
      }
      else
      {
        base_t(storage.base_topk).template max_pairs<IsFullTile>(keys, values, k_int, valid);
      }
    }
    sort_selected_pairs<IsMin>(keys, values, k_int < valid ? k_int : valid);
  }

public:
  using TempStorage = Uninitialized<storage_t>;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE BlockTopKOrderedCoop(TempStorage& temp_storage)
      : storage(temp_storage.Alias())
      , linear_tid(::cub::RowMajorTid(BlockDimX, 1, 1))
  {}

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void min_keys_full(KeyT (&keys)[ItemsPerThread],
    long long k, long long num_valid)
  {
    run_keys<true, true>(keys, k, num_valid);
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void min_keys_partial(KeyT (&keys)[ItemsPerThread],
    long long k, long long num_valid)
  {
    run_keys<true, false>(keys, k, num_valid);
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void min_pairs_full(KeyT (&keys)[ItemsPerThread],
    ValueT (&values)[ItemsPerThread], long long k, long long num_valid)
  {
    run_pairs<true, true>(keys, values, k, num_valid);
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void min_pairs_partial(KeyT (&keys)[ItemsPerThread],
    ValueT (&values)[ItemsPerThread], long long k, long long num_valid)
  {
    run_pairs<true, false>(keys, values, k, num_valid);
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void max_keys_full(KeyT (&keys)[ItemsPerThread],
    long long k, long long num_valid)
  {
    run_keys<false, true>(keys, k, num_valid);
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void max_keys_partial(KeyT (&keys)[ItemsPerThread],
    long long k, long long num_valid)
  {
    run_keys<false, false>(keys, k, num_valid);
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void max_pairs_full(KeyT (&keys)[ItemsPerThread],
    ValueT (&values)[ItemsPerThread], long long k, long long num_valid)
  {
    run_pairs<false, true>(keys, values, k, num_valid);
  }
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void max_pairs_partial(KeyT (&keys)[ItemsPerThread],
    ValueT (&values)[ItemsPerThread], long long k, long long num_valid)
  {
    run_pairs<false, false>(keys, values, k, num_valid);
  }
};
} // namespace cub
""".strip(),  # noqa: E501 - Embedded C++ source.
)


def _count_parameter(binding: ArgumentBinding, *, name: str, tile_size: int):
    """Represent a count as an int64 runtime input or an inline constant.

    Omission means the full tile size. Validate known values here; the shim
    checks runtime values before narrowing them to CUB's int count type.
    """

    if binding.kind is BindingKind.RUNTIME:
        return Value(INT64, name=name)
    value = tile_size if binding.kind is BindingKind.OMITTED else binding.value
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"topk {name} must be an integer")
    if not 0 <= value <= tile_size:
        raise ValueError(f"topk {name} must be in [0, {tile_size}]")
    return CxxFunction(str(int(value)), INT64, name=name)


@dataclass(frozen=True)
class BlockTopKSpecialization:
    """Keep a specialized TopK algorithm with its normalized payload shape.

    Attributes
    ----------
    specialization : Algorithm
        In-place CUB key or pair operation and its scratch/count parameters.
    block_dim : tuple of int
        One-dimensional block shape ``(threads, 1, 1)``.
    items_per_thread : int
        Fixed number of keys, and optional values, contributed by each thread.
    """

    specialization: Algorithm
    block_dim: tuple[int, int, int]
    items_per_thread: int


def make_block_topk_specialization(
    *,
    key_dtype: Any,
    block_dim: tuple[int, int, int],
    items_per_thread: int,
    selection: str,
    k: ArgumentBinding,
    num_valid: ArgumentBinding | None = None,
    value_dtype: Any | None = None,
    sorted: bool = False,
    tie_break: str = "any",
) -> BlockTopKSpecialization:
    """Build a TopK specialization for a fixed one-dimensional block.

    Bind dtypes, per-thread extent, selection direction, count policies,
    output sorting, and tie-breaking. The resulting native call modifies the
    supplied arrays in place. Compiler adapters preserve public inputs by
    using separate working copies.

    Parameters
    ----------
    key_dtype : object
        Compiler-neutral key type used for the CUB template argument.
    block_dim : tuple of int
        Positive launch dimensions; the second and third dimensions must be 1.
    items_per_thread : int
        Positive, fixed key count per thread. The full tile size must fit
        a signed 32-bit integer, or 65,535 when ``sorted`` is true.
    selection : {"min", "max"}
        Whether to select the smallest or largest keys.
    k : ArgumentBinding
        Required static or runtime count. Known counts must be between zero
        and the tile size; the shim checks runtime counts before narrowing.
    num_valid : ArgumentBinding or None, optional
        Valid input count. None or an omitted binding selects the full-tile
        method. A static or runtime binding selects the partial-tile method,
        even when its value equals the tile size.
    value_dtype : object or None, optional
        Associated value type. Omit it for a keys-only specialization.
    sorted : bool, optional
        Whether to order the selected prefix ascending for ``min`` or
        descending for ``max``.
    tie_break : {"any", "lowest_index"}, optional
        Tie policy across equal keys for paired selection.

    Returns
    -------
    BlockTopKSpecialization
        Specialized Algorithm and normalized block/payload shape. Only the
        first ``min(k, num_valid)`` blocked positions are defined by the call.
    """

    block_dim = normalize_block_dim(block_dim)
    if block_dim[1:] != (1, 1):
        raise ValueError("TopK supports only one-dimensional blocks")
    items_per_thread = normalize_positive_int(
        "items_per_thread", items_per_thread
    )
    if selection not in {"min", "max"}:
        raise ValueError("topk selection must be min or max")
    if not isinstance(sorted, bool):
        raise TypeError("topk sorted must be a bool")
    if not isinstance(tie_break, str) or tie_break not in {
        "any",
        "lowest_index",
    }:
        raise ValueError("topk tie_break must be 'any' or 'lowest_index'")
    if tie_break != "any" and value_dtype is None:
        raise ValueError("topk tie_break='lowest_index' requires pairs")
    if not isinstance(k, ArgumentBinding) or k.kind is BindingKind.OMITTED:
        raise TypeError("topk k requires an integer binding")
    num_valid = ArgumentBinding.omitted() if num_valid is None else num_valid
    if not isinstance(num_valid, ArgumentBinding):
        raise TypeError("topk num_valid must be an integer binding")
    tile_size = block_dim[0] * items_per_thread
    if tile_size > (1 << 31) - 1:
        raise ValueError("topk tile size must fit a signed 32-bit integer")
    if sorted and tile_size > 65535:
        raise ValueError("sorted TopK supports at most 65535 items per block")
    parameters = [
        TempStorageParameter(),
        Array(
            Dependency("KeyT"),
            Dependency("ITEMS_PER_THREAD"),
            name="keys",
            is_inout=True,
        ),
    ]
    if value_dtype is not None:
        parameters.append(
            Array(
                Dependency("ValueT"),
                Dependency("ITEMS_PER_THREAD"),
                name="values",
                is_inout=True,
            )
        )
    parameters.extend(
        (
            _count_parameter(k, name="k", tile_size=tile_size),
            _count_parameter(num_valid, name="num_valid", tile_size=tile_size),
        )
    )
    payload = "keys" if value_dtype is None else "pairs"
    tile = "full" if num_valid.kind is BindingKind.OMITTED else "partial"
    ordered_shim = sorted or tie_break != "any"
    template_names = (
        (
            "KeyT",
            "BLOCK_DIM_X",
            "ITEMS_PER_THREAD",
            "ValueT",
            "SORTED",
            "LOWEST_INDEX_TIE_BREAK",
        )
        if ordered_shim
        else ("KeyT", "BLOCK_DIM_X", "ITEMS_PER_THREAD", "ValueT")
    )
    template_arguments = {
        "KeyT": key_dtype,
        "BLOCK_DIM_X": block_dim[0],
        "ITEMS_PER_THREAD": items_per_thread,
        "ValueT": value_dtype if value_dtype is not None else "::cub::NullType",
    }
    if ordered_shim:
        template_arguments["SORTED"] = "true" if sorted else "false"
        template_arguments["LOWEST_INDEX_TIE_BREAK"] = (
            "true" if tie_break == "lowest_index" else "false"
        )
    specialization = Algorithm(
        struct_name="BlockTopKOrderedCoop" if ordered_shim else "BlockTopKCoop",
        method_name=f"{selection}_{payload}_{tile}",
        c_name="block_topk",
        includes=(
            (
                "cub/block/block_topk.cuh",
                "cub/block/block_radix_sort.cuh",
                "cub/block/block_scan.cuh",
                "cub/util_ptx.cuh",
                "cub/util_type.cuh",
                "cuda/std/bit",
                "cuda/type_traits",
            )
            if ordered_shim
            else ("cub/block/block_topk.cuh",)
        ),
        template_parameters=tuple(
            TemplateParameter(name) for name in template_names
        ),
        parameters=(tuple(parameters),),
        type_definitions=(
            (BLOCK_TOPK_ORDERED_TYPE,) if ordered_shim else (BLOCK_TOPK_TYPE,)
        ),
        template_arguments=template_arguments,
        metadata={
            "scope": "block",
            "primitive": "topk",
            "selection": selection,
            "payload": payload,
            "sorted": sorted,
            "tie_break": tie_break,
        },
    )
    return BlockTopKSpecialization(specialization, block_dim, items_per_thread)
