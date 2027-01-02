// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "provider/primitive_spec.h"

#include "provider/registry.h"

namespace cuda::coop::tile::detail::provider
{
namespace
{
template <class... Ts>
struct overloaded : Ts...
{
  using Ts::operator()...;
};

template <class... Ts>
overloaded(Ts...) -> overloaded<Ts...>;

[[nodiscard]] char target_architecture_family_suffix(TargetArchitectureFamily family) noexcept
{
  switch (family)
  {
    case TargetArchitectureFamily::a:
      return 'a';
    case TargetArchitectureFamily::f:
      return 'f';
    case TargetArchitectureFamily::none:
      return '\0';
  }
  return '\0';
}
} // namespace

const char* optional_warp_sort_name(FamilyId family) noexcept
{
  switch (family)
  {
    case FamilyId::merge_sort_keys:
      return "warp_shuffle_sort";
    case FamilyId::merge_sort_pairs:
      return "warp_bitonic_sort";
    case FamilyId::topk_keys:
    case FamilyId::topk_pairs:
      return "warp_bitonic_topk";
    default:
      return nullptr;
  }
}

bool supports_warp_sort_extent(FamilyId family, int64_t extent) noexcept
{
  // Bitonic sorts take striped fragments. At one item per lane the Tile
  // fragment is both blocked and striped. ShuffleSort also takes short
  // multi-item blocked fragments directly.
  return (extent == 32 && optional_warp_sort_name(family))
      || (family == FamilyId::merge_sort_keys && (extent == 64 || extent == 128));
}

std::string optional_warp_sort_header(FamilyId family)
{
  const auto* const name = optional_warp_sort_name(family);
  return name ? std::string("cub/warp/") + name + ".cuh" : std::string{};
}

bool uses_warp_execution_scope(const ImplementationSpec& request) noexcept
{
  if (const auto* const reduce = std::get_if<ReduceSpec>(&request.primitive()))
  {
    return reduce->batches > 0 && reduce->algorithm == "warp_reductions";
  }
  // Adjacent Difference exchanges thread-boundary values within one warp.
  // Small Radix Rank uses warp-wide digit masks and no CTA storage or barriers.
  // With older headers, the 32-item merge sort still uses WarpMergeSort.
  return request.topology().use_warp_sort
      || (request.topology().block_threads == 32
          && (std::holds_alternative<AdjacentDifferenceSpec>(request.primitive())
              || (request.topology().items_per_thread <= 2 && std::holds_alternative<RadixRankSpec>(request.primitive()))
              || (request.topology().items_per_thread == 1
                  && std::holds_alternative<MergeSortSpec>(request.primitive()))));
}

std::string TargetArchitecture::sm_name() const
{
  if (!valid())
  {
    return {};
  }
  std::string name = "sm_" + std::to_string(code);
  if (const char suffix = target_architecture_family_suffix(family); suffix != '\0')
  {
    name.push_back(suffix);
  }
  return name;
}

std::string TargetArchitecture::compute_name() const
{
  if (!valid())
  {
    return {};
  }
  std::string name = "compute_" + std::to_string(code);
  if (const char suffix = target_architecture_family_suffix(family); suffix != '\0')
  {
    name.push_back(suffix);
  }
  return name;
}

FamilyId family_id(const PrimitiveSpec& primitive)
{
  return std::visit(
    overloaded{
      [](const ReduceSpec& spec) {
        if (spec.batches > 0)
        {
          return spec.generic ? FamilyId::reduce_batched : FamilyId::sum_batched;
        }
        return spec.generic ? FamilyId::reduce : FamilyId::sum;
      },
      [](const ScanSpec&) {
        return FamilyId::scan;
      },
      [](const HistogramSpec& spec) {
        return spec.fixed_256 ? FamilyId::histogram_256 : FamilyId::histogram;
      },
      [](const RunLengthDecodeSpec& spec) {
        return spec.with_offsets ? FamilyId::run_length_decode_with_offsets : FamilyId::run_length_decode;
      },
      [](const DiscontinuitySpec& spec) {
        return spec.heads_and_tails ? FamilyId::discontinuity_heads_and_tails : FamilyId::discontinuity_flags;
      },
      [](const AdjacentDifferenceSpec&) {
        return FamilyId::adjacent_difference;
      },
      [](const ExchangeSpec&) {
        return FamilyId::exchange;
      },
      [](const ShuffleSpec&) {
        return FamilyId::shuffle;
      },
      [](const RadixRankSpec&) {
        return FamilyId::radix_rank;
      },
      [](const MergeSortSpec& spec) {
        return spec.pairs ? FamilyId::merge_sort_pairs : FamilyId::merge_sort_keys;
      },
      [](const RadixSortSpec& spec) {
        return spec.pairs ? FamilyId::radix_sort_pairs : FamilyId::radix_sort_keys;
      },
      [](const TopKSpec& spec) {
        return spec.pairs ? FamilyId::topk_pairs : FamilyId::topk_keys;
      }},
    primitive);
}

const char* family_name(FamilyId family)
{
  return family_descriptor(family).diagnostic_name;
}

const char* request_payload(FamilyId family)
{
  return family_descriptor(family).payload;
}

// These are the direct CCCL includes emitted for this implementation.
std::vector<std::string> required_cccl_headers(const ImplementationSpec& request)
{
  const auto family = family_id(request.primitive());
  if (request.topology().use_warp_sort)
  {
    if (family == FamilyId::topk_keys || family == FamilyId::topk_pairs)
    {
      return {optional_warp_sort_header(family), "cub/block/radix_rank_sort_operations.cuh", "cuda/bit", "cuda/std/bit"};
    }
    return {optional_warp_sort_header(family)};
  }
  const char* primary = family_descriptor(family).required_header;
  switch (family)
  {
    case FamilyId::merge_sort_keys:
    case FamilyId::merge_sort_pairs:
      return {uses_warp_execution_scope(request) ? "cub/warp/warp_merge_sort.cuh" : primary};
    case FamilyId::adjacent_difference:
      return {uses_warp_execution_scope(request) ? "cub/util_ptx.cuh" : primary};
    case FamilyId::sum:
    case FamilyId::reduce:
    case FamilyId::scan:
      return {primary, "cub/thread/thread_operators.cuh"};
    case FamilyId::sum_batched:
    case FamilyId::reduce_batched:
      if (request.topology().reduction_batches_per_invocation > 1)
      {
        return {"cub/thread/thread_reduce.cuh", "cub/warp/warp_reduce_batched.cuh", "cub/util_ptx.cuh", "cuda/std/span"};
      }
      return {
        "cub/block/block_reduce.cuh", "cub/thread/thread_reduce.cuh", primary, "cub/util_ptx.cuh", "cuda/std/span"};
    case FamilyId::radix_rank:
      return {primary, "cub/block/radix_rank_sort_operations.cuh", "cuda/std/type_traits"};
    default:
      return {primary};
  }
}
} // namespace cuda::coop::tile::detail::provider
