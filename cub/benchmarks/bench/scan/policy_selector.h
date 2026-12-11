// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#if !TUNE_BASE
#  include <cub/block/block_load.cuh>
#  include <cub/block/block_scan.cuh>
#  include <cub/block/block_store.cuh>
#  include <cub/device/dispatch/tuning/tuning_scan.cuh>
#  include <cub/thread/thread_load.cuh>

#  include <cuda/__device/compute_capability.h>
#endif // !TUNE_BASE

#ifndef USES_LOOKAHEAD
#  define USES_LOOKAHEAD() 0
#endif

#if !TUNE_BASE
#  if !USES_LOOKAHEAD()
#    include <look_back_helper.cuh>

#    if TUNE_TRANSPOSE == 0
#      define TUNE_LOAD_ALGORITHM  cub::BLOCK_LOAD_DIRECT
#      define TUNE_STORE_ALGORITHM cub::BLOCK_STORE_DIRECT
#    else // TUNE_TRANSPOSE == 1
#      define TUNE_LOAD_ALGORITHM  cub::BLOCK_LOAD_WARP_TRANSPOSE
#      define TUNE_STORE_ALGORITHM cub::BLOCK_STORE_WARP_TRANSPOSE
#    endif // TUNE_TRANSPOSE

#    if TUNE_LOAD == 0
#      define TUNE_LOAD_MODIFIER cub::LOAD_DEFAULT
#    else // TUNE_LOAD == 1
#      define TUNE_LOAD_MODIFIER cub::LOAD_CA
#    endif // TUNE_LOAD
#  endif // !USES_LOOKAHEAD()

template <typename AccumT> // for lookahead, this is the input type
struct policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE constexpr auto operator()(cuda::compute_capability) const -> cub::ScanPolicy
  {
#  if USES_LOOKAHEAD()
    cub::ScanLookaheadPolicy lookahead{
      TUNE_NUM_REDUCE_SCAN_WARPS,
      // the input items live in shared memory
      cub::detail::scan::bank_conflict_optimal_items(int{sizeof(AccumT)}, TUNE_ITEMS_K),
      TUNE_NUM_LOOKBACK_ITEMS,
      TUNE_LOOKBACK_STAGES};
    // the default policy loads small items as words for a sum
    if (sizeof(AccumT) <= 2)
    {
      lookahead.__smem_load = cub::__smem_access::words;
    }
    return {cub::ScanAlgorithm::lookahead, cub::ScanLookbackPolicy{}, lookahead};
#  else
    return cub::detail::scan::make_mem_scaled_lookback_scan_policy(
      TUNE_THREADS,
      TUNE_ITEMS,
      int{sizeof(AccumT)},
      TUNE_LOAD_ALGORITHM,
      TUNE_LOAD_MODIFIER,
      TUNE_STORE_ALGORITHM,
      cub::BLOCK_SCAN_WARP_SCANS,
      lookback_delay_policy);
#  endif
  }
};
#endif // !TUNE_BASE
