// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_batched_topk.cuh>
#include <cub/device/dispatch/dispatch_batched_topk.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/tuning/tuning_batched_topk.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/argument>
#include <cuda/devices>
#include <cuda/execution.determinism.h>
#include <cuda/execution.output_ordering.h>
#include <cuda/execution.require.h>
#include <cuda/execution.tie_break.h>
#include <cuda/execution.tune.h>
#include <cuda/iterator>
#include <cuda/std/concepts>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include <sstream> // IWYU pragma: keep
#include <string> // IWYU pragma: keep

#include "block_size_extracting_helpers.h"
#include "catch2_test_launch_helper.h"
#include <c2h/catch2_test_helper.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceBatchedTopK::MaxKeys, device_batched_topk_max_keys);

// %PARAM% TEST_LAUNCH lid 0:2

#include "cub_test_macros.h"
#include <c2h/vector.h>

#if TEST_LAUNCH != 1

struct batched_topk_tuning_transformer
{
  _CCCL_HOST_DEVICE_API constexpr auto
  operator()(cuda::compute_capability, cub::detail::batched_topk::topk_policy policy) const
    -> cub::detail::batched_topk::topk_policy
  {
    policy.backend = cub::detail::batched_topk::topk_algorithm::baseline;
    for (auto& worker : policy.baseline.worker_per_segment_policies.elems)
    {
      worker.threads_per_block = 64;
    }
    policy.baseline.multi_worker_per_segment_policy.threads_per_block = 64;
    return policy;
  }
};

template <typename EnvT>
unsigned int
batched_topk_block_size(c2h::device_vector<int>& keys_out, c2h::device_vector<unsigned int>& d_block_size, EnvT env)
{
  constexpr int num_segments                  = 2;
  [[maybe_unused]] constexpr int segment_size = 8; // MSVC does not count template arguments as uses
  constexpr int k                             = 3;

  d_block_size[0] = 0;
  // all segments read the same keys, which record the block size of the kernel reading them
  auto d_keys_in = cuda::make_constant_iterator(
    block_size_extracting_constant_iterator{42, thrust::raw_pointer_cast(d_block_size.data())});
  auto d_keys_out =
    cuda::make_strided_iterator(cuda::make_counting_iterator(thrust::raw_pointer_cast(keys_out.data())), k);

  device_batched_topk_max_keys(
    d_keys_in,
    d_keys_out,
    cuda::args::constant<segment_size>{},
    cuda::args::constant<k>{},
    cuda::args::immediate{cuda::std::int64_t{num_segments}},
    env);
  return d_block_size[0];
}

CUB_TEST("cub::DeviceBatchedTopK::MaxKeys tuning can be modified", "[batched_topk][device][env]", CUB_SMALL)
{
  constexpr int k                          = 3;
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production

  auto keys_out     = c2h::device_vector<int>(2 * k, thrust::no_init);
  auto d_block_size = c2h::device_vector<unsigned int>(1, 0);

  auto requirements = cuda::execution::require(
    cuda::execution::determinism::not_guaranteed,
    cuda::execution::tie_break::unspecified,
    cuda::execution::output_ordering::unsorted);

  {
    // CUB's default tuning must not use the block size we are going to request
    const unsigned int default_block_size =
      batched_topk_block_size(keys_out, d_block_size, cuda::std::execution::env{requirements});
    REQUIRE(default_block_size != 0);
    REQUIRE(default_block_size != target_block_size);
  }

  REQUIRE(batched_topk_block_size(
            keys_out,
            d_block_size,
            cuda::std::execution::env{requirements, cuda::execution::tune(batched_topk_tuning_transformer{})})
          == target_block_size);
  REQUIRE(keys_out == c2h::device_vector<int>(2 * k, 42));
}

#endif // TEST_LAUNCH != 1

#if TEST_LAUNCH == 0
// The tuned cluster policies are keyed on the static upper bound of `k`. An unbounded unsigned 64-bit `k` has a bound
// that is not representable in `int64_t`. It must not turn into a negative bound, which selects the policy tuned for
// the smallest `k`.
CUB_TEST("cub::DeviceBatchedTopK does not take an unbounded unsigned 64-bit k for a small k",
         "[batched_topk][device]",
         CUB_SMALL)
{
  using namespace cub::detail::batched_topk;
  using i64 = cuda::std::int64_t;
  using u64 = cuda::std::uint64_t;

  constexpr i64 i64_max = (cuda::std::numeric_limits<i64>::max)();
  STATIC_REQUIRE(static_upper_bound_v<u64> == i64_max);
  STATIC_REQUIRE(static_upper_bound_v<unsigned long long> == i64_max);
  STATIC_REQUIRE(static_upper_bound_v<cuda::args::immediate<u64>> == i64_max);
  STATIC_REQUIRE(static_upper_bound_v<cuda::args::deferred_sequence<const u64*>> == i64_max);

  // Every other bound is kept
  STATIC_REQUIRE(static_upper_bound_v<i64> == i64_max);
  STATIC_REQUIRE(
    static_upper_bound_v<cuda::std::uint32_t> == i64{(cuda::std::numeric_limits<cuda::std::uint32_t>::max)()});
  STATIC_REQUIRE(static_upper_bound_v<cuda::args::constant<512>> == 512);
  STATIC_REQUIRE(static_upper_bound_v<cuda::args::immediate<u64, cuda::args::static_bounds<u64{0}, u64{512}>>> == 512);

  // A `k` that may reach the segment size keeps the default cluster policy, a small `k` gets a tuned one
  constexpr i64 max_segment_size = 16 * 1024;
  STATIC_REQUIRE(make_sm100_keys_cluster_policy(max_segment_size, static_upper_bound_v<u64>) == make_cluster_policy());
  STATIC_REQUIRE(make_sm100_keys_cluster_policy(max_segment_size, 512) != make_cluster_policy());
}
#endif // TEST_LAUNCH == 0

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test batched topk_policy properties", "[batched_topk][device]", CUB_SMALL)
{
  using namespace cub::detail::batched_topk;

  STATIC_REQUIRE(::cuda::std::semiregular<topk_policy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<topk_policy>);

  STATIC_REQUIRE(::cuda::std::semiregular<baseline_topk_policy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<baseline_topk_policy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cluster_topk_policy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cluster_topk_policy>);

  STATIC_REQUIRE(::cuda::std::semiregular<worker_policy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<worker_policy>);

  STATIC_REQUIRE(::cuda::std::semiregular<multi_worker_policy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<multi_worker_policy>);

  STATIC_REQUIRE(::cuda::std::semiregular<epilogue_policy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<epilogue_policy>);

  // aggregate init
  constexpr auto p1_epilogue = epilogue_policy{
    4,
    cub::BlockLoadAlgorithm::BLOCK_LOAD_WARP_TRANSPOSE,
    cub::BlockStoreAlgorithm::BLOCK_STORE_DIRECT,
    cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS};
  constexpr auto p1_worker1 = worker_policy{
    256, 16, cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT, cub::BlockStoreAlgorithm::BLOCK_STORE_TRANSPOSE, p1_epilogue};
  constexpr auto p1_worker2 = worker_policy{
    128, 2, cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT, cub::BlockStoreAlgorithm::BLOCK_STORE_TRANSPOSE, p1_epilogue};
  constexpr auto p1_multi_worker = multi_worker_policy{512, 32};
  constexpr auto p1_baseline     = baseline_topk_policy{{p1_worker1, p1_worker2}, p1_multi_worker};
  constexpr auto p1_cluster      = cluster_topk_policy{1024, 1, 2, 4096, 16, 3, 2048, 8, 24, 12, 6, 7, 5};
  constexpr auto p1              = topk_policy{topk_algorithm::cluster, p1_baseline, p1_cluster};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2_epilogue = epilogue_policy{
    .items_per_thread = 4,
    .load_algorithm   = cub::BlockLoadAlgorithm::BLOCK_LOAD_WARP_TRANSPOSE,
    .store_algorithm  = cub::BlockStoreAlgorithm::BLOCK_STORE_DIRECT,
    .scan_algorithm   = cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS};
  constexpr auto p2_worker1 = worker_policy{
    .threads_per_block = 256,
    .items_per_thread  = 16,
    .load_algorithm    = cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
    .store_algorithm   = cub::BlockStoreAlgorithm::BLOCK_STORE_TRANSPOSE,
    .epilogue          = p2_epilogue};
  constexpr auto p2_worker2 = worker_policy{
    .threads_per_block = 128,
    .items_per_thread  = 2,
    .load_algorithm    = cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
    .store_algorithm   = cub::BlockStoreAlgorithm::BLOCK_STORE_TRANSPOSE,
    .epilogue          = p2_epilogue};
  constexpr auto p2_multi_worker = multi_worker_policy{.threads_per_block = 512, .items_per_thread = 32};
  constexpr auto p2_baseline     = baseline_topk_policy{
    .worker_per_segment_policies = {p2_worker1, p2_worker2}, .multi_worker_per_segment_policy = p2_multi_worker};
  constexpr auto p2_cluster = cluster_topk_policy{
    .threads_per_block          = 1024,
    .min_blocks_per_sm          = 1,
    .min_chunks_per_block       = 2,
    .chunk_bytes                = 4096,
    .load_align_bytes           = 16,
    .pipeline_stages            = 3,
    .single_block_max_seg_size  = 2048,
    .bits_per_pass              = 8,
    .histogram_items_per_thread = 24,
    .tie_break_items_per_thread = 12,
    .copy_items_per_thread      = 6,
    .max_blocks_per_cluster     = 7,
    .max_chunk_slots_per_block  = 5};
  constexpr auto p2 = topk_policy{.backend = topk_algorithm::cluster, .baseline = p2_baseline, .cluster = p2_cluster};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2_epilogue     = p1_epilogue;
  constexpr auto p2_worker1      = p1_worker1;
  constexpr auto p2_worker2      = p1_worker2;
  constexpr auto p2_multi_worker = p1_multi_worker;
  constexpr auto p2_baseline     = p1_baseline;
  constexpr auto p2_cluster      = p1_cluster;
  constexpr auto p2              = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1_epilogue == p2_epilogue);
  STATIC_REQUIRE_FALSE(p1_epilogue != p2_epilogue);

  STATIC_REQUIRE(p1_worker1 == p2_worker1);
  STATIC_REQUIRE_FALSE(p1_worker1 != p2_worker1);

  STATIC_REQUIRE(p1_worker2 == p2_worker2);
  STATIC_REQUIRE_FALSE(p1_worker2 != p2_worker2);
  STATIC_REQUIRE(p1_worker1 != p1_worker2);

  STATIC_REQUIRE(p1_multi_worker == p2_multi_worker);
  STATIC_REQUIRE_FALSE(p1_multi_worker != p2_multi_worker);

  STATIC_REQUIRE(p1_baseline == p2_baseline);
  STATIC_REQUIRE_FALSE(p1_baseline != p2_baseline);

  STATIC_REQUIRE(p1_cluster == p2_cluster);
  STATIC_REQUIRE_FALSE(p1_cluster != p2_cluster);

  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  auto to_string = [](const auto& p) {
    std::ostringstream os;
    os << p;
    return os.str();
  };
  const std::string epilogue_str =
    "epilogue_policy { .items_per_thread = 4, .load_algorithm = BLOCK_LOAD_WARP_TRANSPOSE"
    ", .store_algorithm = BLOCK_STORE_DIRECT, .scan_algorithm = BLOCK_SCAN_WARP_SCANS }";
  const std::string worker1_str =
    "worker_policy { .threads_per_block = 256, .items_per_thread = 16, .load_algorithm = BLOCK_LOAD_DIRECT"
    ", .store_algorithm = BLOCK_STORE_TRANSPOSE, .epilogue = "
    + epilogue_str + " }";
  const std::string worker2_str =
    "worker_policy { .threads_per_block = 128, .items_per_thread = 2, .load_algorithm = BLOCK_LOAD_DIRECT"
    ", .store_algorithm = BLOCK_STORE_TRANSPOSE, .epilogue = "
    + epilogue_str + " }";
  const std::string multi_worker_str = "multi_worker_policy { .threads_per_block = 512, .items_per_thread = 32 }";
  const std::string baseline_str = "baseline_topk_policy { .worker_per_segment_policies = { " + worker1_str + ", "
                                 + worker2_str + " }, .multi_worker_per_segment_policy = " + multi_worker_str + " }";
  const std::string cluster_str =
    "cluster_topk_policy { .threads_per_block = 1024, .min_blocks_per_sm = 1, .min_chunks_per_block = 2"
    ", .chunk_bytes = 4096, .load_align_bytes = 16, .pipeline_stages = 3, .single_block_max_seg_size = 2048"
    ", .bits_per_pass = 8, .histogram_items_per_thread = 24, .tie_break_items_per_thread = 12"
    ", .copy_items_per_thread = 6, .max_blocks_per_cluster = 7, .max_chunk_slots_per_block = 5 }";

  REQUIRE(to_string(p1_epilogue) == epilogue_str);
  REQUIRE(to_string(p1_worker1) == worker1_str);
  REQUIRE(to_string(p1_worker2) == worker2_str);
  REQUIRE(to_string(p1_multi_worker) == multi_worker_str);
  REQUIRE(to_string(p1_baseline) == baseline_str);
  REQUIRE(to_string(p1_cluster) == cluster_str);
  REQUIRE(to_string(p1)
          == "topk_policy { .backend = cluster, .baseline = " + baseline_str + ", .cluster = " + cluster_str + " }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
