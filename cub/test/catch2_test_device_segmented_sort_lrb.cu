// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Focused checks for capacity mapping, ID partitioning, and the internal segmented sorting path.

#include <cub/device/dispatch/dispatch_segmented_sort_lrb.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_sort_group_merge.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/device_and_stream.h>
#include <c2h/extended_types.h>

namespace capacity    = cub::detail::segmented_sort_lrb;
constexpr int sm90_cc = cuda::compute_capability{9, 0}.get();
using sort_orders     = c2h::enum_type_list<cub::SortOrder, cub::SortOrder::Ascending, cub::SortOrder::Descending>;

// Exercise host/device projections with architecture-dependent private settings.
template <typename Key>
struct test_policy_selector
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const
  {
    auto policy                                   = capacity::policy_selector<Key>{}(cc);
    policy.partition.threads_per_block            = cc >= cuda::compute_capability{10, 0} ? 128 : 256;
    policy.group_merge.warp.min_items_per_thread  = cc >= cuda::compute_capability{10, 0} ? 10 : 9;
    policy.group_merge.large.grid_size_multiplier = 1;
    return policy;
  }
};

// Irregular capacities exercise bin selection independently of rectangular tuning.
struct irregular_expansion
{
  using capacities = capacity::capacity_list<36, 80, 144>;
  template <int Bin>
  using shape_for_bin = cuda::std::tuple_element_t<
    Bin,
    cuda::std::tuple<capacity::bin_shape<4, 9>, capacity::bin_shape<8, 10>, capacity::bin_shape<16, 9>>>;
};

// Check generic bounds, irregular configuration mapping, overflow IDs, and empty-workspace reuse.
CUB_TEST("Capacity partition accepts arbitrary bounds without sort tuning", "[segmented][sort][device]", CUB_SMALL)
{
  for (int bin_idx = 0; bin_idx < 3; ++bin_idx)
  {
    const auto config = capacity::lookup_bin_config<irregular_expansion>(bin_idx);
    REQUIRE(config.threads_per_segment == (4 << bin_idx));
    REQUIRE(config.items_per_thread == (bin_idx == 1 ? 10 : 9));
  }
  using policies     = test_policy_selector<int>;
  using kernels      = capacity::group_merge_sort_kernels_t<int, policies>;
  using sm90_policy  = cub::detail::policy_getter<policies, cuda::compute_capability{9, 0}.get()>;
  using sm100_policy = cub::detail::policy_getter<policies, cuda::compute_capability{10, 0}.get()>;
  static_assert(sm90_policy{}().partition.threads_per_block == 256);
  static_assert(sm100_policy{}().partition.threads_per_block == 128);
  static_assert(kernels::capacities_t<sm90_policy>::size == 77);
  static_assert(kernels::capacities_t<sm100_policy>::size == 71);

  using capacities = capacity::capacity_list<3, 10, 21>;
  static_assert(capacities::first_fit(3) == 0 && capacities::first_fit(4) == 1);
  static_assert(capacities::first_fit(21) == 2 && capacities::first_fit(22) == 3);
  const c2h::host_vector<int> begins{5, 7, 9, 20, 30, 40, 50, 60, 90};
  const c2h::host_vector<int> ends{4, 7, 10, 23, 34, 50, 61, 81, 112};
  c2h::device_vector<int> d_begins = begins;
  c2h::device_vector<int> d_ends   = ends;
  capacity::partition_result result;
  size_t bytes   = 0;
  const auto run = [&](void* storage, unsigned count) {
    return capacity::dispatch_partition<capacities>(
      storage, bytes, thrust::raw_pointer_cast(d_begins.data()), thrust::raw_pointer_cast(d_ends.data()), count, result);
  };
  REQUIRE(run(nullptr, static_cast<unsigned>(begins.size())) == cudaSuccess);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data()), static_cast<unsigned>(begins.size())) == cudaSuccess);
  c2h::host_vector<unsigned> offsets(capacities::size + 2);
  REQUIRE(cudaMemcpy(offsets.data(), result.bin_offsets, offsets.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
          == cudaSuccess);
  REQUIRE(offsets == c2h::host_vector<unsigned>{0, 2, 4, 6, 7});
  c2h::host_vector<unsigned> ids(offsets.back());
  REQUIRE(
    cudaMemcpy(ids.data(), result.segment_ids, ids.size() * sizeof(unsigned), cudaMemcpyDeviceToHost) == cudaSuccess);
  for (int bin_idx = 0; bin_idx <= capacities::size; ++bin_idx)
  {
    for (unsigned i = offsets[bin_idx]; i < offsets[bin_idx + 1]; ++i)
    {
      REQUIRE(capacities::first_fit(ends[ids[i]] - begins[ids[i]]) == bin_idx);
    }
  }
  std::sort(ids.begin(), ids.end());
  REQUIRE(ids == c2h::host_vector<unsigned>{2, 3, 4, 5, 6, 7, 8});
  // Reuse the same workspace with no segments; every range must become empty.
  REQUIRE(run(thrust::raw_pointer_cast(storage.data()), 0) == cudaSuccess);
  REQUIRE(cudaMemcpy(offsets.data(), result.bin_offsets, offsets.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
          == cudaSuccess);
  REQUIRE(offsets == c2h::host_vector<unsigned>(capacities::size + 2, 0));
}

// Retry one sorting kernel with a reduced grid and check that it restores exactly its segment ranges.
template <int KernelIndex, cub::SortOrder Order, typename Key>
static void check_kernel_retry(
  capacity::partition_result bins,
  const c2h::host_vector<long long>& begins,
  const c2h::host_vector<long long>& ends,
  const c2h::host_vector<Key>& expected,
  long long* d_begins,
  long long* d_ends,
  const Key* d_in,
  c2h::device_vector<Key>& d_out,
  cudaStream_t stream)
{
  using kernels_t           = capacity::group_merge_sort_kernels_t<Key>;
  using sort_policy_t       = cub::detail::policy_getter<capacity::policy_selector<Key>, sm90_cc>;
  using capacities          = typename kernels_t::template capacities_t<sort_policy_t>;
  using kernel_t            = typename kernels_t::template kernel_t<KernelIndex>;
  using policy_getter_t     = cub::detail::policy_getter<typename kernel_t::policy_selector, sm90_cc>;
  using kernel_capacities_t = typename kernel_t::template capacities_t<policy_getter_t>;
  constexpr int first_bin   = kernels_t::template kernel_bin_begin_idx<sort_policy_t>(KernelIndex);
  constexpr int lower_bound = first_bin ? capacities::bounds[static_cast<size_t>(first_bin - 1)] : 0;
  auto retry                = expected;
  for (size_t segment = 0; segment < begins.size(); ++segment)
  {
    const auto length = ends[segment] - begins[segment];
    if (length > lower_bound && length <= kernel_capacities_t::bounds.back())
    {
      std::fill(retry.begin() + begins[segment], retry.begin() + ends[segment], Key{-99});
    }
  }
  d_out                     = retry;
  int first_radix_bin       = kernel_capacities_t::size;
  size_t dynamic_smem_bytes = 0;
  REQUIRE(capacity::configure_sort_kernel<kernel_t, Order, Key, long long*, long long*>(
            cub::detail::TripleChevronFactory{}, policy_getter_t{}, 0, first_radix_bin, dynamic_smem_bytes)
          == cudaSuccess);
  // Every architecture from SM75 provides the scratch for all bins of these key types.
  REQUIRE(first_radix_bin == kernel_capacities_t::size);
  REQUIRE(
    capacity::launch_sort_kernel<kernel_t, Order>(
      {bins.bin_offsets + first_bin, bins.segment_ids},
      d_begins,
      d_ends,
      d_in,
      thrust::raw_pointer_cast(d_out.data()),
      1,
      dynamic_smem_bytes,
      stream,
      cub::detail::TripleChevronFactory{},
      policy_getter_t{})
    == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(c2h::host_vector<Key>(d_out) == expected);
}

template <cub::SortOrder Order, typename... Args>
static void check_kernel_retries(Args&&... args)
{
  check_kernel_retry<0, Order>(args...);
  check_kernel_retry<1, Order>(args...);
  check_kernel_retry<2, Order>(args...);
}

// Exercise capacity boundaries and all launch groups, including repeated work and radix overflow.
CUB_TEST("Capacity sort reconstructs work prefixes in each CTA",
         "[segmented][sort][device]",
         CUB_SMALL,
         c2h::type_list<int, double>,
         sort_orders)
{
  using key_type   = c2h::get<0, TestType>;
  using order_t    = c2h::get<1, TestType>;
  using compare_op = std::conditional_t<order_t::value == cub::SortOrder::Ascending, std::less<>, std::greater<>>;
  using kernels_t  = capacity::group_merge_sort_kernels_t<key_type>;
  using capacities =
    typename kernels_t::template capacities_t<cub::detail::policy_getter<capacity::policy_selector<key_type>, sm90_cc>>;
  using warp_kernel_t        = typename kernels_t::template kernel_t<0>;
  using warp_policy_getter_t = cub::detail::policy_getter<typename warp_kernel_t::policy_selector, sm90_cc>;
  using warp_expansion       = typename warp_kernel_t::template expansion_t<warp_policy_getter_t>;
  const int bin_idx          = warp_expansion::capacities::first_fit(37);
  const auto config          = capacity::lookup_bin_config<warp_expansion>(bin_idx);
  REQUIRE(config.threads_per_segment == 4);
  REQUIRE(config.items_per_thread == 10);
  std::vector<int> lengths{0, 1};
  for (const int bound : capacities::bounds)
  {
    for (const int delta : {-1, 0, 1})
    {
      lengths.push_back(bound + delta);
    }
  }
  // A partially filled final group, many work iterations, and absent bins.
  lengths.insert(lengths.end(), 4097, warp_expansion::capacities::bounds.back());
  using small_kernel_t        = typename kernels_t::template kernel_t<1>;
  using small_policy_getter_t = cub::detail::policy_getter<typename small_kernel_t::policy_selector, sm90_cc>;
  using small_capacities      = typename small_kernel_t::template capacities_t<small_policy_getter_t>;
  lengths.insert(lengths.end(), 1000, small_capacities::bounds.back());
  lengths.insert(lengths.end(), 7, capacities::bounds.back() - 1);
  c2h::host_vector<long long> begins;
  c2h::host_vector<long long> ends;
  c2h::host_vector<key_type> input;
  c2h::host_vector<key_type> expected;
  std::mt19937 random{12345};
  std::uniform_int_distribution<int> random_key{-100000, 100000};
  for (size_t segment = 0; segment < lengths.size(); ++segment)
  {
    const int length = lengths[segment];
    // Gaps also verify that only each requested range is written.
    input.push_back(key_type{-99});
    begins.push_back(input.size());
    for (int i = 0; i < length; ++i)
    {
      // Alternate random, duplicate-heavy, and descending inputs, including negative doubles.
      const int value = segment % 3 == 0 ? random_key(random)
                      : segment % 3 == 1 ? random_key(random) % 7
                                         : ((length - i) % 257) - 128;
      input.push_back(static_cast<key_type>(value) / key_type{4});
    }
    ends.push_back(input.size());
  }
  expected.assign(input.size(), key_type{-99});
  for (size_t segment = 0; segment < lengths.size(); ++segment)
  {
    std::copy(input.begin() + begins[segment], input.begin() + ends[segment], expected.begin() + begins[segment]);
    std::stable_sort(expected.begin() + begins[segment], expected.begin() + ends[segment], compare_op{});
  }
  c2h::device_vector<key_type> d_in = input;
  c2h::device_vector<key_type> d_out(input.size(), key_type{-99});
  c2h::device_vector<long long> d_begins = begins;
  c2h::device_vector<long long> d_ends   = ends;
  capacity::partition_result result;
  unsigned num_segments     = static_cast<unsigned>(lengths.size());
  size_t bytes              = 0;
  const auto stream_owner   = c2h::make_current_device_stream();
  const cudaStream_t stream = stream_owner.get();
  const auto run            = [&](void* storage) {
    return capacity::dispatch<order_t::value>(
      storage,
      bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      num_segments,
      static_cast<cuda::std::int64_t>(input.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result,
      stream);
  };
  REQUIRE(run(nullptr) == cudaSuccess);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(c2h::host_vector<key_type>(d_out) == expected);
  c2h::host_vector<unsigned> offsets(capacities::size + 2);
  REQUIRE(cudaMemcpy(offsets.data(), result.bin_offsets, offsets.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
          == cudaSuccess);
  REQUIRE(offsets.back() - offsets[capacities::size] == 1);
  REQUIRE(c2h::host_vector<key_type>(d_in) == input);
  // Force scratch reuse and cross-bin work iterations independently in every sorting kernel.
  check_kernel_retries<order_t::value>(
    result,
    begins,
    ends,
    expected,
    thrust::raw_pointer_cast(d_begins.data()),
    thrust::raw_pointer_cast(d_ends.data()),
    thrust::raw_pointer_cast(d_in.data()),
    d_out,
    stream);
  // A different private aggregate must drive matching partition and sorting settings on both sides.
  thrust::fill(d_out.begin(), d_out.end(), key_type{-99});
  const auto run_custom = [&](void* workspace) {
    return capacity::dispatch<order_t::value,
                              key_type,
                              long long*,
                              long long*,
                              cub::detail::TripleChevronFactory,
                              test_policy_selector<key_type>>(
      workspace,
      bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      static_cast<unsigned>(lengths.size()),
      static_cast<cuda::std::int64_t>(input.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result,
      stream);
  };
  REQUIRE(run_custom(nullptr) == cudaSuccess);
  storage.resize(bytes);
  REQUIRE(run_custom(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(c2h::host_vector<key_type>(d_out) == expected);
  // Restore the default workspace size before testing default-policy reuse.
  REQUIRE(run(nullptr) == cudaSuccess);
  storage.resize(bytes);
  // Prefixes and scatter cursors must reset on a subsequent invocation.
  thrust::fill(d_out.begin(), d_out.end(), key_type{-99});
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(c2h::host_vector<key_type>(d_out) == expected);

  // Sort the same mix of bounded and overflow segments starting in buffer 1.
  cub::DoubleBuffer<key_type> keys(thrust::raw_pointer_cast(d_out.data()), thrust::raw_pointer_cast(d_in.data()));
  keys.selector          = 1;
  size_t buffer_bytes    = 0;
  const auto run_buffers = [&](void* workspace) {
    return capacity::dispatch<order_t::value>(
      workspace,
      buffer_bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      static_cast<unsigned>(lengths.size()),
      static_cast<cuda::std::int64_t>(input.size()),
      keys,
      true,
      result,
      stream);
  };
  REQUIRE(run_buffers(nullptr) == cudaSuccess);
  REQUIRE(keys.selector == 1);
  REQUIRE(buffer_bytes < bytes);
  c2h::device_vector<unsigned char> buffer_storage(buffer_bytes);
  thrust::fill(d_out.begin(), d_out.end(), key_type{-99});
  for (int iteration = 0; iteration < 2; ++iteration)
  {
    REQUIRE(run_buffers(thrust::raw_pointer_cast(buffer_storage.data())) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE(c2h::host_vector<key_type>(keys.selector ? d_in : d_out) == expected);
  }

  // An empty sort launches nothing, keeps the keys, and resets the partition views.
  num_segments = 0;
  thrust::fill(d_out.begin(), d_out.end(), key_type{-99});
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(result.bin_offsets == nullptr);
  REQUIRE(result.segment_ids == nullptr);
  REQUIRE(c2h::host_vector<key_type>(d_out) == c2h::host_vector<key_type>(input.size(), key_type{-99}));
}

CUB_TEST("LRB partition storage is capped at one window", "[segmented][sort][device]", CUB_SMALL)
{
  capacity::partition_result result;
  size_t bytes     = 0;
  int* ptr         = nullptr;
  const auto query = [&](std::int64_t num_segments) {
    return capacity::dispatch<cub::SortOrder::Ascending>(nullptr, bytes, ptr, ptr, num_segments, 1, ptr, ptr, result);
  };
  constexpr std::int64_t int_max  = std::numeric_limits<int>::max();
  constexpr std::int64_t uint_max = std::numeric_limits<unsigned>::max();
  REQUIRE(query(-1) == cudaErrorInvalidValue);
  REQUIRE(query(int_max - 1) == cudaSuccess);
  const auto below_limit = bytes;
  REQUIRE(query(int_max) == cudaSuccess);
  const auto at_limit = bytes;
  REQUIRE(at_limit >= below_limit);
  REQUIRE(at_limit >= sizeof(unsigned) * static_cast<size_t>(int_max));
  for (const auto count : {int_max + 1, uint_max - 1, uint_max, uint_max + 1, std::numeric_limits<std::int64_t>::max()})
  {
    CAPTURE(count);
    REQUIRE(query(count) == cudaSuccess);
    REQUIRE(bytes == at_limit);
  }

  // An empty input never fills the ID queue, so its query must not reserve a full window of IDs.
  size_t empty_bytes = 0;
  REQUIRE(
    capacity::dispatch<cub::SortOrder::Ascending>(nullptr, empty_bytes, ptr, ptr, uint_max + 1, 0, ptr, ptr, result)
    == cudaSuccess);
  REQUIRE(empty_bytes < sizeof(unsigned) * static_cast<size_t>(int_max));
}

CUB_TEST("LRB reuses partition storage across segment windows",
         "[segmented][sort][device]",
         CUB_SMALL,
         c2h::type_list<std::uint16_t, std::uint32_t>,
         c2h::enum_type_list<cub::SortOrder, cub::SortOrder::Ascending, cub::SortOrder::Descending>)
{
  using key_t      = c2h::get<0, TestType>;
  using order_t    = c2h::get<1, TestType>;
  using compare_op = std::conditional_t<order_t::value == cub::SortOrder::Ascending, std::less<>, std::greater<>>;

  constexpr int window_size = 4;
  // Two mixed windows, an empty window, and a partial window with both sort paths.
  const std::vector<int> lengths{0, 16001, 2, 0, 3, 0, 16000, 1, 0, 0, 0, 0, 5, 16004};
  c2h::host_vector<int> begins;
  c2h::host_vector<int> ends;
  c2h::host_vector<key_t> input;
  for (const auto length : lengths)
  {
    input.push_back(17); // Gap between segments.
    begins.push_back(static_cast<int>(input.size()));
    for (int i = 0; i < length; ++i)
    {
      // Full-width keys make every radix pass change the order, so a wrong final buffer is visible.
      input.push_back(static_cast<key_t>(static_cast<std::uint32_t>(i) * 2654435761u));
    }
    ends.push_back(static_cast<int>(input.size()));
  }
  auto expected = input;
  for (size_t i = 0; i < lengths.size(); ++i)
  {
    std::sort(expected.begin() + begins[i], expected.begin() + ends[i], compare_op{});
  }

  const bool overwrite              = GENERATE(false, true);
  const int initial_selector        = GENERATE(0, 1);
  c2h::device_vector<int> d_begins  = begins;
  c2h::device_vector<int> d_ends    = ends;
  c2h::device_vector<key_t> d_input = input;
  c2h::device_vector<key_t> d_alternate(input.size(), key_t{17});
  auto* in        = thrust::raw_pointer_cast(d_input.data());
  auto* alternate = thrust::raw_pointer_cast(d_alternate.data());
  cub::DoubleBuffer<key_t> keys(initial_selector ? alternate : in, initial_selector ? in : alternate);
  keys.selector = initial_selector;
  capacity::partition_result result;
  size_t bytes            = 0;
  const auto stream_owner = c2h::make_current_device_stream();
  const auto run          = [&](void* storage) {
    return capacity::dispatch<order_t::value>(
      storage,
      bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      static_cast<std::int64_t>(lengths.size()),
      static_cast<std::int64_t>(input.size()),
      keys,
      overwrite,
      result,
      stream_owner.get(),
      cub::detail::TripleChevronFactory{},
      window_size);
  };
  REQUIRE(run(nullptr) == cudaSuccess);
  REQUIRE(keys.selector == initial_selector);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream_owner.get()) == cudaSuccess);
  const auto& output = keys.Current() == in ? d_input : d_alternate;
  REQUIRE(c2h::host_vector<key_t>(output) == expected);
  if (!overwrite)
  {
    REQUIRE(keys.Current() == alternate);
    REQUIRE(c2h::host_vector<key_t>(d_input) == input);
  }

  // The final window has one bounded segment followed by one overflow segment.
  unsigned ids[2]{};
  REQUIRE(cudaMemcpy(ids, result.segment_ids, sizeof(ids), cudaMemcpyDeviceToHost) == cudaSuccess);
  REQUIRE(ids[0] == 0);
  REQUIRE(ids[1] == 1);
}

// Report at most max_bytes of dynamic shared memory for each kernel, like a device with a lower limit. Check that no
// launch requests more, and record the largest request.
struct capped_smem_factory : cub::detail::TripleChevronFactory
{
  int max_bytes = std::numeric_limits<int>::max();
  // Dispatch copies the factory, so the record lives outside it.
  std::size_t* largest_request = nullptr;

  template <typename Kernel>
  cudaError_t max_dynamic_smem_size_for(int& max_dynamic_smem_size, Kernel kernel)
  {
    const auto error      = cub::detail::TripleChevronFactory::max_dynamic_smem_size_for(max_dynamic_smem_size, kernel);
    max_dynamic_smem_size = (std::min) (max_dynamic_smem_size, max_bytes);
    return error;
  }

  auto operator()(dim3 grid, dim3 block, std::size_t shared_mem, cudaStream_t stream) const
  {
    REQUIRE(shared_mem <= static_cast<std::size_t>(max_bytes));
    *largest_request = (std::max) (*largest_request, shared_mem);
    return cub::detail::TripleChevronFactory::operator()(grid, block, shared_mem, stream);
  }
};

// Shared memory that a block-wide GroupMerge kernel needs for bins of up to items_per_thread items per thread.
template <typename Key>
constexpr int block_scratch_bytes(int threads_per_block, int items_per_thread)
{
  return int{sizeof(Key)} * ((threads_per_block * items_per_thread) + 1);
}

// Budgets: the device's own, and the exact large-kernel requests for 12 and 14 items per thread. Every device provides
// 48 KB per block. So only wider keys can keep just the first large bin, lose the large kernel, or lose every
// GroupMerge kernel, which happens one byte below the warp request.
template <typename Key>
std::vector<int> smem_budgets(int large_threads, int min_ipt, int warp_request)
{
  std::vector<int> budgets{std::numeric_limits<int>::max(),
                           block_scratch_bytes<Key>(large_threads, 12),
                           block_scratch_bytes<Key>(large_threads, 14)};
  const int first_bin_request = block_scratch_bytes<Key>(large_threads, min_ipt);
  if (first_bin_request >= 48 * 1024)
  {
    budgets.insert(budgets.end(), {first_bin_request, first_bin_request - 1, warp_request - 1});
  }
  return budgets;
}

// The large kernel needs the most shared memory, and wider keys need more than some devices provide.
#if TEST_INT128()
using smem_budget_key_types = c2h::type_list<std::uint32_t, std::int64_t, __int128_t>;
#else // ^^^ TEST_INT128() ^^^ / vvv !TEST_INT128() vvv
using smem_budget_key_types = c2h::type_list<std::uint32_t, std::int64_t>;
#endif // !TEST_INT128()

// A device may not provide the scratch for every bin. Radix must then sort the first such bin and every later bin.
CUB_TEST("LRB leaves bins above the shared-memory budget to radix",
         "[segmented][sort][device]",
         CUB_SMALL,
         smem_budget_key_types,
         sort_orders)
{
  using key_type        = c2h::get<0, TestType>;
  using order_t         = c2h::get<1, TestType>;
  using compare_op      = std::conditional_t<order_t::value == cub::SortOrder::Ascending, std::less<>, std::greater<>>;
  using kernels_t       = capacity::group_merge_sort_kernels_t<key_type>;
  using policy_getter_t = cub::detail::policy_getter<capacity::policy_selector<key_type>, sm90_cc>;
  using capacities      = typename kernels_t::template capacities_t<policy_getter_t>;
  using warp_kernel_t   = typename kernels_t::template kernel_t<0>;
  constexpr auto warp_policy     = cub::detail::policy_getter<typename warp_kernel_t::policy_selector, sm90_cc>{}();
  constexpr int large_kernel_idx = kernels_t::size - 1;
  using large_kernel_t           = typename kernels_t::template kernel_t<large_kernel_idx>;
  constexpr auto large_policy    = cub::detail::policy_getter<typename large_kernel_t::policy_selector, sm90_cc>{}();
  constexpr int first_large_bin  = kernels_t::template kernel_bin_begin_idx<policy_getter_t>(large_kernel_idx);
  constexpr int min_ipt          = large_policy.min_items_per_thread;
  constexpr int max_ipt          = large_policy.max_items_per_thread;
  constexpr int large_threads    = large_policy.threads_per_block;
  // Each warp has its own keys for the largest items per thread, plus one prefetch slot.
  constexpr int warp_request =
    int{sizeof(key_type)}
    * ((warp_policy.threads_per_block * warp_policy.max_items_per_thread) + (warp_policy.threads_per_block / 32));

  const auto budgets   = smem_budgets<key_type>(large_threads, min_ipt, warp_request);
  const int max_bytes  = GENERATE_COPY(from_range(budgets));
  const bool overwrite = GENERATE(false, true);
  // One window, and windows of 16 segments: each window needs its own offset update.
  const int window_size       = GENERATE(std::numeric_limits<int>::max(), 16);
  std::size_t largest_request = 0;
  capped_smem_factory factory;
  factory.max_bytes       = max_bytes;
  factory.largest_request = &largest_request;

  // The first bin that does not fit follows from the budgets that dispatch sees. Without the warp scratch no
  // GroupMerge kernel runs. With it, the small_block scratch also fits, and the large kernel decides.
  int warp_budget  = 0;
  int large_budget = 0;
  REQUIRE(factory.max_dynamic_smem_size_for(
            warp_budget, capacity::sort_kernel<warp_kernel_t, order_t::value, key_type, long long*, long long*>)
          == cudaSuccess);
  REQUIRE(factory.max_dynamic_smem_size_for(
            large_budget, capacity::sort_kernel<large_kernel_t, order_t::value, key_type, long long*, long long*>)
          == cudaSuccess);
  const int fitting_ipt = (std::min) (max_ipt, ((large_budget / int{sizeof(key_type)}) - 1) / large_threads);
  const int first_radix_bin =
    warp_budget < warp_request ? 0
    : fitting_ipt == max_ipt   ? int{capacities::size}
    : fitting_ipt < min_ipt
      ? first_large_bin
      : first_large_bin + (fitting_ipt - min_ipt + 1);
  const int longest_merge_length = first_radix_bin ? capacities::bounds[static_cast<size_t>(first_radix_bin - 1)] : 0;
  CAPTURE(c2h::type_name<key_type>(),
          max_bytes,
          overwrite,
          window_size,
          warp_budget,
          large_budget,
          first_radix_bin,
          longest_merge_length);

  // Cover each large-kernel boundary, several segments per large bin, and segments that overflow on any device.
  std::vector<int> lengths{0, 1, 37};
  for (int bin = first_large_bin - 1; bin < capacities::size; ++bin)
  {
    const int bound = capacities::bounds[static_cast<size_t>(bin)];
    lengths.insert(lengths.end(), {bound - 1, bound, bound + 1, bound - 7, bound - 7});
  }
  lengths.push_back((2 * capacities::bounds.back()) + 5);

  c2h::host_vector<long long> begins;
  c2h::host_vector<long long> ends;
  c2h::host_vector<key_type> input;
  std::mt19937_64 random{12345};
  for (const int length : lengths)
  {
    input.push_back(key_type{17}); // Gap between segments.
    begins.push_back(static_cast<long long>(input.size()));
    for (int i = 0; i < length; ++i)
    {
      // Random bits in every byte make each radix pass and the sign change the order.
      const std::uint64_t words[2]{random(), random()};
      key_type key{};
      std::memcpy(&key, words, sizeof(key_type));
      input.push_back(key);
    }
    ends.push_back(static_cast<long long>(input.size()));
  }
  auto expected = input;
  for (size_t segment = 0; segment < lengths.size(); ++segment)
  {
    std::sort(expected.begin() + begins[segment], expected.begin() + ends[segment], compare_op{});
  }

  c2h::device_vector<long long> d_begins = begins;
  c2h::device_vector<long long> d_ends   = ends;
  c2h::device_vector<key_type> d_input   = input;
  c2h::device_vector<key_type> d_alternate(input.size(), key_type{17});
  auto* in        = thrust::raw_pointer_cast(d_input.data());
  auto* alternate = thrust::raw_pointer_cast(d_alternate.data());
  cub::DoubleBuffer<key_type> keys(in, alternate);
  capacity::partition_result result;
  size_t bytes            = 0;
  const auto stream_owner = c2h::make_current_device_stream();
  const auto run          = [&](void* storage) {
    return capacity::dispatch<order_t::value>(
      storage,
      bytes,
      thrust::raw_pointer_cast(d_begins.data()),
      thrust::raw_pointer_cast(d_ends.data()),
      static_cast<std::int64_t>(lengths.size()),
      static_cast<std::int64_t>(input.size()),
      keys,
      overwrite,
      result,
      stream_owner.get(),
      factory,
      window_size);
  };
  REQUIRE(run(nullptr) == cudaSuccess);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream_owner.get()) == cudaSuccess);

  // Report the position of a wrong key, not the keys: the buffers are long, and Catch2 cannot print 128-bit keys.
  const c2h::host_vector<key_type> output(keys.Current() == in ? d_input : d_alternate);
  const auto first_mismatch = std::mismatch(output.begin(), output.end(), expected.begin()).first - output.begin();
  const auto mismatch_segment =
    std::upper_bound(ends.begin(), ends.end(), static_cast<long long>(first_mismatch)) - ends.begin();
  CAPTURE(first_mismatch, mismatch_segment);
  REQUIRE(static_cast<size_t>(first_mismatch) == output.size());
  if (!overwrite)
  {
    REQUIRE(keys.Current() == alternate);
    REQUIRE((c2h::host_vector<key_type>(d_input) == input));
  }

  // The largest launch is the large kernel with exactly the scratch for the bins that it still sorts. Without the warp
  // scratch, no GroupMerge kernel is launched.
  if (first_radix_bin == 0)
  {
    REQUIRE(largest_request == 0);
  }
  else if (fitting_ipt >= min_ipt)
  {
    REQUIRE(largest_request == static_cast<size_t>(block_scratch_bytes<key_type>(large_threads, fitting_ipt)));
  }

  // The partition views describe the last window. GroupMerge sees every bin from the first one that does not fit as
  // empty. Radix receives their segments together with the overflow segments, and the earlier bins keep theirs.
  c2h::host_vector<unsigned> offsets(capacities::size + 2);
  REQUIRE(cudaMemcpy(offsets.data(), result.bin_offsets, offsets.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)
          == cudaSuccess);
  const size_t window     = static_cast<size_t>(window_size);
  const auto window_begin = lengths.begin() + static_cast<std::ptrdiff_t>(((lengths.size() - 1) / window) * window);
  const auto num_nonempty = static_cast<unsigned>(std::count_if(window_begin, lengths.end(), [](int length) {
    return length > 0;
  }));
  const auto num_radix    = static_cast<unsigned>(std::count_if(window_begin, lengths.end(), [&](int length) {
    return length > longest_merge_length;
  }));
  for (int bin = first_radix_bin; bin < capacities::size; ++bin)
  {
    REQUIRE(offsets[static_cast<size_t>(bin)] == offsets[static_cast<size_t>(bin) + 1]);
  }
  REQUIRE(offsets.back() - offsets[capacities::size] == num_radix);
  REQUIRE(offsets[static_cast<size_t>(first_radix_bin)] == num_nonempty - num_radix);
}

// Check supported floating-point comparisons without imposing radix-sort signed-zero ordering.
CUB_TEST("Capacity sort orders infinities and treats signed zeros as equivalent",
         "[segmented][sort][device]",
         CUB_SMALL,
         c2h::type_list<float, double>,
         sort_orders)
{
  using key_type          = c2h::get<0, TestType>;
  using order_t           = c2h::get<1, TestType>;
  const key_type infinity = std::numeric_limits<key_type>::infinity();
  const c2h::host_vector<key_type> input{infinity, -key_type{0}, 3, -infinity, key_type{0}, -7, -1, 1};
  const c2h::host_vector<key_type> expected =
    order_t::value == cub::SortOrder::Ascending
      ? c2h::host_vector<key_type>{-infinity, -7, -1, 0, 0, 1, 3, infinity}
      : c2h::host_vector<key_type>{infinity, 3, 1, 0, 0, -1, -7, -infinity};
  c2h::device_vector<key_type> d_in = input;
  c2h::device_vector<key_type> d_out(input.size());
  c2h::device_vector<int> d_offsets = c2h::host_vector<int>{0, static_cast<int>(input.size())};
  const auto stream_owner           = c2h::make_current_device_stream();
  const cudaStream_t stream         = stream_owner.get();
  capacity::partition_result result;
  size_t bytes   = 0;
  const auto run = [&](void* storage) {
    const auto* offsets = thrust::raw_pointer_cast(d_offsets.data());
    return capacity::dispatch<order_t::value>(
      storage,
      bytes,
      offsets,
      offsets + 1,
      1,
      static_cast<cuda::std::int64_t>(input.size()),
      thrust::raw_pointer_cast(d_in.data()),
      thrust::raw_pointer_cast(d_out.data()),
      result,
      stream);
  };
  REQUIRE(run(nullptr) == cudaSuccess);
  c2h::device_vector<unsigned char> storage(bytes);
  REQUIRE(run(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  const c2h::host_vector<key_type> output = d_out;
  REQUIRE(output == expected);
  // Both zero signs are preserved and adjacent; their relative order is unspecified.
  REQUIRE(std::signbit(output[3]) != std::signbit(output[4]));
}
