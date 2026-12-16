// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/util_arch.cuh>
#include <cub/warp/warp_reduce.cuh>

#include <thrust/memory.h>

#include <cuda/functional>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include <cstdint>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/custom_type.h>
#include <c2h/vector_generators.h>

template <int LogicalWarpThreads, int TotalWarps, typename T, typename ActionT>
__global__ void warp_reduce_kernel(T* in, T* out, ActionT action)
{
  using warp_reduce_t = cub::WarpReduce<T, LogicalWarpThreads>;
  using storage_t     = typename warp_reduce_t::TempStorage;

  __shared__ storage_t storage[TotalWarps];

  const int tid = static_cast<int>(threadIdx.x);

  // Get warp index
  const int warp_id = tid / LogicalWarpThreads;

  // Load data
  T thread_data = in[tid];
  // Instantiate and run warp reduction
  warp_reduce_t warp_reduce(storage[warp_id]);
  const auto result = action(tid, warp_reduce, thread_data);

  // Write warp aggregate
  out[tid] = result;
}

/**
 * @brief Delegate wrapper for WarpReduce::TailSegmentedSum
 */
template <typename T>
struct warp_seg_sum_tail_t
{
  uint8_t* d_flags;
  template <int LogicalWarpThreads>
  __device__ T operator()(int linear_tid, cub::WarpReduce<T, LogicalWarpThreads>& warp_reduce, T& thread_data) const
  {
    const bool has_agg = (linear_tid % LogicalWarpThreads == 0) || ((linear_tid == 0) ? 0 : d_flags[linear_tid - 1]);
    const auto result  = warp_reduce.TailSegmentedSum(thread_data, d_flags[linear_tid]);
    return has_agg ? result : thread_data;
  }
};

/**
 * @brief Delegate wrapper for WarpReduce::HeadSegmentedSum
 */
template <typename T>
struct warp_seg_sum_head_t
{
  uint8_t* d_flags;
  template <int LogicalWarpThreads>
  __device__ T operator()(int linear_tid, cub::WarpReduce<T, LogicalWarpThreads>& warp_reduce, T& thread_data) const
  {
    const bool has_agg = ((linear_tid % LogicalWarpThreads == 0) || d_flags[linear_tid]);
    const auto result  = warp_reduce.HeadSegmentedSum(thread_data, d_flags[linear_tid]);
    return has_agg ? result : thread_data;
  }
};

/**
 * @brief Delegate wrapper for WarpReduce::TailSegmentedReduce
 */
template <typename T, typename ReductionOpT>
struct warp_seg_reduce_tail_t
{
  uint8_t* d_flags;
  ReductionOpT reduction_op;
  template <int LogicalWarpThreads>
  __device__ T operator()(int linear_tid, cub::WarpReduce<T, LogicalWarpThreads>& warp_reduce, T& thread_data) const
  {
    const bool has_agg = (linear_tid % LogicalWarpThreads == 0) || ((linear_tid == 0) ? 0 : d_flags[linear_tid - 1]);
    const auto result  = warp_reduce.TailSegmentedReduce(thread_data, d_flags[linear_tid], reduction_op);
    return has_agg ? result : thread_data;
  }
};

/**
 * @brief Delegate wrapper for WarpReduce::HeadSegmentedReduce
 */
template <typename T, typename ReductionOpT>
struct warp_seg_reduce_head_t
{
  uint8_t* d_flags;
  ReductionOpT reduction_op;
  template <int LogicalWarpThreads>
  __device__ T operator()(int linear_tid, cub::WarpReduce<T, LogicalWarpThreads>& warp_reduce, T& thread_data) const
  {
    const bool has_agg = ((linear_tid % LogicalWarpThreads == 0) || d_flags[linear_tid]);
    const auto result  = warp_reduce.HeadSegmentedReduce(thread_data, d_flags[linear_tid], reduction_op);
    return has_agg ? result : thread_data;
  }
};

/**
 * @brief Dispatch helper function
 */
template <int LogicalWarpThreads, int TotalWarps, typename T, typename ActionT>
void warp_reduce(c2h::device_vector<T>& in, c2h::device_vector<T>& out, ActionT action)
{
  warp_reduce_kernel<LogicalWarpThreads, TotalWarps, T, ActionT><<<1, LogicalWarpThreads * TotalWarps>>>(
    thrust::raw_pointer_cast(in.data()), thrust::raw_pointer_cast(out.data()), action);

  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

/**
 * @brief Compares the results returned from system under test against the expected results.
 */
template <typename T, cuda::std::enable_if_t<cuda::std::is_floating_point_v<T>, int> = 0>
void verify_results(const c2h::host_vector<T>& expected_data, const c2h::device_vector<T>& test_results)
{
  REQUIRE_APPROX_EQ(expected_data, test_results);
}

/**
 * @brief Compares the results returned from system under test against the expected results.
 */
template <typename T, cuda::std::enable_if_t<!cuda::std::is_floating_point_v<T>, int> = 0>
void verify_results(const c2h::host_vector<T>& expected_data, const c2h::device_vector<T>& test_results)
{
  REQUIRE(expected_data == test_results);
}

enum class reduce_mode
{
  all,
  partial,
  head_flags,
  tail_flags,
};

template <typename InputItT, typename FlagInputItT, typename ReductionOp, typename ResultOutItT>
void compute_host_reference(
  reduce_mode mode,
  InputItT h_in,
  FlagInputItT h_flags,
  int warps,
  int logical_warp_threads,
  int valid_warp_threads,
  ReductionOp reduction_op,
  ResultOutItT h_data_out)
{
  // Accumulate segments (lane 0 of each warp is implicitly a segment head)
  for (int warp = 0; warp < warps; ++warp)
  {
    const int warp_offset = warp * logical_warp_threads;
    int item_offset       = warp_offset + valid_warp_threads - 1;

    // Last item in warp
    auto head_aggregate = h_in[item_offset];
    auto tail_aggregate = h_in[item_offset];

    if (mode != reduce_mode::tail_flags && h_flags[item_offset])
    {
      h_data_out[item_offset] = head_aggregate;
    }
    item_offset--;

    // Work backwards
    while (item_offset >= warp_offset)
    {
      if (h_flags[item_offset + 1]) // NOLINT(bugprone-misplaced-widening-cast)
      {
        head_aggregate = h_in[item_offset];
      }
      else
      {
        head_aggregate = reduction_op(head_aggregate, h_in[item_offset]);
      }

      if (h_flags[item_offset])
      {
        if (mode == reduce_mode::head_flags)
        {
          h_data_out[item_offset] = head_aggregate;
        }
        else if (mode == reduce_mode::tail_flags)
        {
          h_data_out[item_offset + 1] = tail_aggregate; // NOLINT(bugprone-misplaced-widening-cast)
          tail_aggregate              = h_in[item_offset];
        }
      }
      else
      {
        tail_aggregate = reduction_op(tail_aggregate, h_in[item_offset]);
      }

      item_offset--;
    }

    // Record last segment aggregate
    if (mode == reduce_mode::tail_flags)
    {
      h_data_out[warp_offset] = tail_aggregate;
    }
    else
    {
      h_data_out[warp_offset] = head_aggregate;
    }
  }
}

// List of types to test
using custom_t =
  c2h::custom_type_t<c2h::accumulateable_t, c2h::equal_comparable_t, c2h::lexicographical_less_comparable_t>;
using full_type_list =
  c2h::type_list<std::uint8_t,
                 std::uint16_t,
                 std::int32_t,
                 std::int64_t,
                 custom_t,
#if _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4_16a,
#else // _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4,
#endif // _CCCL_CTK_AT_LEAST(13, 0)
                 uchar3,
                 short2>;

using builtin_type_list _CCCL_NODEBUG =
  c2h::type_list<uint8_t, int16_t, uint16_t, int32_t, uint32_t, int64_t, uint64_t, float, double>;

using min_max_ops _CCCL_NODEBUG = c2h::type_list<cuda::minimum<>, cuda::maximum<>>;

// Logical warp sizes to test
using logical_warp_threads = c2h::enum_type_list<int, 32, 16, 9, 7, 1>;

using segmented_modes = c2h::enum_type_list<reduce_mode, reduce_mode::head_flags, reduce_mode::tail_flags>;

template <int LogicalWarpThreads>
struct total_warps_t
{
private:
  static constexpr int max_warps      = 2;
  static constexpr bool is_arch_warp  = (LogicalWarpThreads == cub::detail::warp_threads);
  static constexpr bool is_pow_of_two = ((LogicalWarpThreads & (LogicalWarpThreads - 1)) == 0);
  static constexpr int total_warps    = (is_arch_warp || is_pow_of_two) ? max_warps : 1;

public:
  static constexpr int value()
  {
    return total_warps;
  }
};

template <typename TestType>
struct params_t
{
  using type = typename c2h::get<0, TestType>;

  static constexpr int logical_warp_threads = c2h::get<1, TestType>::value;
  static constexpr int total_warps          = total_warps_t<logical_warp_threads>::value();
  static constexpr int tile_size            = total_warps * logical_warp_threads;
};

CUB_TEST("Warp segmented sum works", "[reduce][warp]", CUB_SMALL, full_type_list, logical_warp_threads, segmented_modes)
{
  using params = params_t<TestType>;
  using type   = typename params::type;

  constexpr auto segmented_mod = c2h::get<2, TestType>::value;
  static_assert(segmented_mod == reduce_mode::tail_flags || segmented_mod == reduce_mode::head_flags,
                "Segmented tests must either be head or tail flags");
  using warp_seg_sum_t = cuda::std::
    conditional_t<(segmented_mod == reduce_mode::tail_flags), warp_seg_sum_tail_t<type>, warp_seg_sum_head_t<type>>;

  // Prepare test data
  c2h::device_vector<type> d_in(params::tile_size);
  c2h::device_vector<uint8_t> d_flags(params::tile_size);
  c2h::device_vector<type> d_out(params::tile_size);
  constexpr auto valid_items = params::logical_warp_threads;
  constexpr uint8_t min      = 0;
  constexpr uint8_t max      = 2;
  c2h::gen(C2H_SEED(5), d_in);
  c2h::gen(C2H_SEED(5), d_flags, min, max);

  // Run test
  warp_reduce<params::logical_warp_threads, params::total_warps>(
    d_in, d_out, warp_seg_sum_t{thrust::raw_pointer_cast(d_flags.data())});

  // Prepare verification data
  const c2h::host_vector<type> h_in       = d_in;
  const c2h::host_vector<uint8_t> h_flags = d_flags;
  c2h::host_vector<type> h_out            = h_in;
  compute_host_reference(
    segmented_mod,
    h_in,
    h_flags,
    params::total_warps,
    params::logical_warp_threads,
    valid_items,
    cuda::std::plus<type>{},
    h_out.begin());

  // Verify results
  verify_results(h_out, d_out);
}

CUB_TEST("Warp segmented reduction works",
         "[reduce][warp]",
         CUB_SMALL,
         builtin_type_list,
         logical_warp_threads,
         segmented_modes,
         min_max_ops)
{
  using params                 = params_t<TestType>;
  using type                   = typename params::type;
  using red_op_t _CCCL_NODEBUG = c2h::get<3, TestType>;

  constexpr auto segmented_mod = c2h::get<2, TestType>::value;
  static_assert(segmented_mod == reduce_mode::tail_flags || segmented_mod == reduce_mode::head_flags,
                "Segmented tests must either be head or tail flags");
  using warp_seg_reduction_t =
    cuda::std::conditional_t<(segmented_mod == reduce_mode::tail_flags),
                             warp_seg_reduce_tail_t<type, red_op_t>,
                             warp_seg_reduce_head_t<type, red_op_t>>;

  // Prepare test data
  c2h::device_vector<type> d_in(params::tile_size);
  c2h::device_vector<uint8_t> d_flags(params::tile_size);
  c2h::device_vector<type> d_out(params::tile_size);
  constexpr auto valid_items = params::logical_warp_threads;
  constexpr uint8_t min      = 0;
  constexpr uint8_t max      = 2;
  c2h::gen(C2H_SEED(5), d_in);
  c2h::gen(C2H_SEED(5), d_flags, min, max);

  // Run test
  warp_reduce<params::logical_warp_threads, params::total_warps>(
    d_in, d_out, warp_seg_reduction_t{thrust::raw_pointer_cast(d_flags.data()), red_op_t{}});

  // Prepare verification data
  const c2h::host_vector<type> h_in       = d_in;
  const c2h::host_vector<uint8_t> h_flags = d_flags;
  c2h::host_vector<type> h_out            = h_in;
  compute_host_reference(
    segmented_mod,
    h_in,
    h_flags,
    params::total_warps,
    params::logical_warp_threads,
    valid_items,
    red_op_t{},
    h_out.begin());

  // Verify results
  verify_results(h_out, d_out);
}

using logical_ops = c2h::
  type_list<cuda::std::logical_and<bool>, cuda::std::logical_and<>, cuda::std::logical_or<bool>, cuda::std::logical_or<>>;

CUB_TEST("Warp segmented logical reduction works",
         "[reduce][warp]",
         CUB_SMALL,
         logical_ops,
         logical_warp_threads,
         segmented_modes)
{
  using params   = params_t<TestType>;
  using red_op_t = typename params::type;

  constexpr auto mode = c2h::get<2, TestType>::value;
  constexpr int width = params::logical_warp_threads;

  using action_t = cuda::std::conditional_t<(mode == reduce_mode::tail_flags),
                                            warp_seg_reduce_tail_t<bool, red_op_t>,
                                            warp_seg_reduce_head_t<bool, red_op_t>>;

  c2h::host_vector<bool> h_in(params::tile_size);
  c2h::host_vector<uint8_t> h_flags(params::tile_size);

  c2h::device_vector<bool> d_in(params::tile_size);
  c2h::device_vector<uint8_t> d_flags(params::tile_size);
  c2h::device_vector<bool> d_out(params::tile_size);

  for (int flag_pattern = 0; flag_pattern < 6; ++flag_pattern)
  {
    for (int value_pattern = 0; value_pattern < 3; ++value_pattern)
    {
      for (int i = 0; i < params::tile_size; ++i)
      {
        const int lane = i % width;
        const int warp = i / width;

        switch (flag_pattern)
        {
          case 0:
            h_flags[i] = 0;
            break;
          case 1:
            h_flags[i] = 1;
            break;
          case 2:
            h_flags[i] = lane == 0 ? 2 : 0;
            break;
          case 3:
            h_flags[i] = lane == width - 1 ? 2 : 0;
            break;
          case 4:
            h_flags[i] = lane % 3 == 1 ? 1 : 0;
            break;
          default:
            h_flags[i] = (lane + warp) % 5 == 2 ? 2 : 0;
            break;
        }

        h_in[i] = value_pattern == 0 ? false : value_pattern == 1 ? true : ((lane + warp) % 4 == 1);
      }

      d_in    = h_in;
      d_flags = h_flags;

      warp_reduce<width, params::total_warps>(
        d_in, d_out, action_t{thrust::raw_pointer_cast(d_flags.data()), red_op_t{}});

      c2h::host_vector<bool> expected = h_in;
      compute_host_reference(mode, h_in, h_flags, params::total_warps, width, width, red_op_t{}, expected.begin());

      verify_results(expected, d_out);
    }
  }
}
