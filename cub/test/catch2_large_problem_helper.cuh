// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cub/util_type.cuh>

#include <thrust/equal.h>
#include <thrust/find.h>

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/__algorithm/clamp.h>
#include <cuda/std/__cccl/execution_space.h>
#include <cuda/std/bit>
#include <cuda/std/limits>
#include <cuda/stream>

#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <c2h/device_policy.h>

namespace detail
{
// Helper that concatenates two iterators into a single iterator
template <typename FirstSegmentItT, typename SecondSegmentItT>
struct concat_iterators_op
{
  FirstSegmentItT first_it;
  SecondSegmentItT second_it;
  ::cuda::std::int64_t num_first_items;

  __host__ __device__ _CCCL_FORCEINLINE auto operator()(::cuda::std::int64_t i)
  {
    if (i < num_first_items)
    {
      return first_it[i];
    }

    return second_it[i - num_first_items];
  }
};

template <typename FirstSegmentItT, typename SecondSegmentItT>
auto make_concat_iterators_op(FirstSegmentItT first_it, SecondSegmentItT second_it, ::cuda::std::int64_t num_first_items)
{
  return cuda::make_transform_iterator(
    cuda::counting_iterator(::cuda::std::int64_t{0}),
    concat_iterators_op<FirstSegmentItT, SecondSegmentItT>{first_it, second_it, num_first_items});
}

template <typename ExpectedValuesItT>
struct flag_correct_writes_op
{
  ExpectedValuesItT expected_it;
  std::uint32_t* d_correctness_flags;
  std::uint32_t* d_out_of_range_writes;
  ::cuda::std::int64_t num_elements;

  static constexpr auto bits_per_element = 8 * sizeof(std::uint32_t);
  template <typename OffsetT, typename T>
  __host__ __device__ void operator()(OffsetT index, T val)
  {
    // Writing outside the expected output range indicates an internal error, e.g., a wrapped segment id. Also,
    // evaluating the expected value or flagging a write outside the range may itself access invalid memory.
    // Therefore, record the out-of-range write and do not access anything through the given index.
    if (const auto element_index = static_cast<::cuda::std::int64_t>(index);
        element_index < 0 || element_index >= num_elements)
    {
      atomicOr(&d_out_of_range_writes[static_cast<OffsetT>(0)], 0x00000001U);
      return;
    }

    // Set bit-flag if the correct result has been written at the given index
    if (expected_it[index] == val)
    {
      OffsetT uint_index     = index / static_cast<OffsetT>(bits_per_element);
      std::uint32_t bit_flag = 0x00000001U << (index % bits_per_element);
      atomicOr(&d_correctness_flags[uint_index], bit_flag);
    }
  }
};

// NOLINTBEGIN(readability-non-const-parameter)
template <typename ExpectedValuesItT>
flag_correct_writes_op<ExpectedValuesItT> make_checking_write_op(
  ExpectedValuesItT expected_it,
  std::uint32_t* d_correctness_flags,
  std::uint32_t* d_out_of_range_writes,
  ::cuda::std::int64_t num_elements)
{
  return flag_correct_writes_op<ExpectedValuesItT>{
    expected_it, d_correctness_flags, d_out_of_range_writes, num_elements};
}
// NOLINTEND(readability-non-const-parameter)

// Struct to help verify results for large problem sizes in a memory-efficient way:
// We use a tabulate iterator that, whenever the algorithm-under-test writes an item, checks whether that item
// corresponds to the expected value at that index and, if correct, sets a boolean flag at that index.
struct large_problem_test_helper
{
  static constexpr auto bits_per_element = 8 * sizeof(std::uint32_t);

  cuda::stream_ref stream;
  // Boolean flags to indicate whether the correct result has been written at each index
  cuda::device_buffer<std::uint32_t> correctness_flags;
  // Boolean flag to indicate whether a result was written outside the expected output range
  cuda::device_buffer<std::uint32_t> out_of_range_writes;
  std::size_t num_elements;

  // Prepare the helper for a given number of output elements
  explicit large_problem_test_helper(std::size_t num_elements)
      : large_problem_test_helper(c2h::default_stream_ref(), num_elements)
  {}

  large_problem_test_helper(cuda::stream_ref stream, std::size_t num_elements)
      : stream(stream)
      , correctness_flags(c2h::make_device_buffer<std::uint32_t>(
          stream, c2h::current_device(), ::cuda::ceil_div(num_elements, bits_per_element), cuda::no_init))
      , out_of_range_writes(c2h::make_device_buffer<std::uint32_t>(stream, c2h::current_device(), 1, cuda::no_init))
      , num_elements(num_elements)
  {
    if (correctness_flags.size() != 0)
    {
      cuda::fill_bytes(stream, correctness_flags, 0);
    }
    cuda::fill_bytes(stream, out_of_range_writes, 0);
  }

  // Prepares and returns a tabulate_output_iterator that checks whether the correct result has been written at each
  // index
  template <typename ExpectedValuesItT>
  cuda::tabulate_output_iterator<flag_correct_writes_op<ExpectedValuesItT>>
  get_flagging_output_iterator(ExpectedValuesItT expected_it)
  {
    auto check_op = make_checking_write_op(
      expected_it,
      correctness_flags.data(),
      out_of_range_writes.data(),
      static_cast<::cuda::std::int64_t>(num_elements));
    return cuda::make_tabulate_output_iterator(check_op);
  }

  // Checks whether all results have been written correctly
  void check_all_results_correct()
  {
    // A result written outside the expected output range indicates a bug in the algorithm under test
    INFO("Detected a result written outside the expected output range");
    REQUIRE(c2h::read_single(stream, out_of_range_writes) == 0);

    const auto policy         = c2h::device_policy.on(stream.get());
    const auto num_full_words = num_elements / bits_per_element;
    const auto* flags_begin   = correctness_flags.data();
    const auto* flags_end     = num_full_words == 0 ? flags_begin : flags_begin + num_full_words;
    const bool all_correct =
      flags_begin == flags_end || thrust::equal(policy, flags_begin, flags_end, cuda::constant_iterator(0xFFFFFFFFU));

    if (!all_correct)
    {
      using thrust::placeholders::_1;
      auto mismatch_it = thrust::find_if_not(policy, flags_begin, flags_end, _1 == 0xFFFFFFFFU);
      REQUIRE(mismatch_it != flags_end);
      const auto mismatch_word       = static_cast<std::size_t>(mismatch_it - flags_begin);
      const auto mismatch_value      = c2h::read_single(stream, correctness_flags.subspan(mismatch_word, 1));
      const auto bit_index           = cuda::std::countr_zero(~mismatch_value);
      const auto wrong_element_index = (mismatch_word * bits_per_element) + bit_index;
      INFO("First wrong output index: " << wrong_element_index);
      REQUIRE(all_correct);
    }
    if (num_elements % bits_per_element != 0)
    {
      const auto last_element_flags = c2h::read_single(stream, correctness_flags.subspan(num_full_words, 1));
      for (std::uint32_t i = 0; i < (num_elements % bits_per_element); ++i)
      {
        const auto element_index = (num_full_words * bits_per_element) + i;
        INFO("First wrong output index: " << element_index);
        REQUIRE(((last_element_flags >> i) & 0x01u) == 0x01u);
      }
    }
  }
};

template <typename Offset>
auto make_large_offset(::cuda::std::size_t num_extra_items = 2000000ULL) -> Offset
{
  // Clamp 64-bit offset type problem sizes to just slightly larger than 2^32 items
  const auto num_items_max_ull = ::cuda::std::clamp(
    static_cast<::cuda::std::size_t>(::cuda::std::numeric_limits<Offset>::max()),
    ::cuda::std::size_t{0},
    ::cuda::std::numeric_limits<::cuda::std::uint32_t>::max() + num_extra_items);
  return static_cast<Offset>(num_items_max_ull);
}
} // namespace detail
