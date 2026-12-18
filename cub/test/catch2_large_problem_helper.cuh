// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cub/util_type.cuh>

#include <thrust/equal.h>
#include <thrust/find.h>
#include <thrust/functional.h>
#include <thrust/memory.h>

#include <cuda/cmath>
#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

#include <c2h/catch2_test_helper.h>

namespace detail
{
// Returns an iterator whose item `i` is `fn(start + i)`
template <typename Index, typename Fn>
[[nodiscard]] auto make_counting_transform_iterator(Index start, Fn fn)
{
  return cuda::make_transform_iterator(cuda::make_counting_iterator(start), fn);
}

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

// Writes that the algorithm under test must not perform, as recorded by flag_correct_writes_op
struct unexpected_writes_t
{
  // Type used to represent an output index
  using index_t = unsigned long long;
  // Value of the index members below as long as no such write happened
  static constexpr index_t no_index_sentinel = (cuda::std::numeric_limits<index_t>::max)();

  // Non-zero if a result was written outside the expected output range
  cuda::std::uint32_t out_of_range = 0;
  // Lowest index within the expected output range that a wrong value was written to
  index_t first_wrong_value = no_index_sentinel;
  // Lowest index that the expected value was written to more than once
  index_t first_repeated_write = no_index_sentinel;
};

template <typename ExpectedValuesItT>
struct flag_correct_writes_op
{
  ExpectedValuesItT expected_it;
  cuda::std::uint32_t* d_correctness_flags;
  unexpected_writes_t* d_unexpected_writes;
  ::cuda::std::int64_t num_elements;

  static constexpr auto bits_per_element = 8 * sizeof(cuda::std::uint32_t);
  template <typename OffsetT, typename T>
  __host__ __device__ void operator()(OffsetT index, T val)
  {
    // The atomics below only exist in device code. Reaching the record through OffsetT makes their calls dependent, so
    // that they are only looked up once a kernel instantiates this operator.
    auto& unexpected = d_unexpected_writes[OffsetT{0}];

    // Writing outside the expected output range indicates an internal error, e.g., a wrapped segment id. Also,
    // evaluating the expected value or flagging a write outside the range may itself access invalid memory.
    // Therefore, record the out-of-range write and do not access anything through the given index.
    if (const auto element_index = static_cast<::cuda::std::int64_t>(index);
        element_index < 0 || element_index >= num_elements)
    {
      atomicOr(&unexpected.out_of_range, 0x00000001U);
      return;
    }

    // Set bit-flag if the correct result has been written at the given index
    if (expected_it[index] == val)
    {
      OffsetT uint_index           = index / static_cast<OffsetT>(bits_per_element);
      cuda::std::uint32_t bit_flag = 0x00000001U << (index % bits_per_element);
      // If the bit-flag was set already, the algorithm writes this index more than once
      if ((atomicOr(&d_correctness_flags[uint_index], bit_flag) & bit_flag) != 0)
      {
        atomicMin(&unexpected.first_repeated_write, static_cast<unexpected_writes_t::index_t>(index));
      }
    }
    else
    {
      // A wrong value must not be written at all, since it may end up on top of the correct result
      atomicMin(&unexpected.first_wrong_value, static_cast<unexpected_writes_t::index_t>(index));
    }
  }
};

// NOLINTBEGIN(readability-non-const-parameter)
template <typename ExpectedValuesItT>
flag_correct_writes_op<ExpectedValuesItT> make_checking_write_op(
  ExpectedValuesItT expected_it,
  cuda::std::uint32_t* d_correctness_flags,
  unexpected_writes_t* d_unexpected_writes,
  ::cuda::std::int64_t num_elements)
{
  return flag_correct_writes_op<ExpectedValuesItT>{expected_it, d_correctness_flags, d_unexpected_writes, num_elements};
}
// NOLINTEND(readability-non-const-parameter)

// Struct to help verify results for large problem sizes in a memory-efficient way:
// We use a tabulate iterator that, whenever the algorithm-under-test writes an item, checks whether that item
// corresponds to the expected value at that index and, if correct, sets a boolean flag at that index.
// The algorithm must write the expected value to each index exactly once and must not write anything else. A helper
// can therefore only check the output of a single run of the algorithm.
struct large_problem_test_helper
{
  static constexpr auto bits_per_element = 8 * sizeof(cuda::std::uint32_t);

  // Boolean flags to indicate whether the correct result has been written at each index
  c2h::device_vector<cuda::std::uint32_t> correctness_flags;
  // Record of the writes that the algorithm must not perform
  c2h::device_vector<unexpected_writes_t> unexpected_writes;
  cuda::std::size_t num_elements;

  // Prepare the helper for a given number of output elements
  large_problem_test_helper(cuda::std::size_t num_elements)
      : num_elements(num_elements)
  {
    correctness_flags.resize(::cuda::ceil_div(num_elements, bits_per_element), 0);
    unexpected_writes.resize(1, unexpected_writes_t{});
  }

  // Prepares and returns a tabulate_output_iterator that checks whether the correct result has been written at each
  // index
  template <typename ExpectedValuesItT>
  cuda::tabulate_output_iterator<flag_correct_writes_op<ExpectedValuesItT>>
  get_flagging_output_iterator(ExpectedValuesItT expected_it)
  {
    auto check_op = make_checking_write_op(
      expected_it,
      thrust::raw_pointer_cast(correctness_flags.data()),
      thrust::raw_pointer_cast(unexpected_writes.data()),
      static_cast<::cuda::std::int64_t>(num_elements));
    return cuda::make_tabulate_output_iterator(check_op);
  }

  // Checks whether all results have been written correctly
  void check_all_results_correct()
  {
    const unexpected_writes_t unexpected = unexpected_writes[0];
    {
      // A result written outside the expected output range indicates a bug in the algorithm under test
      INFO("Detected a result written outside the expected output range");
      REQUIRE(unexpected.out_of_range == 0);
    }

    auto correctness_flags_end =
      correctness_flags.cbegin() + static_cast<cuda::std::ptrdiff_t>(num_elements / bits_per_element);
    const bool all_correct =
      thrust::equal(correctness_flags.cbegin(), correctness_flags_end, cuda::constant_iterator(0xFFFFFFFFU));

    if (!all_correct)
    {
      using thrust::placeholders::_1;
      auto mismatch_it = thrust::find_if_not(correctness_flags.cbegin(), correctness_flags_end, _1 == 0xFFFFFFFFU);
      // Sanity check: if thrust::equals previously "failed", then mismatch_it must not be the end iterator
      REQUIRE(mismatch_it != correctness_flags_end);
      cuda::std::uint32_t mismatch_value = *mismatch_it;
      auto bit_index                     = 0;
      // Find the first bit that is not set in the mismatch_value
      for (cuda::std::uint32_t i = 0; i < bits_per_element; ++i)
      {
        if (((mismatch_value >> i) & 0x01u) == 0)
        {
          bit_index = static_cast<int>(i);
          break;
        }
      }
      const auto wrong_element_index = ((mismatch_it - correctness_flags.cbegin()) * bits_per_element) + bit_index;
      FAIL("First wrong output index: " << wrong_element_index);
    }
    if (num_elements % bits_per_element != 0)
    {
      auto const last_element_flags = correctness_flags[num_elements / bits_per_element];
      for (cuda::std::uint32_t i = 0; i < (num_elements % bits_per_element); ++i)
      {
        const auto element_index = ((num_elements / bits_per_element) * bits_per_element) + i;
        INFO("First wrong output index: " << element_index);
        REQUIRE(((last_element_flags >> i) & 0x01u) == 0x01u);
      }
    }

    // Every index received its expected value. Any further write is a bug as well, even where a regular output
    // buffer would hide it, e.g., because the correct value happened to be written last.
    const bool has_wrong_value    = unexpected.first_wrong_value != unexpected_writes_t::no_index_sentinel;
    const bool has_repeated_write = unexpected.first_repeated_write != unexpected_writes_t::no_index_sentinel;
    if (has_wrong_value)
    {
      UNSCOPED_INFO("First output index that also received a wrong value: " << unexpected.first_wrong_value);
    }
    // Note: if an algorithm ever needs to write the correct result to an index more than once by design, this check
    // can be made optional, e.g., through a member variable that the tests of that algorithm set.
    if (has_repeated_write)
    {
      UNSCOPED_INFO("First output index that was written more than once: " << unexpected.first_repeated_write);
    }
    // A single check for both kinds of writes, so that the failure reports the first index of each
    const bool only_expected_writes = !has_wrong_value && !has_repeated_write;
    REQUIRE(only_expected_writes);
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
