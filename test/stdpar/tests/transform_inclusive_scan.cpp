// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/version>

#include <cstddef>
#include <cstdint>
#include <execution>
#include <functional>
#include <numeric>
#include <vector>

// Ensure that we are indeed using the correct CCCL version
static_assert(CCCL_MAJOR_VERSION == CMAKE_CCCL_VERSION_MAJOR);
static_assert(CCCL_MINOR_VERSION == CMAKE_CCCL_VERSION_MINOR);
static_assert(CCCL_PATCH_VERSION == CMAKE_CCCL_VERSION_PATCH);

namespace
{
template <class OutputT, class ExecutionPolicy, class InputT, class BinaryOp, class UnaryOp>
[[nodiscard]] bool
verify_no_init(const ExecutionPolicy& policy, const std::vector<InputT>& input, BinaryOp binary_op, UnaryOp unary_op)
{
  std::vector<OutputT> output(input.size(), OutputT{});
  const auto output_end =
    std::transform_inclusive_scan(policy, input.begin(), input.end(), output.begin(), binary_op, unary_op);
  if (output_end != output.end())
  {
    return false;
  }

  std::vector<OutputT> expected(input.size(), OutputT{});
  std::transform_inclusive_scan(input.begin(), input.end(), expected.begin(), binary_op, unary_op);
  return output == expected;
}

template <class OutputT, class ExecutionPolicy, class InputT, class BinaryOp, class UnaryOp>
[[nodiscard]] bool verify_with_init(
  const ExecutionPolicy& policy, const std::vector<InputT>& input, BinaryOp binary_op, UnaryOp unary_op, OutputT init)
{
  std::vector<OutputT> output(input.size(), OutputT{});
  const auto output_end =
    std::transform_inclusive_scan(policy, input.begin(), input.end(), output.begin(), binary_op, unary_op, init);
  if (output_end != output.end())
  {
    return false;
  }

  std::vector<OutputT> expected(input.size(), OutputT{});
  std::transform_inclusive_scan(input.begin(), input.end(), expected.begin(), binary_op, unary_op, init);
  return output == expected;
}
} // namespace

int main()
{
  constexpr std::size_t num_items = 1 << 16;

  // Bounded signed values in [-1, 3] keep all int prefix sums well within INT_MAX
  std::vector<int> input(num_items);
  for (std::size_t i = 0; i < num_items; ++i)
  {
    input[i] = static_cast<int>(i % 5) - 1;
  }

  constexpr auto square_plus_one = [](const int value) {
    return value * value + 1;
  };
  constexpr auto double_value = [](const int value) {
    return value * 2;
  };
  // Associative binary operator: ((a + b + 1) + c + 1) == (a + (b + c + 1) + 1)
  constexpr auto add_with_bias = [](const int lhs, const int rhs) {
    return lhs + rhs + 1;
  };
  // Widening transform whose inclusive sum (~6.55e9) exceeds INT_MAX, checking 64-bit accumulation
  constexpr auto widen_and_scale = [](const int value) {
    return static_cast<std::int64_t>(value) * std::int64_t{100000} + std::int64_t{1};
  };

  // Overload without init: standard and custom binary operators
  if (!verify_no_init<int>(std::execution::par, input, std::plus<>{}, square_plus_one))
  {
    return 1;
  }
  if (!verify_no_init<int>(std::execution::par_unseq, input, add_with_bias, double_value))
  {
    return 1;
  }
  if (!verify_no_init<std::int64_t>(std::execution::par, input, std::plus<>{}, widen_and_scale))
  {
    return 1;
  }

  // Overload with init: non-zero initial value (must not be transformed by unary_op)
  constexpr int init               = 17;
  constexpr std::int64_t wide_init = 42;
  if (!verify_with_init<int>(std::execution::par, input, std::plus<>{}, square_plus_one, init))
  {
    return 1;
  }
  if (!verify_with_init<int>(std::execution::par_unseq, input, add_with_bias, double_value, init))
  {
    return 1;
  }
  if (!verify_with_init<std::int64_t>(std::execution::par, input, std::plus<>{}, widen_and_scale, wide_init))
  {
    return 1;
  }

  // In-place scan (first == d_first is permitted by the standard)
  std::vector<int> inplace = input;
  const auto inplace_end   = std::transform_inclusive_scan(
    std::execution::par, inplace.begin(), inplace.end(), inplace.begin(), add_with_bias, double_value, init);
  if (inplace_end != inplace.end())
  {
    return 1;
  }

  std::vector<int> expected_inplace(num_items, 0);
  std::transform_inclusive_scan(input.begin(), input.end(), expected_inplace.begin(), add_with_bias, double_value, init);
  if (inplace != expected_inplace)
  {
    return 1;
  }

  // Single-element range exercises init handling and no-init single-element identity
  const std::vector<int> single = {5};
  if (!verify_no_init<int>(std::execution::par, single, add_with_bias, double_value))
  {
    return 1;
  }
  if (!verify_with_init<int>(std::execution::par, single, add_with_bias, double_value, init))
  {
    return 1;
  }

  // Empty range must return d_first and leave destination elements untouched for both overloads
  const std::vector<int> sentinel_expected(4, -99);
  std::vector<int> sentinel = sentinel_expected;

  const auto empty_no_init_end = std::transform_inclusive_scan(
    std::execution::par, input.begin(), input.begin(), sentinel.begin(), std::plus<>{}, square_plus_one);
  if (empty_no_init_end != sentinel.begin() || sentinel != sentinel_expected)
  {
    return 1;
  }

  const auto empty_with_init_end = std::transform_inclusive_scan(
    std::execution::par, input.begin(), input.begin(), sentinel.begin(), add_with_bias, double_value, init);
  if (empty_with_init_end != sentinel.begin() || sentinel != sentinel_expected)
  {
    return 1;
  }

  return 0;
}
