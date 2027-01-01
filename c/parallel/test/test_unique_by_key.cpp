//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional> // std::optional
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "algorithm_execution.h"
#include "build_result_caching.h"
#include "test_util.h"
#ifndef CCCL_C_PARALLEL_V2
#  include <cccl/c/serialization.h>
#endif // CCCL_C_PARALLEL_V2
#include <cccl/c/types.h>
#include <cccl/c/unique_by_key.h>

using key_types = c2h::type_list<uint8_t, int16_t, uint32_t, int64_t>;
using item_t    = int32_t;

using BuildResultT = cccl_device_unique_by_key_build_result_t;

struct unique_by_key_cleanup
{
  CUresult operator()(BuildResultT* build_data) const noexcept
  {
    return cccl_device_unique_by_key_cleanup(build_data);
  }
};

using unique_by_key_deleter       = BuildResultDeleter<BuildResultT, unique_by_key_cleanup>;
using unique_by_key_build_cache_t = build_cache_t<std::string, result_wrapper_t<BuildResultT, unique_by_key_deleter>>;

template <typename Tag>
auto& get_cache()
{
  return fixture<unique_by_key_build_cache_t, Tag>::get_or_create().get_value();
}

struct unique_by_key_build
{
  CUresult operator()(
    BuildResultT* build_ptr,
    cccl_iterator_t input_keys,
    cccl_iterator_t input_values,
    cccl_iterator_t output_keys,
    cccl_iterator_t output_values,
    cccl_iterator_t output_num_selected,
    cccl_op_t op,
    uint64_t,
    int cc_major,
    int cc_minor,
    const char* cub_path,
    const char* thrust_path,
    const char* libcudacxx_path,
    const char* ctk_path) const noexcept
  {
    return cccl_device_unique_by_key_build(
      build_ptr,
      input_keys,
      input_values,
      output_keys,
      output_values,
      output_num_selected,
      op,
      cc_major,
      cc_minor,
      cub_path,
      thrust_path,
      libcudacxx_path,
      ctk_path);
  }

  static bool should_check_sass(int cc_major)
  {
    // TODO: add a check for NVRTC version; ref nvbug 5243118
    return cc_major < 9;
  }
};

struct unique_by_key_run
{
  template <typename... Ts>
  CUresult operator()(Ts... args) const noexcept
  {
    return cccl_device_unique_by_key(args...);
  }
};

template <typename BuildCache = unique_by_key_build_cache_t, typename KeyT = std::string>
void unique_by_key(
  cccl_iterator_t input_keys,
  cccl_iterator_t input_values,
  cccl_iterator_t output_keys,
  cccl_iterator_t output_values,
  cccl_iterator_t output_num_selected,
  cccl_op_t op,
  uint64_t num_items,
  std::optional<BuildCache>& cache,
  const std::optional<KeyT>& lookup_key)
{
  AlgorithmExecute<BuildResultT, unique_by_key_build, unique_by_key_cleanup, unique_by_key_run, BuildCache, KeyT>(
    cache, lookup_key, input_keys, input_values, output_keys, output_values, output_num_selected, op, num_items);
}

// =============
//  Test section
// =============

struct UniqueByKey_AllPointerInputs_Fixture_Tag;
C2H_TEST("DeviceSelect::UniqueByKey can run with empty input", "[unique_by_key]", key_types)
{
  using key_t = c2h::get<0, TestType>;

  constexpr int num_items = 0;

  const operation_t op = make_operation("op", get_unique_by_key_op(get_type_info<key_t>().type));
  const std::vector<key_t> input_keys(num_items);

  pointer_t<key_t> input_keys_it(input_keys);
  pointer_t<int> output_num_selected_it(1);

  auto& input_items_it  = input_keys_it;
  auto& output_keys_it  = input_keys_it;
  auto& output_items_it = input_keys_it;

  auto& build_cache = get_cache<UniqueByKey_AllPointerInputs_Fixture_Tag>();
  // key: (input_type, output_type, num_selected_type)
  const auto& test_key = make_key<key_t, key_t, int>();

  unique_by_key(
    input_keys_it,
    input_items_it,
    output_keys_it,
    output_items_it,
    output_num_selected_it,
    op,
    num_items,
    build_cache,
    test_key);

  REQUIRE(0 == std::vector<int>(output_num_selected_it)[0]);
}

C2H_TEST("DeviceSelect::UniqueByKey works", "[unique_by_key]", key_types)
{
  using key_t = c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));

  const operation_t op             = make_operation("op", get_unique_by_key_op(get_type_info<key_t>().type));
  std::vector<key_t> input_keys    = generate<key_t>(num_items);
  std::vector<item_t> input_values = generate<item_t>(num_items);

  pointer_t<key_t> input_keys_it(input_keys);
  pointer_t<item_t> input_values_it(input_values);
  pointer_t<key_t> output_keys_it(num_items);
  pointer_t<item_t> output_values_it(num_items);
  pointer_t<int> output_num_selected_it(1);

  auto& build_cache = get_cache<UniqueByKey_AllPointerInputs_Fixture_Tag>();
  // key: (input_type, output_type, num_selected_type)
  const auto& test_key = make_key<key_t, item_t, int>();

  unique_by_key(
    input_keys_it,
    input_values_it,
    output_keys_it,
    output_values_it,
    output_num_selected_it,
    op,
    num_items,
    build_cache,
    test_key);

  std::vector<std::pair<key_t, item_t>> input_pairs;
  input_pairs.reserve(input_keys.size());
  for (size_t i = 0; i < input_keys.size(); ++i)
  {
    input_pairs.emplace_back(input_keys[i], input_values[i]);
  }
  const auto boundary = std::unique(input_pairs.begin(), input_pairs.end(), [](const auto& a, const auto& b) {
    return a.first == b.first;
  });

  const int num_selected = output_num_selected_it[0];

  REQUIRE((boundary - input_pairs.begin()) == num_selected);

  input_pairs.resize(num_selected);

  std::vector<key_t> host_output_keys(output_keys_it);
  std::vector<item_t> host_output_values(output_values_it);
  std::vector<std::pair<key_t, item_t>> output_pairs;
  output_pairs.reserve(num_selected);
  for (int i = 0; i < num_selected; ++i)
  {
    output_pairs.emplace_back(host_output_keys[i], host_output_values[i]);
  }

  REQUIRE(input_pairs == output_pairs);
}

struct UniqueByKey_KeysOnly_Fixture_Tag;
C2H_TEST("DeviceSelect::UniqueByKey works with keys only", "[unique_by_key]", key_types)
{
  using key_t = c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));

  const operation_t op          = make_operation("op", get_unique_by_key_op(get_type_info<key_t>().type));
  std::vector<key_t> input_keys = generate<key_t>(num_items);

  pointer_t<key_t> input_keys_it(input_keys);
  iterator_t<uint8_t, random_access_iterator_state_t<uint8_t>> input_values_it =
    make_discard_iterator<uint8_t>(iterator_kind::INPUT, "unsigned char", "in");
  pointer_t<key_t> output_keys_it(num_items);
  iterator_t<uint8_t, random_access_iterator_state_t<uint8_t>> output_values_it =
    make_discard_iterator<uint8_t>(iterator_kind::OUTPUT, "unsigned char", "out");
  pointer_t<int> output_num_selected_it(1);

  auto& build_cache = get_cache<UniqueByKey_KeysOnly_Fixture_Tag>();
  // key: (input_type, output_type, num_selected_type)
  const auto& test_key = make_key<key_t, item_t, int>();

  unique_by_key(
    input_keys_it,
    input_values_it,
    output_keys_it,
    output_values_it,
    output_num_selected_it,
    op,
    num_items,
    build_cache,
    test_key);

  const auto boundary    = std::unique(input_keys.begin(), input_keys.end());
  const int num_selected = output_num_selected_it[0];
  REQUIRE((boundary - input_keys.begin()) == num_selected);

  std::vector<key_t> host_output_keys(output_keys_it);
  host_output_keys.erase(host_output_keys.begin() + num_selected, host_output_keys.end());
  input_keys.erase(boundary, input_keys.end());

  REQUIRE(input_keys == host_output_keys);
}

using floating_point_types = c2h::type_list<
#if _CCCL_HAS_NVFP16()
  __half,
#endif
  float,
  double>;
C2H_TEST("DeviceSelect::UniqueByKey works with floating point types", "[unique_by_key]", floating_point_types)
{
  using key_t = c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));

  const operation_t op             = make_operation("op", get_unique_by_key_op(get_type_info<key_t>().type));
  const std::vector<int> int_input = generate<int>(num_items);
  // Suppress harmless conversion warnings on MSVC
  _CCCL_DIAG_PUSH
  _CCCL_DIAG_SUPPRESS_MSVC(4244)
  const std::vector<key_t> input_keys(int_input.begin(), int_input.end());
  _CCCL_DIAG_POP
  std::vector<item_t> input_values = generate<item_t>(num_items);

  pointer_t<key_t> input_keys_it(input_keys);
  pointer_t<item_t> input_values_it(input_values);
  pointer_t<key_t> output_keys_it(num_items);
  pointer_t<item_t> output_values_it(num_items);
  pointer_t<int> output_num_selected_it(1);

  auto& build_cache = get_cache<UniqueByKey_AllPointerInputs_Fixture_Tag>();
  // key: (input_type, output_type, num_selected_type)
  const auto& test_key = make_key<key_t, item_t, int>();

  unique_by_key(
    input_keys_it,
    input_values_it,
    output_keys_it,
    output_values_it,
    output_num_selected_it,
    op,
    num_items,
    build_cache,
    test_key);

  std::vector<std::pair<key_t, item_t>> input_pairs;
  input_pairs.reserve(input_keys.size());
  for (size_t i = 0; i < input_keys.size(); ++i)
  {
    input_pairs.emplace_back(input_keys[i], input_values[i]);
  }
  const auto boundary = std::unique(input_pairs.begin(), input_pairs.end(), [](const auto& a, const auto& b) {
    return a.first == b.first;
  });

  const int num_selected = output_num_selected_it[0];

  REQUIRE((boundary - input_pairs.begin()) == num_selected);

  input_pairs.resize(num_selected);

  std::vector<key_t> host_output_keys(output_keys_it);
  std::vector<item_t> host_output_values(output_values_it);
  std::vector<std::pair<key_t, item_t>> output_pairs;
  output_pairs.reserve(num_selected);
  for (int i = 0; i < num_selected; ++i)
  {
    output_pairs.emplace_back(host_output_keys[i], host_output_values[i]);
  }

  REQUIRE(input_pairs == output_pairs);
}

struct UniqueByKey_AllPointerInputs_WellKnown_Fixture_Tag;
C2H_TEST("DeviceSelect::UniqueByKey works with well-known operations", "[unique_by_key][well_known]", key_types)
{
  using key_t = c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));

  const cccl_op_t op               = make_well_known_unique_binary_predicate();
  std::vector<key_t> input_keys    = generate<key_t>(num_items);
  std::vector<item_t> input_values = generate<item_t>(num_items);

  pointer_t<key_t> input_keys_it(input_keys);
  pointer_t<item_t> input_values_it(input_values);
  pointer_t<key_t> output_keys_it(num_items);
  pointer_t<item_t> output_values_it(num_items);
  pointer_t<int> output_num_selected_it(1);

  auto& build_cache = get_cache<UniqueByKey_AllPointerInputs_WellKnown_Fixture_Tag>();
  // key: (input_type, output_type, num_selected_type)
  const auto& test_key = make_key<key_t, item_t, int>();

  unique_by_key(
    input_keys_it,
    input_values_it,
    output_keys_it,
    output_values_it,
    output_num_selected_it,
    op,
    num_items,
    build_cache,
    test_key);

  std::vector<std::pair<key_t, item_t>> input_pairs;
  input_pairs.reserve(input_keys.size());
  for (size_t i = 0; i < input_keys.size(); ++i)
  {
    input_pairs.emplace_back(input_keys[i], input_values[i]);
  }
  const auto boundary = std::unique(input_pairs.begin(), input_pairs.end(), [](const auto& a, const auto& b) {
    return a.first == b.first;
  });

  const int num_selected = output_num_selected_it[0];

  REQUIRE((boundary - input_pairs.begin()) == num_selected);

  input_pairs.resize(num_selected);

  std::vector<key_t> host_output_keys(output_keys_it);
  std::vector<item_t> host_output_values(output_values_it);
  std::vector<std::pair<key_t, item_t>> output_pairs;
  output_pairs.reserve(num_selected);
  for (int i = 0; i < num_selected; ++i)
  {
    output_pairs.emplace_back(host_output_keys[i], host_output_values[i]);
  }

  REQUIRE(input_pairs == output_pairs);
}

C2H_TEST("DeviceSelect::UniqueByKey handles none equal", "[device][select_unique_by_key]", key_types)
{
  using key_t = c2h::get<0, TestType>;

  const int num_items = 250; // to ensure that we get none equal for smaller data types

  const operation_t op             = make_operation("op", get_unique_by_key_op(get_type_info<key_t>().type));
  std::vector<key_t> input_keys    = make_shuffled_sequence<key_t>(num_items);
  std::vector<item_t> input_values = generate<item_t>(num_items);

  pointer_t<key_t> input_keys_it(input_keys);
  pointer_t<item_t> input_values_it(input_values);
  pointer_t<key_t> output_keys_it(num_items);
  pointer_t<item_t> output_values_it(num_items);
  pointer_t<int> output_num_selected_it(1);

  auto& build_cache = get_cache<UniqueByKey_AllPointerInputs_Fixture_Tag>();
  // key: (input_type, output_type, num_selected_type)
  const auto& test_key = make_key<key_t, item_t, int>();

  unique_by_key(
    input_keys_it,
    input_values_it,
    output_keys_it,
    output_values_it,
    output_num_selected_it,
    op,
    num_items,
    build_cache,
    test_key);

  REQUIRE(num_items == std::vector<int>(output_num_selected_it)[0]);
  REQUIRE(input_keys == std::vector<key_t>(output_keys_it));
  REQUIRE(input_values == std::vector<item_t>(output_values_it));
}

C2H_TEST("DeviceSelect::UniqueByKey handles all equal", "[device][select_unique_by_key]", key_types)
{
  using key_t = c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));

  const operation_t op = make_operation("op", get_unique_by_key_op(get_type_info<key_t>().type));
  std::vector<key_t> input_keys(num_items, static_cast<key_t>(1));
  std::vector<item_t> input_values = generate<item_t>(num_items);

  pointer_t<key_t> input_keys_it(input_keys);
  pointer_t<item_t> input_values_it(input_values);
  pointer_t<key_t> output_keys_it(1);
  pointer_t<item_t> output_values_it(1);
  pointer_t<int> output_num_selected_it(1);

  auto& build_cache = get_cache<UniqueByKey_AllPointerInputs_Fixture_Tag>();
  // key: (input_type, output_type, num_selected_type)
  const auto& test_key = make_key<key_t, item_t, int>();

  unique_by_key(
    input_keys_it,
    input_values_it,
    output_keys_it,
    output_values_it,
    output_num_selected_it,
    op,
    num_items,
    build_cache,
    test_key);

  REQUIRE(1 == std::vector<int>(output_num_selected_it)[0]);
  REQUIRE(input_keys[0] == std::vector<key_t>(output_keys_it)[0]);
  REQUIRE(input_values[0] == std::vector<item_t>(output_values_it)[0]);
}

struct key_pair
{
  short a;
  size_t b;

  bool operator==(const key_pair& other) const
  {
    return a == other.a && b == other.b;
  }
};

C2H_TEST("DeviceSelect::UniqueByKey works with custom types", "[device][select_unique_by_key]")
{
  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));

  const operation_t op        = make_operation("op",
                                               R"(struct key_pair { short a; size_t b; };
extern "C" __device__ void op(void* lhs_ptr, void* rhs_ptr, bool* out_ptr) {
  key_pair* lhs = static_cast<key_pair*>(lhs_ptr);
  key_pair* rhs = static_cast<key_pair*>(rhs_ptr);
  bool* out = static_cast<bool*>(out_ptr);
  *out = (lhs->a == rhs->a && lhs->b == rhs->b);
})");
  const std::vector<short> a  = generate<short>(num_items);
  const std::vector<size_t> b = generate<size_t>(num_items);
  std::vector<key_pair> input_keys(num_items);
  std::vector<item_t> input_values = generate<item_t>(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    input_keys[i] = key_pair{a[i], b[i]};
  }

  pointer_t<key_pair> input_keys_it(input_keys);
  pointer_t<item_t> input_values_it(input_values);
  pointer_t<key_pair> output_keys_it(num_items);
  pointer_t<item_t> output_values_it(num_items);
  pointer_t<int> output_num_selected_it(1);

  auto& build_cache = get_cache<UniqueByKey_AllPointerInputs_Fixture_Tag>();
  // key: (input_type, output_type, num_selected_type)
  const auto& test_key = make_key<key_pair, item_t, int>();

  unique_by_key(
    input_keys_it,
    input_values_it,
    output_keys_it,
    output_values_it,
    output_num_selected_it,
    op,
    num_items,
    build_cache,
    test_key);

  std::vector<std::pair<key_pair, item_t>> input_pairs;
  input_pairs.reserve(input_keys.size());
  for (size_t i = 0; i < input_keys.size(); ++i)
  {
    input_pairs.emplace_back(input_keys[i], input_values[i]);
  }

  const auto boundary = std::unique(input_pairs.begin(), input_pairs.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.first == rhs.first;
  });

  const int num_selected = output_num_selected_it[0];

  REQUIRE((boundary - input_pairs.begin()) == num_selected);

  input_pairs.resize(num_selected);

  std::vector<key_pair> host_output_keys(output_keys_it);
  std::vector<item_t> host_output_values(output_values_it);
  std::vector<std::pair<key_pair, item_t>> output_pairs;
  output_pairs.reserve(num_selected);
  for (int i = 0; i < num_selected; ++i)
  {
    output_pairs.emplace_back(host_output_keys[i], host_output_values[i]);
  }

  REQUIRE(input_pairs == output_pairs);
}

struct UniqueByKey_AllPointerInputs_WellKnown_Fixture_Tag;
C2H_TEST("DeviceSelect::UniqueByKey works with custom types with well-known operations",
         "[device][select_unique_by_key][well_known]")
{
  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));

  const operation_t op_state  = make_operation("op",
                                               R"(struct key_pair { short a; size_t b; };
extern "C" __device__ void op(void* lhs_ptr, void* rhs_ptr, bool* out_ptr) {
  key_pair* lhs = static_cast<key_pair*>(lhs_ptr);
  key_pair* rhs = static_cast<key_pair*>(rhs_ptr);
  bool* out = static_cast<bool*>(out_ptr);
  *out = (lhs->a == rhs->a && lhs->b == rhs->b);
})");
  cccl_op_t op                = op_state;
  op.type                     = cccl_op_kind_t::CCCL_EQUAL_TO;
  const std::vector<short> a  = generate<short>(num_items);
  const std::vector<size_t> b = generate<size_t>(num_items);
  std::vector<key_pair> input_keys(num_items);
  std::vector<item_t> input_values = generate<item_t>(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    input_keys[i] = key_pair{a[i], b[i]};
  }

  pointer_t<key_pair> input_keys_it(input_keys);
  pointer_t<item_t> input_values_it(input_values);
  pointer_t<key_pair> output_keys_it(num_items);
  pointer_t<item_t> output_values_it(num_items);
  pointer_t<int> output_num_selected_it(1);

  auto& build_cache = get_cache<UniqueByKey_AllPointerInputs_WellKnown_Fixture_Tag>();
  // key: (input_type, output_type, num_selected_type)
  const auto& test_key = make_key<key_pair, item_t, int>();

  unique_by_key(
    input_keys_it,
    input_values_it,
    output_keys_it,
    output_values_it,
    output_num_selected_it,
    op,
    num_items,
    build_cache,
    test_key);

  std::vector<std::pair<key_pair, item_t>> input_pairs;
  input_pairs.reserve(input_keys.size());
  for (size_t i = 0; i < input_keys.size(); ++i)
  {
    input_pairs.emplace_back(input_keys[i], input_values[i]);
  }

  const auto boundary = std::unique(input_pairs.begin(), input_pairs.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.first == rhs.first;
  });

  const int num_selected = output_num_selected_it[0];

  REQUIRE((boundary - input_pairs.begin()) == num_selected);

  input_pairs.resize(num_selected);

  std::vector<key_pair> host_output_keys(output_keys_it);
  std::vector<item_t> host_output_values(output_values_it);
  std::vector<std::pair<key_pair, item_t>> output_pairs;
  output_pairs.reserve(num_selected);
  for (int i = 0; i < num_selected; ++i)
  {
    output_pairs.emplace_back(host_output_keys[i], host_output_values[i]);
  }

  REQUIRE(input_pairs == output_pairs);
}

struct UniqueByKey_Iterators_Fixture_Tag;
C2H_TEST("DeviceMergeSort::SortPairs works with input and output iterators", "[unique_by_key]")
{
  using T = int;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));

  const operation_t op = make_operation("op", get_unique_by_key_op(get_type_info<int>().type));
  iterator_t<T, random_access_iterator_state_t<T>> input_keys_it =
    make_random_access_iterator<T>(iterator_kind::INPUT, "int", "key");
  iterator_t<T, random_access_iterator_state_t<T>> input_values_it =
    make_random_access_iterator<T>(iterator_kind::INPUT, "int", "value", " * 2");
  iterator_t<T, random_access_iterator_state_t<T>> output_keys_it =
    make_random_access_iterator<T>(iterator_kind::OUTPUT, "int", "key_out");
  iterator_t<T, random_access_iterator_state_t<T>> output_values_it =
    make_random_access_iterator<T>(iterator_kind::OUTPUT, "int", "value_out", " * 3");
  iterator_t<T, random_access_iterator_state_t<T>> output_num_selected_it =
    make_random_access_iterator<T>(iterator_kind::OUTPUT, "int", "num_selected");

  std::vector<T> input_keys        = generate<T>(num_items);
  std::vector<item_t> input_values = generate<int>(num_items);

  const pointer_t<T> input_keys_ptr(input_keys);
  input_keys_it.state.data = input_keys_ptr.ptr;
  const pointer_t<item_t> input_values_ptr(input_values);
  input_values_it.state.data = input_values_ptr.ptr;

  const pointer_t<T> output_keys_ptr(num_items);
  output_keys_it.state.data = output_keys_ptr.ptr;
  const pointer_t<item_t> output_values_ptr(num_items);
  output_values_it.state.data = output_values_ptr.ptr;

  const pointer_t<int> output_num_selected_ptr(1);
  output_num_selected_it.state.data = output_num_selected_ptr.ptr;

  auto& build_cache = get_cache<UniqueByKey_Iterators_Fixture_Tag>();
  // key: (input_type, output_type, num_selected_type)
  const auto& test_key = make_key<T, T, int>();

  unique_by_key(
    input_keys_it,
    input_values_it,
    output_keys_it,
    output_values_it,
    output_num_selected_it,
    op,
    num_items,
    build_cache,
    test_key);

  std::vector<std::pair<T, item_t>> input_pairs;
  input_pairs.reserve(input_keys.size());
  for (size_t i = 0; i < input_keys.size(); ++i)
  {
    // Multiplying by 6 since we multiply by 2 and 3 in the input and output value iterators
    input_pairs.emplace_back(input_keys[i], input_values[i] * 6);
  }
  const auto boundary = std::unique(input_pairs.begin(), input_pairs.end(), [](const auto& a, const auto& b) {
    return a.first == b.first;
  });

  const int num_selected = output_num_selected_ptr[0];

  REQUIRE((boundary - input_pairs.begin()) == num_selected);

  input_pairs.resize(num_selected);

  std::vector<T> host_output_keys(output_keys_ptr);
  std::vector<item_t> host_output_values(output_values_ptr);
  std::vector<std::pair<T, item_t>> output_pairs;
  output_pairs.reserve(num_selected);
  for (int i = 0; i < num_selected; ++i)
  {
    output_pairs.emplace_back(host_output_keys[i], host_output_values[i]);
  }

  REQUIRE(input_pairs == output_pairs);
}

struct large_key_pair
{
  int a;
  char c[500];

  bool operator==(const large_key_pair& other) const
  {
    return a == other.a;
  }
};

#ifndef CCCL_C_PARALLEL_V2
// v1 has no vsmem path for large keys, so the build is expected to fail.
C2H_TEST("DeviceSelect::UniqueByKey fails to build for large types due to no vsmem", "[device][select_unique_by_key]")
{
  const int num_items = 1;

  const operation_t op     = make_operation("op",
                                            R"(struct large_key_pair { int a; char c[500]; };
extern "C" __device__ bool op(large_key_pair lhs, large_key_pair rhs) {
  return lhs.a == rhs.a;
})");
  const std::vector<int> a = generate<int>(num_items);
  std::vector<large_key_pair> input_keys(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    input_keys[i] = large_key_pair{a[i], {}};
  }

  pointer_t<large_key_pair> input_keys_it(input_keys);
  pointer_t<item_t> input_values_it;
  pointer_t<large_key_pair> output_keys_it(num_items);
  pointer_t<item_t> output_values_it;
  pointer_t<int> output_num_selected_it(1);

  cudaDeviceProp deviceProp{};
  cudaGetDeviceProperties(&deviceProp, 0);

  const int cc_major = deviceProp.major;
  const int cc_minor = deviceProp.minor;

  const char* cub_path        = TEST_CUB_PATH;
  const char* thrust_path     = TEST_THRUST_PATH;
  const char* libcudacxx_path = TEST_LIBCUDACXX_PATH;
  const char* ctk_path        = TEST_CTK_PATH;

  cccl_device_unique_by_key_build_result_t build{};
  REQUIRE(
    CUDA_ERROR_UNKNOWN
    == cccl_device_unique_by_key_build(
      &build,
      input_keys_it,
      input_values_it,
      output_keys_it,
      output_values_it,
      output_num_selected_it,
      op,
      cc_major,
      cc_minor,
      cub_path,
      thrust_path,
      libcudacxx_path,
      ctk_path));
}
#else
// v2 routes large keys through a different memory path, so the build succeeds
// and the algorithm produces correct results.
struct UniqueByKey_LargeKeys_Fixture_Tag;
C2H_TEST("UniqueByKey works with large key types", "[unique_by_key]")
{
  const int num_items = GENERATE(42, 1337);

  operation_t op = make_operation("op",
                                  R"(struct large_key_pair { int a; char c[500]; };
extern "C" __device__ void op(void* lhs_ptr, void* rhs_ptr, bool* out_ptr) {
  large_key_pair* lhs = static_cast<large_key_pair*>(lhs_ptr);
  large_key_pair* rhs = static_cast<large_key_pair*>(rhs_ptr);
  *out_ptr = (lhs->a == rhs->a);
})");

  std::vector<large_key_pair> input_keys(num_items);
  std::vector<item_t> input_values(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    input_keys[i]   = large_key_pair{i % (num_items / 10 + 1), {}};
    input_values[i] = static_cast<item_t>(i);
  }

  pointer_t<large_key_pair> input_keys_it(input_keys);
  pointer_t<item_t> input_values_it(input_values);
  pointer_t<large_key_pair> output_keys_it(num_items);
  pointer_t<item_t> output_values_it(num_items);
  pointer_t<int> output_num_selected_it(1);

  auto& build_cache    = get_cache<UniqueByKey_LargeKeys_Fixture_Tag>();
  const auto& test_key = make_key<large_key_pair, item_t, int>();

  unique_by_key(
    input_keys_it,
    input_values_it,
    output_keys_it,
    output_values_it,
    output_num_selected_it,
    op,
    num_items,
    build_cache,
    test_key);

  const int num_selected                  = output_num_selected_it[0];
  std::vector<large_key_pair> output_keys = output_keys_it;
  std::vector<item_t> output_values       = output_values_it;

  std::vector<large_key_pair> expected_keys;
  std::vector<item_t> expected_values;
  expected_keys.push_back(input_keys[0]);
  expected_values.push_back(input_values[0]);
  for (int i = 1; i < num_items; ++i)
  {
    if (!(input_keys[i] == input_keys[i - 1]))
    {
      expected_keys.push_back(input_keys[i]);
      expected_values.push_back(input_values[i]);
    }
  }

  REQUIRE(num_selected == static_cast<int>(expected_keys.size()));
  for (int i = 0; i < num_selected; ++i)
  {
    REQUIRE(output_keys[i] == expected_keys[i]);
    REQUIRE(output_values[i] == expected_values[i]);
  }
}
#endif // CCCL_C_PARALLEL_V2

C2H_TEST("UniqueByKey works with C++ source operations", "[unique_by_key]")
{
  using key_t   = int32_t;
  using value_t = int32_t;

  const std::size_t num_items = GENERATE(42, 1337, 42000);

  // Create operation from C++ source instead of LTO-IR
  const std::string cpp_source = R"(
    extern "C" __device__ void op(void* lhs, void* rhs, void* result) {
      int* ilhs = (int*)lhs;
      int* irhs = (int*)rhs;
      bool* bresult = (bool*)result;
      *bresult = *ilhs == *irhs;
    }
  )";

  const operation_t op = make_cpp_operation("op", cpp_source);

  // Generate input with some duplicates
  std::vector<key_t> input_keys(num_items);
  std::vector<value_t> input_values(num_items);
  for (std::size_t i = 0; i < num_items; ++i)
  {
    input_keys[i]   = static_cast<key_t>(i % ((num_items / 10) + 1)); // Create duplicates
    input_values[i] = static_cast<value_t>(i);
  }

  pointer_t<key_t> input_keys_ptr(input_keys);
  pointer_t<value_t> input_values_ptr(input_values);
  pointer_t<key_t> output_keys_ptr(num_items);
  pointer_t<value_t> output_values_ptr(num_items);
  pointer_t<std::size_t> output_num_selected_ptr(1);

  // Test key including flag that this uses C++ source
  const std::optional<std::string> test_key = std::format("cpp_source_test_{}_{}", num_items, typeid(key_t).name());

  auto& cache =
    fixture<unique_by_key_build_cache_t, UniqueByKey_AllPointerInputs_Fixture_Tag>::get_or_create().get_value();
  std::optional<unique_by_key_build_cache_t> cache_opt = cache;

  unique_by_key(
    input_keys_ptr,
    input_values_ptr,
    output_keys_ptr,
    output_values_ptr,
    output_num_selected_ptr,
    op,
    num_items,
    cache_opt,
    test_key);

  const std::size_t num_selected = output_num_selected_ptr[0];

  // Compute expected result
  std::vector<key_t> expected_keys;
  std::vector<value_t> expected_values;
  if (num_items > 0)
  {
    expected_keys.push_back(input_keys[0]);
    expected_values.push_back(input_values[0]);
    for (std::size_t i = 1; i < num_items; ++i)
    {
      if (input_keys[i] != input_keys[i - 1])
      {
        expected_keys.push_back(input_keys[i]);
        expected_values.push_back(input_values[i]);
      }
    }
  }

  REQUIRE(num_selected == expected_keys.size());

  std::vector<key_t> output_keys(num_selected);
  std::vector<value_t> output_values(num_selected);
  REQUIRE(cudaSuccess
          == cudaMemcpy(output_keys.data(), output_keys_ptr.ptr, num_selected * sizeof(key_t), cudaMemcpyDeviceToHost));
  REQUIRE(
    cudaSuccess
    == cudaMemcpy(output_values.data(), output_values_ptr.ptr, num_selected * sizeof(value_t), cudaMemcpyDeviceToHost));

  REQUIRE(output_keys == expected_keys);
  REQUIRE(output_values == expected_values);
}

C2H_TEST("UniqueByKey works with C++ source operations using custom headers", "[unique_by_key]")
{
  using key_t   = int32_t;
  using value_t = int32_t;

  const std::size_t num_items = GENERATE(42, 1337, 42000);

  // Create operation from C++ source that uses the identity function from header
  const std::string cpp_source = R"(
    #include "test_identity.h"
    extern "C" __device__ void op(void* lhs, void* rhs, void* result) {
      int* ilhs = (int*)lhs;
      int* irhs = (int*)rhs;
      bool* bresult = (bool*)result;
      int val_lhs = test_identity(*ilhs);
      int val_rhs = test_identity(*irhs);
      *bresult = val_lhs == val_rhs;
    }
  )";

  const operation_t op = make_cpp_operation("op", cpp_source);

  // Generate input with some duplicates
  std::vector<key_t> input_keys(num_items);
  std::vector<value_t> input_values(num_items);
  for (std::size_t i = 0; i < num_items; ++i)
  {
    input_keys[i]   = static_cast<key_t>(i % ((num_items / 10) + 1)); // Create duplicates
    input_values[i] = static_cast<value_t>(i);
  }

  pointer_t<key_t> input_keys_ptr(input_keys);
  pointer_t<value_t> input_values_ptr(input_values);
  pointer_t<key_t> output_keys_ptr(num_items);
  pointer_t<value_t> output_values_ptr(num_items);
  pointer_t<std::size_t> output_num_selected_ptr(1);

  // Test _ex version with custom build configuration
  const char* extra_flags[]      = {"-DTEST_IDENTITY_ENABLED"};
  const char* extra_dirs[]       = {TEST_INCLUDE_PATH};
  const cccl_build_config config = make_build_config(extra_flags, 1, extra_dirs, 1);

  // Build with _ex version
  cccl_device_unique_by_key_build_result_t build{};
  const auto& build_info = BuildInformation<>::init();
  REQUIRE(
    CUDA_SUCCESS
    == cccl_device_unique_by_key_build_ex(
      &build,
      input_keys_ptr,
      input_values_ptr,
      output_keys_ptr,
      output_values_ptr,
      output_num_selected_ptr,
      op,
      build_info.get_cc_major(),
      build_info.get_cc_minor(),
      build_info.get_cub_path(),
      build_info.get_thrust_path(),
      build_info.get_libcudacxx_path(),
      build_info.get_ctk_path(),
      &config));

  // Execute unique_by_key
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  REQUIRE(
    CUDA_SUCCESS
    == cccl_device_unique_by_key(
      build,
      d_temp_storage,
      &temp_storage_bytes,
      input_keys_ptr,
      input_values_ptr,
      output_keys_ptr,
      output_values_ptr,
      output_num_selected_ptr,
      op,
      num_items,
      CU_STREAM_LEGACY));
  const pointer_t<char> temp_storage(temp_storage_bytes);
  d_temp_storage = static_cast<void*>(temp_storage.ptr);
  REQUIRE(
    CUDA_SUCCESS
    == cccl_device_unique_by_key(
      build,
      d_temp_storage,
      &temp_storage_bytes,
      input_keys_ptr,
      input_values_ptr,
      output_keys_ptr,
      output_values_ptr,
      output_num_selected_ptr,
      op,
      num_items,
      CU_STREAM_LEGACY));

  // Verify results
  size_t num_selected;
  REQUIRE(cudaSuccess
          == cudaMemcpy(
            &num_selected, static_cast<void*>(output_num_selected_ptr.ptr), sizeof(size_t), cudaMemcpyDeviceToHost));

  std::vector<key_t> expected_keys;
  std::vector<value_t> expected_values;
  expected_keys.push_back(input_keys[0]);
  expected_values.push_back(input_values[0]);
  for (std::size_t i = 1; i < num_items; ++i)
  {
    if (input_keys[i] != input_keys[i - 1])
    {
      expected_keys.push_back(input_keys[i]);
      expected_values.push_back(input_values[i]);
    }
  }

  REQUIRE(num_selected == expected_keys.size());

  std::vector<key_t> output_keys     = output_keys_ptr;
  std::vector<value_t> output_values = output_values_ptr;
  for (size_t i = 0; i < num_selected; ++i)
  {
    REQUIRE(output_keys[i] == expected_keys[i]);
    REQUIRE(output_values[i] == expected_values[i]);
  }

  // Cleanup
  REQUIRE(CUDA_SUCCESS == cccl_device_unique_by_key_cleanup(&build));
}

#ifndef CCCL_C_PARALLEL_V2
C2H_TEST("UniqueByKey build result has serialization metadata populated", "[unique_by_key][serialization]")
{
  using T = int32_t;

  constexpr int device_id = 0;
  const auto& build_info  = BuildInformation<device_id>::init();

  const cccl_op_t op = make_well_known_binary_operation();
  pointer_t<T> keys_in(1);
  pointer_t<T> values_in(1);
  pointer_t<T> keys_out(1);
  pointer_t<T> values_out(1);
  pointer_t<uint64_t> num_selected_out(1);

  BuildResultT build{};
  REQUIRE(
    CUDA_SUCCESS
    == cccl_device_unique_by_key_build(
      &build,
      keys_in,
      values_in,
      keys_out,
      values_out,
      num_selected_out,
      op,
      build_info.get_cc_major(),
      build_info.get_cc_minor(),
      build_info.get_cub_path(),
      build_info.get_thrust_path(),
      build_info.get_libcudacxx_path(),
      build_info.get_ctk_path()));

  CHECK(build.cc == (build_info.get_cc_major() * 10) + build_info.get_cc_minor());
  CHECK((build.payload != nullptr && build.payload_kind == CCCL_PAYLOAD_CUBIN));
  CHECK(build.payload_size > 0);
  CHECK(build.runtime_policy != nullptr);
  CHECK(build.runtime_policy_size > 0);
  REQUIRE(build.compact_init_kernel_lowered_name != nullptr);
  CHECK(build.compact_init_kernel_lowered_name[0] != '\0');
  REQUIRE(build.sweep_kernel_lowered_name != nullptr);
  CHECK(build.sweep_kernel_lowered_name[0] != '\0');

  REQUIRE(CUDA_SUCCESS == cccl_device_unique_by_key_cleanup(&build));
}

C2H_TEST("UniqueByKey compile/load round-trip", "[unique_by_key][serialization]")
{
  using T = int32_t;

  constexpr int device_id = 0;
  const auto& build_info  = BuildInformation<device_id>::init();

  const bool deferred = GENERATE(false, true);
  cccl_op_t op        = make_well_known_unique_binary_predicate();
  if (deferred)
  {
    op      = {};
    op.type = CCCL_STATELESS;
    op.name = "op";
  }
  pointer_t<T> dummy_keys_in(1);
  pointer_t<T> dummy_values_in(1);
  pointer_t<T> dummy_keys_out(1);
  pointer_t<T> dummy_values_out(1);
  pointer_t<uint64_t> dummy_num_selected_out(1);

  BuildResultT build{};
  REQUIRE(
    CUDA_SUCCESS
    == cccl_device_unique_by_key_compile(
      &build,
      dummy_keys_in,
      dummy_values_in,
      dummy_keys_out,
      dummy_values_out,
      dummy_num_selected_out,
      op,
      build_info.get_cc_major(),
      build_info.get_cc_minor(),
      build_info.get_cub_path(),
      build_info.get_thrust_path(),
      build_info.get_libcudacxx_path(),
      build_info.get_ctk_path(),
      nullptr));

  REQUIRE(build.payload != nullptr);
  REQUIRE(build.payload_kind == (deferred ? CCCL_PAYLOAD_LTOIR : CCCL_PAYLOAD_CUBIN));
  REQUIRE(build.payload_size > 0);
  REQUIRE(build.compact_init_kernel_lowered_name != nullptr);
  REQUIRE(build.sweep_kernel_lowered_name != nullptr);
  CHECK(build.library == nullptr);
  CHECK(build.compact_init_kernel == nullptr);

  void* serialized       = nullptr;
  size_t serialized_size = 0;
  REQUIRE(CUDA_SUCCESS == cccl_device_unique_by_key_serialize(&build, &serialized, &serialized_size));
  REQUIRE(CUDA_SUCCESS == cccl_device_unique_by_key_cleanup(&build));
  build = {};
  REQUIRE(CUDA_SUCCESS == cccl_device_unique_by_key_deserialize(&build, serialized, serialized_size));
  cccl_serialization_buffer_free(serialized);
  CHECK(build.description_bytes_per_tile == 2 * sizeof(uint64_t));
  CHECK(build.payload_bytes_per_tile == 0);

  operation_t predicate;
  if (deferred)
  {
    REQUIRE(build.payload_kind == CCCL_PAYLOAD_LTOIR);
    predicate        = make_operation("op", get_unique_by_key_op(get_type_info<T>().type));
    op               = predicate;
    const void* blob = op.code;
    REQUIRE(CUDA_SUCCESS == cccl_device_unique_by_key_link_ltoir(&build, &blob, &op.code_size, 1));
  }
  REQUIRE(CUDA_SUCCESS == cccl_device_unique_by_key_load(&build));
  REQUIRE(build.library != nullptr);
  CHECK(build.compact_init_kernel != nullptr);
  CHECK(build.sweep_kernel != nullptr);

  constexpr std::size_t n = 1 << 16;
  // Consecutive pairs of equal keys span multiple tiles.
  std::vector<T> input_keys(n);
  std::vector<T> input_values(n);
  for (std::size_t i = 0; i < n; ++i)
  {
    input_keys[i]   = static_cast<T>(i / 2);
    input_values[i] = static_cast<T>(i);
  }
  pointer_t<T> keys_in(input_keys);
  pointer_t<T> values_in(input_values);
  pointer_t<T> keys_out(n);
  pointer_t<T> values_out(n);
  pointer_t<uint64_t> num_selected_out(1);
  CUstream null_stream      = nullptr;
  size_t temp_storage_bytes = 0;

  REQUIRE(
    CUDA_SUCCESS
    == cccl_device_unique_by_key(
      build,
      nullptr,
      &temp_storage_bytes,
      keys_in,
      values_in,
      keys_out,
      values_out,
      num_selected_out,
      op,
      n,
      null_stream));
  const pointer_t<uint8_t> temp_storage(temp_storage_bytes);
  REQUIRE(
    CUDA_SUCCESS
    == cccl_device_unique_by_key(
      build,
      temp_storage.ptr,
      &temp_storage_bytes,
      keys_in,
      values_in,
      keys_out,
      values_out,
      num_selected_out,
      op,
      n,
      null_stream));

  REQUIRE(num_selected_out[0] == n / 2);
  const std::vector<T> result_keys   = keys_out;
  const std::vector<T> result_values = values_out;
  for (std::size_t i = 0; i < n / 2; ++i)
  {
    REQUIRE(result_keys[i] == input_keys[2 * i]);
    REQUIRE(result_values[i] == input_values[2 * i]);
  }

  REQUIRE(CUDA_SUCCESS == cccl_device_unique_by_key_cleanup(&build));
}
#endif // CCCL_C_PARALLEL_V2
