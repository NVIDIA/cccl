//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <numeric>
#include <optional> // std::optional
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <cuda_runtime.h>

#include "algorithm_execution.h"
#include "build_result_caching.h"
#include "test_util.h"
#ifndef CCCL_C_PARALLEL_V2
#  include "../src/util/scan_tile_state_probe.h"
#  include <cccl/c/serialization.h>
#endif // CCCL_C_PARALLEL_V2
#include <cccl/c/scan.h>
#include <cccl/c/types.h>

using BuildResultT = cccl_device_scan_build_result_t;

struct scan_cleanup
{
  CUresult operator()(BuildResultT* build_data) const noexcept
  {
    return cccl_device_scan_cleanup(build_data);
  }
};

static std::string init_kind_as_key(cccl_init_kind_t k)
{
  switch (k)
  {
    case cccl_init_kind_t::CCCL_NO_INIT:
      return "NONE";
    case cccl_init_kind_t::CCCL_FUTURE_VALUE_INIT:
      return "FUT";
    case cccl_init_kind_t::CCCL_VALUE_INIT:
      return "VAL";
  }

  throw std::runtime_error("Invalid init kind");
}

template <typename T>
std::optional<std::string> make_scan_key(bool inclusive, cccl_init_kind_t init_kind)
{
  const std::string parts[] = {
    KeyBuilder::type_as_key<T>(), KeyBuilder::bool_as_key(inclusive), init_kind_as_key(init_kind)};
  return KeyBuilder::join(parts);
}

using scan_deleter       = BuildResultDeleter<BuildResultT, scan_cleanup>;
using scan_build_cache_t = build_cache_t<std::string, result_wrapper_t<BuildResultT, scan_deleter>>;

template <typename Tag>
auto& get_cache()
{
  return fixture<scan_build_cache_t, Tag>::get_or_create().get_value();
}

template <bool Disable75SassCheck = false, bool DisableForOtherArches = false>
struct scan_build
{
  CUresult operator()(
    BuildResultT* build_ptr,
    bool inclusive,
    cccl_init_kind_t init_kind,
    cccl_iterator_t input,
    cccl_iterator_t output,
    uint64_t,
    cccl_op_t op,
    cccl_value_t init,
    int cc_major,
    int cc_minor,
    const char* cub_path,
    const char* thrust_path,
    const char* libcudacxx_path,
    const char* ctk_path) const noexcept
  {
    return cccl_device_scan_build(
      build_ptr,
      input,
      output,
      op,
      init.type,
      inclusive,
      init_kind,
      cc_major,
      cc_minor,
      cub_path,
      thrust_path,
      libcudacxx_path,
      ctk_path);
  }

  CUresult operator()(
    BuildResultT* build_ptr,
    bool inclusive,
    cccl_init_kind_t init_kind,
    cccl_iterator_t input,
    cccl_iterator_t output,
    uint64_t,
    cccl_op_t op,
    cccl_iterator_t init,
    int cc_major,
    int cc_minor,
    const char* cub_path,
    const char* thrust_path,
    const char* libcudacxx_path,
    const char* ctk_path) const noexcept
  {
    return cccl_device_scan_build(
      build_ptr,
      input,
      output,
      op,
      init.value_type,
      inclusive,
      init_kind,
      cc_major,
      cc_minor,
      cub_path,
      thrust_path,
      libcudacxx_path,
      ctk_path);
  }

  CUresult operator()(
    BuildResultT* build_ptr,
    bool inclusive,
    cccl_init_kind_t init_kind,
    cccl_iterator_t input,
    cccl_iterator_t output,
    uint64_t,
    cccl_op_t op,
    void* /*init*/,
    int cc_major,
    int cc_minor,
    const char* cub_path,
    const char* thrust_path,
    const char* libcudacxx_path,
    const char* ctk_path) const noexcept
  {
    return cccl_device_scan_build(
      build_ptr,
      input,
      output,
      op,
      input.value_type, // The type is used to determine the accumulator type
      inclusive,
      init_kind,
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
    return !(Disable75SassCheck && DisableForOtherArches) && (!Disable75SassCheck || cc_major > 7) && cc_major < 9;
  }
};

struct scan_run
{
  template <typename... Ts>
  CUresult operator()(
    BuildResultT build,
    void* temp_storage,
    size_t* temp_storage_nbytes,
    bool inclusive,
    cccl_init_kind_t /*init_kind*/,
    Ts... args) const noexcept
  {
    if (inclusive)
    {
      return cccl_device_inclusive_scan(build, temp_storage, temp_storage_nbytes, args...);
    }
    return cccl_device_exclusive_scan(build, temp_storage, temp_storage_nbytes, args...);
  }
};

struct scan_run_future_value
{
  template <typename... Ts>
  CUresult operator()(
    BuildResultT build,
    void* temp_storage,
    size_t* temp_storage_nbytes,
    bool inclusive,
    cccl_init_kind_t /*init_kind*/,
    Ts... args) const noexcept
  {
    if (inclusive)
    {
      return cccl_device_inclusive_scan_future_value(build, temp_storage, temp_storage_nbytes, args...);
    }
    return cccl_device_exclusive_scan_future_value(build, temp_storage, temp_storage_nbytes, args...);
  }
};

struct scan_run_no_init
{
  template <typename... Rest>
  CUresult operator()(
    BuildResultT build,
    void* temp_storage,
    size_t* temp_storage_nbytes,
    bool /*inclusive*/,
    cccl_init_kind_t /*init_kind*/,
    cccl_iterator_t d_in,
    cccl_iterator_t d_out,
    uint64_t num_items,
    cccl_op_t op,
    void* /*init*/,
    Rest... args) const noexcept
  {
    return cccl_device_inclusive_scan_no_init(
      build, temp_storage, temp_storage_nbytes, d_in, d_out, num_items, op, args...);
  }
};

template <bool Disable75SassCheck    = false,
          bool DisableForOtherArches = false,
          typename BuildCache        = scan_build_cache_t,
          typename KeyT              = std::string>
void scan(cccl_iterator_t input,
          cccl_iterator_t output,
          uint64_t num_items,
          cccl_op_t op,
          cccl_value_t init,
          bool inclusive,
          std::optional<BuildCache>& cache,
          const std::optional<KeyT>& lookup_key)
{
  AlgorithmExecute<BuildResultT,
                   scan_build<Disable75SassCheck, DisableForOtherArches>,
                   scan_cleanup,
                   scan_run,
                   BuildCache,
                   KeyT>(
    cache, lookup_key, inclusive, cccl_init_kind_t::CCCL_VALUE_INIT, input, output, num_items, op, init);
}

template <bool Disable75SassCheck    = false,
          bool DisableForOtherArches = false,
          typename BuildCache        = scan_build_cache_t,
          typename KeyT              = std::string>
void scan(cccl_iterator_t input,
          cccl_iterator_t output,
          uint64_t num_items,
          cccl_op_t op,
          cccl_iterator_t init,
          bool inclusive,
          std::optional<BuildCache>& cache,
          const std::optional<KeyT>& lookup_key)
{
  AlgorithmExecute<BuildResultT,
                   scan_build<Disable75SassCheck, DisableForOtherArches>,
                   scan_cleanup,
                   scan_run_future_value,
                   BuildCache,
                   KeyT>(
    cache, lookup_key, inclusive, cccl_init_kind_t::CCCL_FUTURE_VALUE_INIT, input, output, num_items, op, init);
}

template <bool Disable75SassCheck    = false,
          bool DisableForOtherArches = false,
          typename BuildCache        = scan_build_cache_t,
          typename KeyT              = std::string>
void scan(cccl_iterator_t input,
          cccl_iterator_t output,
          uint64_t num_items,
          cccl_op_t op,
          bool inclusive,
          std::optional<BuildCache>& cache,
          const std::optional<KeyT>& lookup_key)
{
  AlgorithmExecute<BuildResultT,
                   scan_build<Disable75SassCheck, DisableForOtherArches>,
                   scan_cleanup,
                   scan_run_no_init,
                   BuildCache,
                   KeyT>(
    cache, lookup_key, inclusive, cccl_init_kind_t::CCCL_NO_INIT, input, output, num_items, op, nullptr);
}

// ==============
//   Test section
// ==============

using integral_types = c2h::type_list<int32_t, uint32_t, int64_t, uint64_t>;
struct Scan_IntegralTypes_Fixture_Tag;
C2H_TEST("Scan works with integral types", "[scan]", integral_types)
{
  using T = c2h::get<0, TestType>;

  const std::size_t num_items = GENERATE(0, 42, take(4, random(1 << 12, 1 << 16)));
  const operation_t op        = make_operation("op", get_reduce_op(get_type_info<T>().type));
  const std::vector<T> input  = generate<T>(num_items);
  const std::vector<T> output(num_items, 0);
  pointer_t<T> input_ptr(input);
  pointer_t<T> output_ptr(output);
  value_t<T> init{T{42}};

  auto& build_cache    = get_cache<Scan_IntegralTypes_Fixture_Tag>();
  const auto& test_key = make_scan_key<T>(false, cccl_init_kind_t::CCCL_VALUE_INIT);

  scan(input_ptr, output_ptr, num_items, op, init, false, build_cache, test_key);

  std::vector<T> expected(num_items, 0);
  std::exclusive_scan(input.begin(), input.end(), expected.begin(), init.value);
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<T>(output_ptr));
  }
}

struct Scan_IntegralTypes_WellKnown_Fixture_Tag;
C2H_TEST("Scan works with integral types with well-known operations", "[scan][well_known]", integral_types)
{
  using T = c2h::get<0, TestType>;

  const std::size_t num_items = GENERATE(0, 42, take(4, random(1 << 12, 1 << 16)));
  const cccl_op_t op          = make_well_known_binary_operation();
  const std::vector<T> input  = generate<T>(num_items);
  const std::vector<T> output(num_items, 0);
  pointer_t<T> input_ptr(input);
  pointer_t<T> output_ptr(output);
  value_t<T> init{T{42}};

  auto& build_cache    = get_cache<Scan_IntegralTypes_WellKnown_Fixture_Tag>();
  const auto& test_key = make_scan_key<T>(false, cccl_init_kind_t::CCCL_VALUE_INIT);

  scan(input_ptr, output_ptr, num_items, op, init, false, build_cache, test_key);

  std::vector<T> expected(num_items, 0);
  std::exclusive_scan(input.begin(), input.end(), expected.begin(), init.value);
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<T>(output_ptr));
  }
}

#if _CCCL_HAS_NVBF16()
// Regression test for NVIDIA/cccl#11448: the well-known plus operation on bfloat16 takes CUB's SIMD thread
// reduction, whose packed bfloat16 intrinsics NVRTC 12.x miscompiles on aarch64 hosts unless scan makes cuda_bf16.h
// provide its own definitions.
struct Scan_BFloat16_WellKnown_Fixture_Tag;
C2H_TEST("Scan works with bfloat16 with well-known operations", "[scan][well_known]")
{
  using T = __nv_bfloat16;

  // Keep every prefix sum below 256: bfloat16 has only 8 significand bits, so larger integers are not exact.
  const std::size_t num_items = GENERATE(10, 42, 200);
  const bool inclusive        = GENERATE(false, true);
  const cccl_op_t op          = make_well_known_binary_operation();
  const std::vector<T> input(num_items, T{1});
  const std::vector<T> output(num_items, T{0});
  pointer_t<T> input_ptr(input);
  pointer_t<T> output_ptr(output);
  value_t<T> init{T{0}};

  auto& build_cache    = get_cache<Scan_BFloat16_WellKnown_Fixture_Tag>();
  const auto& test_key = make_scan_key<T>(inclusive, cccl_init_kind_t::CCCL_VALUE_INIT);

  scan(input_ptr, output_ptr, num_items, op, init, inclusive, build_cache, test_key);

  const std::vector<T> result(output_ptr);
  for (std::size_t i = 0; i < num_items; ++i)
  {
    const float expected = static_cast<float>(inclusive ? i + 1 : i);
    REQUIRE(float{result[i]} == expected);
  }
}
#endif // _CCCL_HAS_NVBF16()

struct InclusiveScan_IntegralTypes_Fixture_Tag;
C2H_TEST("Inclusive Scan works with integral types", "[scan]", integral_types)
{
  using T = c2h::get<0, TestType>;

  const std::size_t num_items = GENERATE(0, 42, take(4, random(1 << 12, 1 << 16)));
  const operation_t op        = make_operation("op", get_reduce_op(get_type_info<T>().type));
  const std::vector<T> input  = generate<T>(num_items);
  const std::vector<T> output(num_items, 0);
  pointer_t<T> input_ptr(input);
  pointer_t<T> output_ptr(output);
  value_t<T> init{T{42}};

  auto& build_cache    = get_cache<InclusiveScan_IntegralTypes_Fixture_Tag>();
  const auto& test_key = make_scan_key<T>(true, cccl_init_kind_t::CCCL_VALUE_INIT);

  scan(input_ptr, output_ptr, num_items, op, init, true, build_cache, test_key);

  std::vector<T> expected(num_items, 0);
  std::inclusive_scan(input.begin(), input.end(), expected.begin(), std::plus<>{}, init.value);
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<T>(output_ptr));
  }
}

struct pair
{
  short a;
  size_t b;

  bool operator==(const pair& other) const
  {
    return a == other.a && b == other.b;
  }
};

struct Scan_CustomTypes_Fixture_Tag;
C2H_TEST("Scan works with custom types", "[scan]")
{
  const std::size_t num_items = GENERATE(0, 42, take(4, random(1 << 12, 1 << 24)));

  const operation_t op        = make_operation("op",
                                               R"(struct pair { short a; size_t b; };
extern "C" __device__ void op(void* lhs_ptr, void* rhs_ptr, void* out_ptr) {
  pair* lhs = static_cast<pair*>(lhs_ptr);
  pair* rhs = static_cast<pair*>(rhs_ptr);
  pair* out = static_cast<pair*>(out_ptr);
  *out = pair{ lhs->a + rhs->a, lhs->b + rhs->b };
})");
  const std::vector<short> a  = generate<short>(num_items);
  const std::vector<size_t> b = generate<size_t>(num_items);
  std::vector<pair> input(num_items);
  const std::vector<pair> output(num_items);
  for (std::size_t i = 0; i < num_items; ++i)
  {
    input[i] = pair{a[i], b[i]};
  }
  pointer_t<pair> input_ptr(input);
  pointer_t<pair> output_ptr(output);
  value_t<pair> init{pair{4, 2}};

  auto& build_cache    = get_cache<Scan_CustomTypes_Fixture_Tag>();
  const auto& test_key = make_scan_key<pair>(false, cccl_init_kind_t::CCCL_VALUE_INIT);

  scan<true>(input_ptr, output_ptr, num_items, op, init, false, build_cache, test_key);

  std::vector<pair> expected(num_items, {0, 0});
  std::exclusive_scan(input.begin(), input.end(), expected.begin(), init.value, [](const pair& lhs, const pair& rhs) {
    return pair{short(lhs.a + rhs.a), lhs.b + rhs.b};
  });
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<pair>(output_ptr));
  }
}

struct Scan_CustomTypes_WellKnown_Fixture_Tag;
C2H_TEST("Scan works with custom types with well-known operations", "[scan][well_known]")
{
  const std::size_t num_items = GENERATE(0, 42, take(4, random(1 << 12, 1 << 24)));

  const operation_t op_state  = make_operation("op",
                                               R"(struct pair { short a; size_t b; };
extern "C" __device__ void op(void* lhs_ptr, void* rhs_ptr, void* out_ptr) {
  pair* lhs = static_cast<pair*>(lhs_ptr);
  pair* rhs = static_cast<pair*>(rhs_ptr);
  pair* out = static_cast<pair*>(out_ptr);
  *out = pair{ lhs->a + rhs->a, lhs->b + rhs->b };
})");
  cccl_op_t op                = op_state;
  op.type                     = cccl_op_kind_t::CCCL_PLUS;
  const std::vector<short> a  = generate<short>(num_items);
  const std::vector<size_t> b = generate<size_t>(num_items);
  std::vector<pair> input(num_items);
  const std::vector<pair> output(num_items);
  for (std::size_t i = 0; i < num_items; ++i)
  {
    input[i] = pair{a[i], b[i]};
  }
  pointer_t<pair> input_ptr(input);
  pointer_t<pair> output_ptr(output);
  value_t<pair> init{pair{4, 2}};

  auto& build_cache    = get_cache<Scan_CustomTypes_WellKnown_Fixture_Tag>();
  const auto& test_key = make_scan_key<pair>(false, cccl_init_kind_t::CCCL_VALUE_INIT);

  scan<true>(input_ptr, output_ptr, num_items, op, init, false, build_cache, test_key);

  std::vector<pair> expected(num_items, {0, 0});
  std::exclusive_scan(input.begin(), input.end(), expected.begin(), init.value, [](const pair& lhs, const pair& rhs) {
    return pair{short(lhs.a + rhs.a), lhs.b + rhs.b};
  });
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<pair>(output_ptr));
  }
}

struct Scan_InputIterators_Fixture_Tag;
C2H_TEST("Scan works with input iterators", "[scan]")
{
  const std::size_t num_items = GENERATE(1, 42, take(4, random(1 << 12, 1 << 16)));
  const operation_t op        = make_operation("op", get_reduce_op(get_type_info<int>().type));
  iterator_t<int, counting_iterator_state_t<int>> input_it = make_counting_iterator<int>("int");
  input_it.state.value                                     = 0;
  pointer_t<int> output_it(num_items);
  value_t<int> init{42};

  auto& build_cache    = get_cache<Scan_InputIterators_Fixture_Tag>();
  const auto& test_key = make_scan_key<int>(false, cccl_init_kind_t::CCCL_VALUE_INIT);

  scan(input_it, output_it, num_items, op, init, false, build_cache, test_key);

  // vector storing a sequence of values 0, 1, 2, ..., num_items - 1
  std::vector<int> input(num_items);
  std::iota(input.begin(), input.end(), 0);

  std::vector<int> expected(num_items);
  std::exclusive_scan(input.begin(), input.end(), expected.begin(), init.value);
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<int>(output_it));
  }
}

struct Scan_OutputIterators_Fixture_Tag;
C2H_TEST("Scan works with output iterators", "[scan]")
{
  const int num_items  = GENERATE(1, 42, take(4, random(1 << 12, 1 << 16)));
  const operation_t op = make_operation("op", get_reduce_op(get_type_info<int>().type));
  iterator_t<int, random_access_iterator_state_t<int>> output_it =
    make_random_access_iterator<int>(iterator_kind::OUTPUT, "int", "out", " * 2");
  const std::vector<int> input = generate<int>(num_items);
  pointer_t<int> input_it(input);
  const pointer_t<int> inner_output_it(num_items);
  output_it.state.data = inner_output_it.ptr;
  value_t<int> init{42};

  auto& build_cache    = get_cache<Scan_OutputIterators_Fixture_Tag>();
  const auto& test_key = make_scan_key<int>(false, cccl_init_kind_t::CCCL_VALUE_INIT);

  scan(input_it, output_it, num_items, op, init, false, build_cache, test_key);

  std::vector<int> expected(num_items);
  std::exclusive_scan(input.begin(), input.end(), expected.begin(), init.value);

  std::transform(expected.begin(), expected.end(), expected.begin(), [](int x) {
    return x * 2;
  });
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<int>(inner_output_it));
  }
}

struct Scan_ReverseInputIterators_Fixture_Tag;
C2H_TEST("Scan works with reverse input iterators", "[scan]")
{
  const std::size_t num_items = GENERATE(1, 42, take(4, random(1 << 12, 1 << 16)));
  const operation_t op        = make_operation("op", get_reduce_op(get_type_info<int>().type));
  iterator_t<int, random_access_iterator_state_t<int>> input_it =
    make_reverse_iterator<int>(iterator_kind::INPUT, "int");
  std::vector<int> input = generate<int>(num_items);
  const pointer_t<int> input_ptr(input);
  input_it.state.data = input_ptr.ptr + num_items - 1;
  pointer_t<int> output_it(num_items);
  value_t<int> init{42};

  auto& build_cache    = get_cache<Scan_ReverseInputIterators_Fixture_Tag>();
  const auto& test_key = make_scan_key<int>(false, cccl_init_kind_t::CCCL_VALUE_INIT);

  scan(input_it, output_it, num_items, op, init, false, build_cache, test_key);

  std::vector<int> expected(num_items);
  std::exclusive_scan(input.rbegin(), input.rend(), expected.begin(), init.value);
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<int>(output_it));
  }
}

struct Scan_ReverseOutputIterators_Fixture_Tag;
C2H_TEST("Scan works with reverse output iterators", "[scan]")
{
  const int num_items  = GENERATE(1, 42, take(4, random(1 << 12, 1 << 16)));
  const operation_t op = make_operation("op", get_reduce_op(get_type_info<int>().type));
  iterator_t<int, random_access_iterator_state_t<int>> output_it =
    make_reverse_iterator<int>(iterator_kind::OUTPUT, "int", "out");
  const std::vector<int> input = generate<int>(num_items);
  pointer_t<int> input_it(input);
  const pointer_t<int> inner_output_it(num_items);
  output_it.state.data = inner_output_it.ptr + num_items - 1;
  value_t<int> init{42};

  auto& build_cache    = get_cache<Scan_ReverseOutputIterators_Fixture_Tag>();
  const auto& test_key = make_scan_key<int>(false, cccl_init_kind_t::CCCL_VALUE_INIT);

  scan(input_it, output_it, num_items, op, init, false, build_cache, test_key);

  std::vector<int> expected(num_items);
  std::exclusive_scan(input.begin(), input.end(), expected.rbegin(), init.value);

  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<int>(inner_output_it));
  }
}

struct Scan_InputOutputIterators_Fixture_Tag;
C2H_TEST("Scan works with input and output iterators", "[scan]")
{
  const int num_items  = GENERATE(1, 42, take(4, random(1 << 12, 1 << 16)));
  const operation_t op = make_operation("op", get_reduce_op(get_type_info<int>().type));
  iterator_t<int, constant_iterator_state_t<int>> input_it = make_constant_iterator<int>("int");
  input_it.state.value                                     = 1;
  iterator_t<int, random_access_iterator_state_t<int>> output_it =
    make_random_access_iterator<int>(iterator_kind::OUTPUT, "int", "out", " * 2");
  const pointer_t<int> inner_output_it(num_items);
  output_it.state.data = inner_output_it.ptr;
  value_t<int> init{42};

  auto& build_cache    = get_cache<Scan_InputOutputIterators_Fixture_Tag>();
  const auto& test_key = make_scan_key<int>(false, cccl_init_kind_t::CCCL_VALUE_INIT);

  scan(input_it, output_it, num_items, op, init, false, build_cache, test_key);

  std::vector<int> expected(num_items, 1);
  std::exclusive_scan(expected.begin(), expected.end(), expected.begin(), init.value);
  std::transform(expected.begin(), expected.end(), expected.begin(), [](int x) {
    return x * 2;
  });
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<int>(inner_output_it));
  }
}

C2H_TEST("Scan works with C++ source operations", "[scan]")
{
  using T = int32_t;

  const std::size_t num_items = GENERATE(42, 1337, 42000);

  // Create operation from C++ source instead of LTO-IR
  const std::string cpp_source = R"(
    extern "C" __device__ void op(void* a, void* b, void* out) {
      int* ia = (int*)a;
      int* ib = (int*)b;
      int* iout = (int*)out;
      *iout = *ia + *ib;
    }
  )";

  const operation_t op = make_cpp_operation("op", cpp_source);

  const std::vector<T> input = generate<T>(num_items);
  pointer_t<T> input_ptr(input);
  pointer_t<T> output_ptr(num_items);
  value_t<T> init{T{42}};

  // Test key including flag that this uses C++ source
  const std::optional<std::string> test_key = std::format("cpp_source_test_{}_{}", num_items, typeid(T).name());

  auto& cache                                 = get_cache<integral_types>();
  std::optional<scan_build_cache_t> cache_opt = cache;
  scan(input_ptr, output_ptr, num_items, op, init, false, cache_opt, test_key);

  const std::vector<T> output = output_ptr;
  std::vector<T> expected(num_items);
  std::exclusive_scan(input.begin(), input.end(), expected.begin(), init.value);
  REQUIRE(output == expected);
}

struct Scan_FloatingPointTypes_Fixture_Tag;
using floating_point_types = c2h::type_list<
#if _CCCL_HAS_NVFP16()
  __half,
#endif
  float,
  double>;
C2H_TEST("Scan works with floating point types", "[scan]", floating_point_types)
{
  using T = c2h::get<0, TestType>;

  // Use small input sizes and values to avoid floating point precision issues.
  const std::size_t num_items = GENERATE(10, 42, 1025);
  const operation_t op        = make_operation("op", get_reduce_op(get_type_info<T>().type));
  const std::vector<T> input(num_items, T{1});

  pointer_t<T> input_ptr(input);
  pointer_t<T> output_ptr(num_items);
  value_t<T> init{T{42}};

  auto& build_cache    = get_cache<Scan_FloatingPointTypes_Fixture_Tag>();
  const auto& test_key = make_scan_key<T>(false, cccl_init_kind_t::CCCL_VALUE_INIT);

  // FIXME: figure out why scan spills to lmem for double
  scan<std::is_same_v<T, double>, true>(input_ptr, output_ptr, num_items, op, init, false, build_cache, test_key);

  const std::vector<T> output = output_ptr;
  std::vector<T> expected(num_items);
  std::exclusive_scan(input.begin(), input.end(), expected.begin(), init.value);
  REQUIRE_APPROX_EQ(output, expected);
}

C2H_TEST("Scan works with C++ source operations using custom headers", "[scan]")
{
  using T = int32_t;

  const std::size_t num_items = GENERATE(42, 1337, 42000);

  // Create operation from C++ source that uses the identity function from header
  const std::string cpp_source = R"(
    #include "test_identity.h"
    extern "C" __device__ void op(void* a, void* b, void* out) {
      int* ia = (int*)a;
      int* ib = (int*)b;
      int* iout = (int*)out;
      int val_a = test_identity(*ia);
      int val_b = test_identity(*ib);
      *iout = val_a + val_b;
    }
  )";

  const operation_t op = make_cpp_operation("op", cpp_source);

  const std::vector<T> input = generate<T>(num_items);
  pointer_t<T> input_ptr(input);
  pointer_t<T> output_ptr(num_items);
  value_t<T> init{T{42}};

  // Test _ex version with custom build configuration
  const char* extra_flags[]      = {"-DTEST_IDENTITY_ENABLED"};
  const char* extra_dirs[]       = {TEST_INCLUDE_PATH};
  const cccl_build_config config = make_build_config(extra_flags, 1, extra_dirs, 1);

  // Build with _ex version
  cccl_device_scan_build_result_t build{};
  const auto& build_info = BuildInformation<>::init();
  REQUIRE(
    CUDA_SUCCESS
    == cccl_device_scan_build_ex(
      &build,
      input_ptr,
      output_ptr,
      op,
      get_type_info<T>(),
      true,
      cccl_init_kind_t::CCCL_VALUE_INIT,
      build_info.get_cc_major(),
      build_info.get_cc_minor(),
      build_info.get_cub_path(),
      build_info.get_thrust_path(),
      build_info.get_libcudacxx_path(),
      build_info.get_ctk_path(),
      &config));

  // Execute the scan
  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;
  REQUIRE(CUDA_SUCCESS
          == cccl_device_inclusive_scan(
            build, d_temp_storage, &temp_storage_bytes, input_ptr, output_ptr, num_items, op, init, CU_STREAM_LEGACY));
  const pointer_t<char> temp_storage(temp_storage_bytes);
  d_temp_storage = static_cast<void*>(temp_storage.ptr);
  REQUIRE(CUDA_SUCCESS
          == cccl_device_inclusive_scan(
            build, d_temp_storage, &temp_storage_bytes, input_ptr, output_ptr, num_items, op, init, CU_STREAM_LEGACY));

  // Verify results
  std::vector<T> expected(num_items, 0);
  std::inclusive_scan(input.begin(), input.end(), expected.begin(), std::plus<>{}, init.value);
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<T>(output_ptr));
  }

  // Cleanup
  REQUIRE(CUDA_SUCCESS == cccl_device_scan_cleanup(&build));
}

struct Scan_FutureInitValue_Fixture_Tag;
C2H_TEST("Scan works with future init value", "[scan]")
{
  using T = int32_t;

  const std::size_t num_items = GENERATE(0, 42, take(4, random(1 << 12, 1 << 16)));
  const operation_t op        = make_operation("op", get_reduce_op(get_type_info<T>().type));
  const std::vector<T> input  = generate<T>(num_items);
  const std::vector<T> output(num_items, 0);
  pointer_t<T> input_ptr(input);
  pointer_t<T> output_ptr(output);
  const T init{42};
  pointer_t<T> init_ptr(std::vector<T>{init});

  auto& build_cache    = get_cache<Scan_FutureInitValue_Fixture_Tag>();
  const auto& test_key = make_scan_key<T>(false, cccl_init_kind_t::CCCL_FUTURE_VALUE_INIT);

  scan(input_ptr, output_ptr, num_items, op, init_ptr, false, build_cache, test_key);

  std::vector<T> expected(num_items, 0);
  std::exclusive_scan(input.begin(), input.end(), expected.begin(), init);
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<T>(output_ptr));
  }
}

struct Scan_NoInitValue_Fixture_Tag;
C2H_TEST("Scan works with no init value", "[scan]")
{
  using T = uint32_t;

  const std::size_t num_items = GENERATE(0, 42, take(4, random(1 << 12, 1 << 16)));
  const operation_t op        = make_operation("op", get_reduce_op(get_type_info<T>().type));
  const std::vector<T> input  = generate<T>(num_items);
  const std::vector<T> output(num_items, 0);
  pointer_t<T> input_ptr(input);
  pointer_t<T> output_ptr(output);

  auto& build_cache    = get_cache<Scan_NoInitValue_Fixture_Tag>();
  const auto& test_key = make_scan_key<T>(true, cccl_init_kind_t::CCCL_NO_INIT);

  scan(input_ptr, output_ptr, num_items, op, true, build_cache, test_key);

  std::vector<T> expected(num_items, 0);
  std::inclusive_scan(input.begin(), input.end(), expected.begin());
  if (num_items > 0)
  {
    REQUIRE(expected == std::vector<T>(output_ptr));
  }
}

#ifndef CCCL_C_PARALLEL_V2
C2H_TEST("Scan tile probe requires two complete unsigned sizes", "[scan][tile_state]")
{
  using cccl::detail::decode_scan_tile_probe;
  const auto packed = decode_scan_tile_probe("_Z22cccl_c_scan_tile_probeILy8ELy0EE");
  REQUIRE((packed && packed->description == 8 && packed->payload == 0));
  const auto split = decode_scan_tile_probe("_Z22cccl_c_scan_tile_probeILy4ELy32EE");
  REQUIRE((split && split->description == 4 && split->payload == 32));

  for (const auto* name :
       {"",
        "_Z21cccl_c_scan_tile_probeILy8ELy0EE",
        "_Z22cccl_c_scan_tile_otherILy8ELy0EE",
        "_Z22cccl_c_scan_tile_probeILm8ELy0EE",
        "_Z22cccl_c_scan_tile_probeILy8ELm0EE",
        "_Z22cccl_c_scan_tile_probeILy0ELy0EE",
        "_Z22cccl_c_scan_tile_probeILy8ELyEE",
        "_Z22cccl_c_scan_tile_probeILy8ELy-1EE",
        "_Z22cccl_c_scan_tile_probeILy8ELy00EE",
        "_Z22cccl_c_scan_tile_probeILy8ELy32xEE",
        "_Z22cccl_c_scan_tile_probeILy8ELy0E",
        "_Z22cccl_c_scan_tile_probeILy8ELy0EE_",
        "_Z22cccl_c_scan_tile_probeILy18446744073709551616ELy0EE",
        "_Z22cccl_c_scan_tile_probeILy4ELy18446744073709551616EE"})
  {
    CAPTURE(name);
    CHECK_FALSE(decode_scan_tile_probe(name));
  }
}

static void round_trip_scan_build(BuildResultT& build)
{
  void* serialized       = nullptr;
  size_t serialized_size = 0;
  REQUIRE(CUDA_SUCCESS == cccl_device_scan_serialize(&build, &serialized, &serialized_size));
  REQUIRE(CUDA_SUCCESS == cccl_device_scan_cleanup(&build));
  build = {};
  REQUIRE(CUDA_SUCCESS == cccl_device_scan_deserialize(&build, serialized, serialized_size));
  cccl_serialization_buffer_free(serialized);
}

C2H_TEST("Scan preserves separate tile payloads in deferred builds", "[scan][tile_state]")
{
  struct alignas(32) value
  {
    int data[8];
  };
  const auto& build_info  = BuildInformation<0>::init();
  constexpr std::size_t n = (1 << 16) + 1;
  pointer_t<value> input(std::vector<value>(n, value{{1}}));
  pointer_t<value> output(n);
  cccl_op_t op{};
  op.type = CCCL_STATELESS;
  op.name = "custom_op";

  BuildResultT build{};
  const auto compile_scan = [&](cccl_type_info init, cccl_iterator_t out, const cccl_build_config* config) {
    return cccl_device_scan_compile(
      &build,
      input,
      out,
      op,
      init,
      false,
      CCCL_VALUE_INIT,
      build_info.get_cc_major(),
      build_info.get_cc_minor(),
      build_info.get_cub_path(),
      build_info.get_thrust_path(),
      build_info.get_libcudacxx_path(),
      build_info.get_ctk_path(),
      config);
  };

  const auto type = get_type_info<value>();
  for (const cccl_type_info other :
       {cccl_type_info{16, 16, CCCL_STORAGE}, cccl_type_info{64, 32, CCCL_STORAGE}, cccl_type_info{32, 8, CCCL_STORAGE}})
  {
    CAPTURE(other.size, other.alignment);
    REQUIRE(compile_scan(other, output, nullptr) == CUDA_ERROR_INVALID_VALUE);
    cccl_iterator_t mismatched_output = output;
    mismatched_output.value_type      = other;
    REQUIRE(compile_scan(type, mismatched_output, nullptr) == CUDA_ERROR_INVALID_VALUE);
    CHECK(build.payload == nullptr);
  }

  // A renamed probe exercises the compatibility path without changing the kernels.
  const bool rename              = GENERATE(false, true);
  const char* flags[]            = {"-Dcccl_c_scan_tile_probe=renamed_probe"};
  const cccl_build_config config = make_build_config(flags, 1, nullptr, 0);
  REQUIRE(compile_scan(type, output, rename ? &config : nullptr) == CUDA_SUCCESS);
  round_trip_scan_build(build);
  REQUIRE(build.payload_kind == CCCL_PAYLOAD_LTOIR);
  CHECK(build.description_bytes_per_tile == sizeof(unsigned int));
  CHECK(build.payload_bytes_per_tile == sizeof(value));

  const operation_t add = make_operation("custom_op", R"(
extern "C" __device__ void custom_op(void* a, void* b, void* out)
{
  for (int i = 0; i < 8; ++i)
    static_cast<int*>(out)[i] = static_cast<int*>(a)[i] + static_cast<int*>(b)[i];
})");
  op                    = add;
  const void* blob      = op.code;
  REQUIRE(CUDA_SUCCESS == cccl_device_scan_link_ltoir(&build, &blob, &op.code_size, 1));
  REQUIRE(CUDA_SUCCESS == cccl_device_scan_load(&build));
  value_t<value> init{value{}};
  size_t bytes = 0;
  REQUIRE(CUDA_SUCCESS == cccl_device_exclusive_scan(build, nullptr, &bytes, input, output, n, op, init, nullptr));
  const pointer_t<uint8_t> storage(bytes);
  REQUIRE(CUDA_SUCCESS == cccl_device_exclusive_scan(build, storage.ptr, &bytes, input, output, n, op, init, nullptr));
  const std::vector<value> result = output;
  for (std::size_t i = 0; i < n; ++i)
  {
    REQUIRE(result[i].data[0] == static_cast<int>(i));
  }
  REQUIRE(CUDA_SUCCESS == cccl_device_scan_cleanup(&build));
}

C2H_TEST("Scan build result has serialization metadata populated", "[scan][serialization]")
{
  using T = int32_t;

  constexpr int device_id = 0;
  const auto& build_info  = BuildInformation<device_id>::init();

  const cccl_op_t op = make_well_known_binary_operation();
  pointer_t<T> in(1);
  pointer_t<T> out(1);
  value_t<T> init{T{0}};

  BuildResultT build{};
  REQUIRE(
    CUDA_SUCCESS
    == cccl_device_scan_build(
      &build,
      in,
      out,
      op,
      static_cast<cccl_value_t>(init).type,
      /*force_inclusive=*/false,
      CCCL_VALUE_INIT,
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
  REQUIRE(build.init_kernel_lowered_name != nullptr);
  CHECK(build.init_kernel_lowered_name[0] != '\0');
  REQUIRE(build.scan_kernel_lowered_name != nullptr);
  CHECK(build.scan_kernel_lowered_name[0] != '\0');

  REQUIRE(CUDA_SUCCESS == cccl_device_scan_cleanup(&build));
}

using scan_accumulators = c2h::type_list<int32_t, int64_t>;
C2H_TEST("Scan compile/load round-trip", "[scan][serialization]", scan_accumulators)
{
  using T = c2h::get<0, TestType>;

  constexpr int device_id = 0;
  const auto& build_info  = BuildInformation<device_id>::init();

  const cccl_op_t op = make_well_known_binary_operation();
  pointer_t<int32_t> dummy_in(1);
  pointer_t<T> dummy_out(1);
  value_t<T> init{T{0}};

  BuildResultT build{};
  REQUIRE(
    CUDA_SUCCESS
    == cccl_device_scan_compile(
      &build,
      dummy_in,
      dummy_out,
      op,
      static_cast<cccl_value_t>(init).type,
      /*force_inclusive=*/false,
      CCCL_VALUE_INIT,
      build_info.get_cc_major(),
      build_info.get_cc_minor(),
      build_info.get_cub_path(),
      build_info.get_thrust_path(),
      build_info.get_libcudacxx_path(),
      build_info.get_ctk_path(),
      nullptr));

  REQUIRE((build.payload != nullptr && build.payload_kind == CCCL_PAYLOAD_CUBIN));
  REQUIRE(build.payload_size > 0);
  REQUIRE(build.init_kernel_lowered_name != nullptr);
  REQUIRE(build.scan_kernel_lowered_name != nullptr);
  CHECK(build.library == nullptr);
  CHECK(build.init_kernel == nullptr);

  round_trip_scan_build(build);
  CHECK(build.description_bytes_per_tile == 2 * sizeof(T));
  CHECK(build.payload_bytes_per_tile == 0);

  REQUIRE(CUDA_SUCCESS == cccl_device_scan_load(&build));
  REQUIRE(build.library != nullptr);
  CHECK(build.init_kernel != nullptr);
  CHECK(build.scan_kernel != nullptr);

  constexpr std::size_t n = 1 << 16;
  // A wide accumulator must retain sums that exceed the input range.
  const std::vector<int32_t> input(n, sizeof(T) > sizeof(int32_t) ? 100000 : 1);
  pointer_t<int32_t> input_ptr(input);
  pointer_t<T> output_ptr(n);
  CUstream null_stream      = nullptr;
  size_t temp_storage_bytes = 0;

  REQUIRE(CUDA_SUCCESS
          == cccl_device_exclusive_scan(
            build, nullptr, &temp_storage_bytes, input_ptr, output_ptr, n, op, init, null_stream));
  const pointer_t<uint8_t> temp_storage(temp_storage_bytes);
  REQUIRE(CUDA_SUCCESS
          == cccl_device_exclusive_scan(
            build, temp_storage.ptr, &temp_storage_bytes, input_ptr, output_ptr, n, op, init, null_stream));

  std::vector<T> expected(n);
  std::exclusive_scan(input.begin(), input.end(), expected.begin(), T{0});
  REQUIRE(expected == std::vector<T>(output_ptr));

  REQUIRE(CUDA_SUCCESS == cccl_device_scan_cleanup(&build));
}

C2H_TEST("Scan link_ltoir round-trip", "[scan][serialization]")
{
  using T = int32_t;

  constexpr int device_id = 0;
  const auto& build_info  = BuildInformation<device_id>::init();

  // Kernel-only compile: op has a name but no LTOIR (code_size == 0).
  cccl_op_t op_ko{};
  op_ko.type      = CCCL_STATELESS;
  op_ko.name      = "op";
  op_ko.code      = nullptr;
  op_ko.code_size = 0;
  op_ko.code_type = CCCL_OP_LTOIR;

  pointer_t<T> dummy_in(1);
  pointer_t<T> dummy_out(1);
  value_t<T> init{T{0}};
  const cccl_type_info accum_ti = get_type_info<T>();

  BuildResultT build{};
  REQUIRE(
    CUDA_SUCCESS
    == cccl_device_scan_compile(
      &build,
      dummy_in,
      dummy_out,
      op_ko,
      accum_ti,
      /*force_inclusive=*/false,
      CCCL_VALUE_INIT,
      build_info.get_cc_major(),
      build_info.get_cc_minor(),
      build_info.get_cub_path(),
      build_info.get_thrust_path(),
      build_info.get_libcudacxx_path(),
      build_info.get_ctk_path(),
      nullptr));

  // After kernel-only compile: kernel_ltoir is populated, cubin is not.
  REQUIRE((build.payload != nullptr && build.payload_kind == CCCL_PAYLOAD_LTOIR));
  REQUIRE(build.payload_size > 0);
  CHECK((build.payload_kind != CCCL_PAYLOAD_CUBIN));
  CHECK(build.library == nullptr);

  round_trip_scan_build(build);
  REQUIRE(build.payload_kind == CCCL_PAYLOAD_LTOIR);
  CHECK(build.description_bytes_per_tile == 2 * sizeof(T));
  CHECK(build.payload_bytes_per_tile == 0);

  // Compile the operator LTOIR separately.
  operation_t op_full  = make_operation("op", get_reduce_op(get_type_info<T>().type));
  const void* op_blob  = op_full.code.data();
  const size_t op_size = op_full.code.size();

  REQUIRE(CUDA_SUCCESS == cccl_device_scan_link_ltoir(&build, &op_blob, &op_size, 1));
  REQUIRE((build.payload != nullptr && build.payload_kind == CCCL_PAYLOAD_CUBIN));
  REQUIRE(build.library == nullptr);
  REQUIRE(CUDA_SUCCESS == cccl_device_scan_load(&build));
  REQUIRE(build.library != nullptr);
  CHECK((build.payload_kind != CCCL_PAYLOAD_LTOIR));

  constexpr std::size_t n    = 16;
  const std::vector<T> input = generate<T>(n);
  pointer_t<T> input_ptr(input);
  pointer_t<T> output_ptr(n);
  CUstream null_stream      = nullptr;
  size_t temp_storage_bytes = 0;

  const cccl_op_t op_run    = op_full;
  const cccl_value_t init_v = init;

  REQUIRE(CUDA_SUCCESS
          == cccl_device_exclusive_scan(
            build, nullptr, &temp_storage_bytes, input_ptr, output_ptr, n, op_run, init_v, null_stream));

  const pointer_t<uint8_t> temp_storage(temp_storage_bytes);
  REQUIRE(CUDA_SUCCESS
          == cccl_device_exclusive_scan(
            build, temp_storage.ptr, &temp_storage_bytes, input_ptr, output_ptr, n, op_run, init_v, null_stream));

  std::vector<T> expected(n);
  std::exclusive_scan(input.begin(), input.end(), expected.begin(), T{0});
  REQUIRE(expected == std::vector<T>(output_ptr));

  REQUIRE(CUDA_SUCCESS == cccl_device_scan_cleanup(&build));
}
#endif // CCCL_C_PARALLEL_V2
