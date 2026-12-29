// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_select.cuh>

#include <thrust/device_ptr.h>

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/tuple>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <ostream>

#include <vector_types.h>

#include "catch2_test_launch_helper.h"
#include "catch2_test_unique_by_key.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>
#include <c2h/test_util_vec.h>

template <class T>
inline T to_bound(const unsigned long long bound)
{
  return static_cast<T>(bound);
}

template <>
inline ulonglong2 to_bound(const unsigned long long bound)
{
  return {bound, bound};
}

_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG
template <>
inline ulonglong4 to_bound(const unsigned long long bound)
{
  return {bound, bound, bound, bound};
}
_CCCL_SUPPRESS_DEPRECATED_POP

#if _CCCL_CTK_AT_LEAST(13, 0)
template <>
inline ulonglong4_16a to_bound(const unsigned long long bound)
{
  return {bound, bound, bound, bound};
}
#endif // _CCCL_CTK_AT_LEAST(13, 0)

template <>
inline long2 to_bound(const unsigned long long bound)
{
  return {static_cast<long>(bound), static_cast<long>(bound)};
}

template <>
inline c2h::custom_type_t<c2h::equal_comparable_t> to_bound(const unsigned long long bound)
{
  c2h::custom_type_t<c2h::equal_comparable_t> val;
  val.key = bound;
  val.val = bound;
  return val;
}

template <typename HugeDataTypeT>
struct index_to_huge_type_op_t
{
  template <typename ValueType>
  __device__ __host__ HugeDataTypeT operator()(const ValueType& val)
  {
    HugeDataTypeT return_val{};
    return_val.key = val;
    return_val.val = val;
    return return_val;
  }
};

template <typename ValueT>
struct index_to_value_t
{
  template <typename IndexT>
  __host__ __device__ __forceinline__ ValueT operator()(IndexT index)
  {
    if (static_cast<std::uint64_t>(index) == 4300000000ULL)
    {
      return static_cast<ValueT>(1);
    }

    return static_cast<ValueT>(0);
  }
};

DECLARE_LAUNCH_WRAPPER(cub::DeviceSelect::UniqueByKey, select_unique_by_key);

// %PARAM% TEST_LAUNCH lid 0:1:2

using all_types =
  c2h::type_list<std::uint8_t,
                 std::uint16_t,
                 std::uint32_t,
                 std::uint64_t,
                 ulonglong2,
#if _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4_16a,
#else // _CCCL_CTK_AT_LEAST(13, 0)
                 ulonglong4,
#endif // _CCCL_CTK_AT_LEAST(13, 0)
                 int,
                 long2,
                 c2h::custom_type_t<c2h::equal_comparable_t>>;

using huge_types = c2h::type_list<c2h::custom_type_t<c2h::equal_comparable_t, c2h::huge_data<128>::type>,
                                  c2h::custom_type_t<c2h::equal_comparable_t, c2h::huge_data<256>::type>>;

using types = c2h::type_list<std::uint8_t, std::uint32_t>;

CUB_TEST("DeviceSelect::UniqueByKey can run with empty input", "[device][select_unique_by_key]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;
  const auto empty_in     = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto empty_out          = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_unique_by_key(
    empty_in.data(), empty_in.data(), empty_out.data(), empty_out.data(), num_selected_out.data(), num_items, stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == 0);
}

CUB_TEST("DeviceSelect::UniqueByKey handles none equal", "[device][select_unique_by_key]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto vals_out       = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  // Ensure we copy the right value
  auto values         = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& vals_in = values.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_unique_by_key(
    cuda::counting_iterator<type>(0),
    vals_in.data(),
    cuda::discard_iterator(),
    vals_out.data(),
    num_selected_out.data(),
    num_items,
    stream);

  REQUIRE(c2h::read_single(stream, num_selected_out) == num_items);
  REQUIRE_THAT_QUIET(vals_out, c2h::Equals(stream, values.h_items));
}

CUB_TEST("DeviceSelect::UniqueByKey handles all equal", "[device][select_unique_by_key]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type     = typename c2h::get<0, TestType>;
  using val_type = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  const auto keys_in  = c2h::make_device_buffer<type>(stream, num_items, static_cast<type>(1));
  auto keys_out       = c2h::make_device_buffer<type>(stream, 1, cuda::no_init);
  auto vals_out       = c2h::make_device_buffer<val_type>(stream, 1, cuda::no_init);

  // Ensure we copy the right value
  auto values         = c2h::gen_buffers<val_type>(stream, C2H_SEED(2), num_items);
  const auto& vals_in = values.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_unique_by_key(
    keys_in.data(), vals_in.data(), keys_out.data(), vals_out.data(), num_selected_out.data(), num_items, stream);

  // At least one item is selected
  REQUIRE(c2h::read_single(stream, num_selected_out) == 1);
  REQUIRE(c2h::read_single(stream, keys_out) == static_cast<type>(1));
  REQUIRE(c2h::read_single(stream, vals_out) == values.h_items.front());
}

CUB_TEST("DeviceSelect::UniqueByKey does not change input", "[device][select_unique_by_key]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type     = typename c2h::get<0, TestType>;
  using val_type = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto keys           = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& keys_in = keys.d_items;
  auto values         = c2h::gen_buffers<val_type>(stream, C2H_SEED(1), num_items);
  const auto& vals_in = values.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  const auto& reference_keys = keys.h_items;
  const auto& reference_vals = values.h_items;

  select_unique_by_key(
    keys_in.data(),
    vals_in.data(),
    cuda::discard_iterator(),
    cuda::discard_iterator(),
    num_selected_out.data(),
    num_items,
    stream);

  // At least one item is selected
  REQUIRE_THAT_QUIET(keys_in, c2h::Equals(stream, reference_keys));
  REQUIRE_THAT_QUIET(vals_in, c2h::Equals(stream, reference_vals));
}

template <typename T>
struct custom_equality_op
{
  T div_val;
  __host__ __device__ __forceinline__ bool operator()(const T& lhs, const T& rhs) const
  {
    return (lhs / div_val) == (rhs / div_val);
  }
};

CUB_TEST("DeviceSelect::UniqueByKey works with iterators", "[device][select_unique_by_key]", CUB_SMALL, all_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type     = typename c2h::get<0, TestType>;
  using val_type = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto keys_out       = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto vals_out       = c2h::make_device_buffer<val_type>(stream, num_items, cuda::no_init);
  auto keys           = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& keys_in = keys.d_items;
  auto values         = c2h::gen_buffers<val_type>(stream, C2H_SEED(1), num_items);
  const auto& vals_in = values.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_unique_by_key(
    thrust::device_pointer_cast(keys_in.data()),
    thrust::device_pointer_cast(vals_in.data()),
    thrust::device_pointer_cast(keys_out.data()),
    thrust::device_pointer_cast(vals_out.data()),
    num_selected_out.data(),
    num_items,
    stream);

  // Ensure that we create the same output as std
  auto& reference_keys        = keys.h_items;
  auto& reference_vals        = values.h_items;
  const auto num_selected_std = compute_unique_by_key_reference(reference_keys, reference_vals);
  REQUIRE(num_selected_std == static_cast<std::size_t>(c2h::read_single(stream, num_selected_out)));

  require_unique_by_key_prefix(stream, keys_out, reference_keys, num_selected_std);
  require_unique_by_key_prefix(stream, vals_out, reference_vals, num_selected_std);
}

CUB_TEST("DeviceSelect::UniqueByKey works with pointers", "[device][select_unique_by_key]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type     = typename c2h::get<0, TestType>;
  using val_type = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto keys_out       = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto vals_out       = c2h::make_device_buffer<val_type>(stream, num_items, cuda::no_init);
  auto keys           = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& keys_in = keys.d_items;
  auto values         = c2h::gen_buffers<val_type>(stream, C2H_SEED(1), num_items);
  const auto& vals_in = values.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_unique_by_key(
    keys_in.data(), vals_in.data(), keys_out.data(), vals_out.data(), num_selected_out.data(), num_items, stream);

  // Ensure that we create the same output as std
  auto& reference_keys        = keys.h_items;
  auto& reference_vals        = values.h_items;
  const auto num_selected_std = compute_unique_by_key_reference(reference_keys, reference_vals);
  REQUIRE(num_selected_std == static_cast<std::size_t>(c2h::read_single(stream, num_selected_out)));

  require_unique_by_key_prefix(stream, keys_out, reference_keys, num_selected_std);
  require_unique_by_key_prefix(stream, vals_out, reference_vals, num_selected_std);
}

template <class T>
struct convertible_from_T
{
  T val_;

  convertible_from_T() = default;
  __host__ __device__ convertible_from_T(const T& val) noexcept
      : val_(val)
  {}
  __host__ __device__ convertible_from_T& operator=(const T& val) noexcept
  {
    val_ = val;
    return *this;
  }
  // Converting back to T helps satisfy all the machinery that T supports
  __host__ __device__ operator T() const noexcept
  {
    return val_;
  }

  friend std::ostream& operator<<(std::ostream& os, const convertible_from_T& value)
  {
    return os << CoutCast(value.val_);
  }
};

CUB_TEST(
  "DeviceSelect::UniqueByKey works with a different output type", "[device][select_unique_by_key]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type     = typename c2h::get<0, TestType>;
  using val_type = c2h::custom_type_t<c2h::equal_comparable_t>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto keys_out       = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto vals_out       = c2h::make_device_buffer<convertible_from_T<val_type>>(stream, num_items, cuda::no_init);
  auto keys           = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& keys_in = keys.d_items;
  auto values         = c2h::gen_buffers<val_type>(stream, C2H_SEED(1), num_items);
  const auto& vals_in = values.d_items;

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_unique_by_key(
    thrust::device_pointer_cast(keys_in.data()),
    thrust::device_pointer_cast(vals_in.data()),
    thrust::device_pointer_cast(keys_out.data()),
    thrust::device_pointer_cast(vals_out.data()),
    num_selected_out.data(),
    num_items,
    stream);

  // Ensure that we create the same output as std
  auto& reference_keys        = keys.h_items;
  auto& reference_vals        = values.h_items;
  const auto num_selected_std = compute_unique_by_key_reference(reference_keys, reference_vals);
  REQUIRE(num_selected_std == static_cast<std::size_t>(c2h::read_single(stream, num_selected_out)));

  require_unique_by_key_prefix(stream, keys_out, reference_keys, num_selected_std);
  require_unique_by_key_prefix(stream, vals_out, reference_vals, num_selected_std);
}

CUB_TEST("DeviceSelect::UniqueByKey works and uses vsmem for large types",
         "[device][select_unique_by_key][vsmem]",
         CUB_SMALL,
         huge_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type     = std::uint32_t;
  using val_type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 100000)));
  auto keys_out       = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto vals_out       = c2h::make_device_buffer<val_type>(stream, num_items, cuda::no_init);
  auto keys           = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items, to_bound<type>(0), to_bound<type>(42));
  const auto& keys_in = keys.d_items;

  const auto vals_it = cuda::transform_iterator(cuda::counting_iterator(0U), index_to_huge_type_op_t<val_type>{});

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  select_unique_by_key(
    keys_in.data(), vals_it, keys_out.data(), vals_out.data(), num_selected_out.data(), num_items, stream);

  // Ensure that we create the same output as std
  auto& reference_keys = keys.h_items;
  auto reference_vals  = c2h::make_host_buffer<val_type>(stream, num_items, cuda::no_init);
  std::copy(vals_it, vals_it + num_items, reference_vals.begin());

  const auto num_selected_std = compute_unique_by_key_reference(reference_keys, reference_vals);
  REQUIRE(num_selected_std == static_cast<std::size_t>(c2h::read_single(stream, num_selected_out)));

  require_unique_by_key_prefix(stream, keys_out, reference_keys, num_selected_std);
  require_unique_by_key_prefix(stream, vals_out, reference_vals, num_selected_std);
}

CUB_TEST("DeviceSelect::UniqueByKey works for very large input that need 64-bit offset types",
         "[device][select_unique_by_key]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type       = std::int32_t;
  using index_type = std::int64_t;

  const std::size_t num_items = 4400000000ULL;
  const auto reference_keys   = c2h::make_host_buffer<type>(stream, {0, 1, 0});
  const auto reference_values = c2h::make_host_buffer<index_type>(stream, {0, 4300000000LL, 4300000001LL});

  const auto keys_in   = cuda::transform_iterator(cuda::counting_iterator(0ULL), index_to_value_t<type>{});
  const auto values_in = cuda::counting_iterator(0ULL);
  auto keys_out        = c2h::make_device_buffer<type>(stream, reference_keys.size(), cuda::no_init);
  auto values_out      = c2h::make_device_buffer<index_type>(stream, reference_values.size(), cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 1, 0);

  // Run test
  select_unique_by_key(
    keys_in, values_in, keys_out.data(), values_out.data(), num_selected_out.data(), num_items, stream);

  // Ensure that we created the correct output
  REQUIRE(reference_keys.size() == static_cast<std::size_t>(c2h::read_single(stream, num_selected_out)));
  REQUIRE_THAT_QUIET(keys_out, c2h::Equals(stream, reference_keys));
  REQUIRE_THAT_QUIET(values_out, c2h::Equals(stream, reference_values));
}

CUB_TEST("DeviceSelect::UniqueByKey works for very large outputs that needs 64-bit offset types",
         "[device][select_unique_by_key]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type       = std::int32_t;
  using index_type = std::int64_t;

  constexpr std::size_t num_items = 4400000000ULL;

  const auto keys_in   = cuda::counting_iterator(0ULL);
  const auto values_in = cuda::counting_iterator(0ULL);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<index_type>(stream, 1, 0);

  // Run test
  select_unique_by_key(
    keys_in, values_in, cuda::discard_iterator(), cuda::discard_iterator(), num_selected_out.data(), num_items, stream);

  // Ensure that we created the correct output
  REQUIRE(num_items == static_cast<std::size_t>(c2h::read_single(stream, num_selected_out)));
}

CUB_TEST("DeviceSelect::UniqueByKey works with a custom equality operator", "[device][select_unique_by_key]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type        = std::int32_t;
  using custom_op_t = custom_equality_op<type>;
  using val_type    = std::uint64_t;
  using index_type  = std::int64_t;

  const auto keys_in   = cuda::counting_iterator(static_cast<type>(0));
  const auto values_in = cuda::counting_iterator(0ULL);

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));

  auto keys_out = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto vals_out = c2h::make_device_buffer<val_type>(stream, num_items, cuda::no_init);

  // Needs to be device accessible
  auto num_selected_out = c2h::make_device_buffer<index_type>(stream, 1, 0);

  // Run test
  select_unique_by_key(
    keys_in,
    values_in,
    keys_out.data(),
    vals_out.data(),
    num_selected_out.data(),
    num_items,
    custom_op_t{static_cast<type>(8)},
    stream);

  // Ensure that we create the same output as std
  auto reference_keys = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  auto reference_vals = c2h::make_host_buffer<val_type>(stream, num_items, cuda::no_init);
  std::copy(keys_in, keys_in + num_items, reference_keys.begin());
  std::copy(values_in, values_in + num_items, reference_vals.begin());
  const auto num_selected_std =
    compute_unique_by_key_reference(reference_keys, reference_vals, custom_op_t{static_cast<type>(8)});
  REQUIRE(num_selected_std == static_cast<std::size_t>(c2h::read_single(stream, num_selected_out)));

  require_unique_by_key_prefix(stream, keys_out, reference_keys, num_selected_std);
  require_unique_by_key_prefix(stream, vals_out, reference_vals, num_selected_std);
}
