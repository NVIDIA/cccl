// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_adjacent_difference.cuh>

#include <thrust/iterator/zip_iterator.h>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/cstddef>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include <algorithm>
#include <cstddef> // IWYU pragma: keep
#include <cstdint>
#include <numeric>
#include <ostream>

#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>
#include <c2h/test_util_vec.h>

DECLARE_LAUNCH_WRAPPER(cub::DeviceAdjacentDifference::SubtractRight, adjacent_difference_subtract_right);
DECLARE_LAUNCH_WRAPPER(cub::DeviceAdjacentDifference::SubtractRightCopy, adjacent_difference_subtract_right_copy);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include <device_atomic_functions.h>
#include <vector_types.h>

#if TEST_LAUNCH == 0
#  include <cuda/__functional/call_or.h>
#  include <cuda/stream>

#  include <cuda_device_runtime_api.h>
#  include <cuda_runtime_api.h>
#  include <driver_types.h>
#endif // TEST_LAUNCH == 0

using all_types =
  c2h::type_list<std::uint8_t,
                 std::uint64_t,
                 std::int8_t,
                 std::int64_t,
                 ulonglong2,
                 c2h::custom_type_t<c2h::equal_comparable_t, c2h::subtractable_t>>;

using types = c2h::type_list<std::uint8_t, std::int32_t>;

CUB_TEST(
  "DeviceAdjacentDifference::SubtractRight can run with empty input", "[device][adjacent_difference]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;
  auto in_out             = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  adjacent_difference_subtract_right(in_out.data(), num_items, cuda::std::minus<>{}, stream);
}

CUB_TEST("DeviceAdjacentDifference::SubtractRightCopy can run with empty input",
         "[device][adjacent_difference]",
         CUB_SMALL,
         types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;
  const auto in           = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto out                = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  adjacent_difference_subtract_right_copy(in.data(), out.data(), num_items, cuda::std::minus<>{}, stream);
}

CUB_TEST("DeviceAdjacentDifference::SubtractRightCopy does not change the input",
         "[device][adjacent_difference]",
         CUB_SMALL,
         types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  auto& in_out        = input.d_items;

  const auto& reference = input.h_items;
  adjacent_difference_subtract_right_copy(
    in_out.data(), cuda::discard_iterator(), num_items, cuda::std::minus<>{}, stream);

  REQUIRE_THAT_QUIET(in_out, c2h::Equals(stream, reference));
}

_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG
template <class T>
struct ref_diff
{
  template <class T2, cuda::std::enable_if_t<cuda::std::is_same_v<T, T2>, int> = 0>
  __host__ __device__ constexpr T2 operator()(const T2& lhs, const T2& rhs) const noexcept
  {
    return rhs - lhs;
  }

  __host__ __device__ constexpr ulonglong2 operator()(const ulonglong2& lhs, const ulonglong2& rhs) const noexcept
  {
    return ulonglong2{rhs.x - lhs.x, rhs.y - lhs.y};
  }
  __host__ __device__ constexpr ulonglong4 operator()(const ulonglong4& lhs, const ulonglong4& rhs) const noexcept
  {
    return ulonglong4{rhs.x - lhs.x, rhs.y - lhs.y, rhs.z - lhs.z, rhs.w - lhs.w};
  }

  __host__ __device__ constexpr long2 operator()(const long2& lhs, const long2& rhs) const noexcept
  {
    return long2{rhs.x - lhs.x, rhs.y - lhs.y};
  }
};
_CCCL_SUPPRESS_DEPRECATED_POP

#if TEST_LAUNCH == 0
CUB_TEST("DeviceAdjacentDifference::SubtractRight works with user provided memory and environment",
         "[device][adjacent_difference]",
         CUB_SMALL,
         types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  auto& in_out        = input.d_items;

  const auto& h_in = input.h_items;
  auto reference   = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), ref_diff<type>{});
  std::rotate(reference.begin(), reference.begin() + 1, reference.end());
  reference.back() = h_in.back();

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceAdjacentDifference::SubtractRight(
    static_cast<void*>(nullptr), expected_allocation_size, in_out.data(), num_items, cuda::std::minus<>{});
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto d_temp = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  auto test_subtract_right = [&](const auto& env) {
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    size_t num_bytes         = 0;
    error                    = cub::DeviceAdjacentDifference::SubtractRight(
      static_cast<void*>(nullptr), num_bytes, in_out.data(), num_items, cuda::std::minus<>{}, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(expected_allocation_size == num_bytes);

    error = cub::DeviceAdjacentDifference::SubtractRight(
      d_temp.data(), num_bytes, in_out.data(), num_items, cuda::std::minus<>{}, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    // Verify result
    REQUIRE_THAT_QUIET(in_out, c2h::Equals(launch_stream, reference));
  };

  // The helper may create an independent stream, so complete setup first.
  stream.sync();
  test_with_custom_streams(test_subtract_right);
}
#endif // TEST_LAUNCH == 0

CUB_TEST(
  "DeviceAdjacentDifference::SubtractRight works with iterators", "[device][adjacent_difference]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  auto& in_out        = input.d_items;

  const auto& h_in = input.h_items;
  auto reference   = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), ref_diff<type>{});
  std::rotate(reference.begin(), reference.begin() + 1, reference.end());
  reference.back() = h_in.back();

  adjacent_difference_subtract_right(in_out.data(), num_items, cuda::std::minus<>{}, stream);

  REQUIRE_THAT_QUIET(in_out, c2h::Equals(stream, reference));
}

#if TEST_LAUNCH == 0
CUB_TEST("DeviceAdjacentDifference::SubtractRightCopy works with user provided memory and environment",
         "[device][adjacent_difference]",
         CUB_SMALL,
         types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  const auto& h_in = input.h_items;
  auto reference   = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), ref_diff<type>{});
  std::rotate(reference.begin(), reference.begin() + 1, reference.end());
  reference.back() = h_in.back();

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceAdjacentDifference::SubtractRightCopy(
    static_cast<void*>(nullptr), expected_allocation_size, in.data(), out.data(), num_items, cuda::std::minus<>{});
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());

  auto d_temp = c2h::make_device_buffer<std::uint8_t>(stream, expected_allocation_size, cuda::no_init);

  auto test_subtract_right_copy = [&](const auto& env) {
    const auto launch_stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    size_t num_bytes         = 0;
    error                    = cub::DeviceAdjacentDifference::SubtractRightCopy(
      static_cast<void*>(nullptr), num_bytes, in.data(), out.data(), num_items, cuda::std::minus<>{}, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(expected_allocation_size == num_bytes);

    error = cub::DeviceAdjacentDifference::SubtractRightCopy(
      d_temp.data(), num_bytes, in.data(), out.data(), num_items, cuda::std::minus<>{}, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());

    // Verify result
    REQUIRE_THAT_QUIET(out, c2h::Equals(launch_stream, reference));
  };

  // The helper may create an independent stream, so complete setup first.
  stream.sync();
  test_with_custom_streams(test_subtract_right_copy);
}
#endif // TEST_LAUNCH == 0

CUB_TEST(
  "DeviceAdjacentDifference::SubtractRightCopy works with iterators", "[device][adjacent_difference]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  const auto& h_in = input.h_items;
  auto reference   = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), ref_diff<type>{});
  std::rotate(reference.begin(), reference.begin() + 1, reference.end());
  reference.back() = h_in.back();

  adjacent_difference_subtract_right_copy(in.data(), out.data(), num_items, cuda::std::minus<>{}, stream);

  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, reference));
}

CUB_TEST(
  "DeviceAdjacentDifference::SubtractRight works with pointers", "[device][adjacent_difference]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  auto& in_out        = input.d_items;

  const auto& h_in = input.h_items;
  auto reference   = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), ref_diff<type>{});
  std::rotate(reference.begin(), reference.begin() + 1, reference.end());
  reference.back() = h_in.back();

  adjacent_difference_subtract_right(in_out.data(), num_items, cuda::std::minus<>{}, stream);

  REQUIRE_THAT_QUIET(in_out, c2h::Equals(stream, reference));
}

CUB_TEST(
  "DeviceAdjacentDifference::SubtractRightCopy works with pointers", "[device][adjacent_difference]", CUB_SMALL, types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  const auto& h_in = input.h_items;
  auto reference   = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), ref_diff<type>{});
  std::rotate(reference.begin(), reference.begin() + 1, reference.end());
  reference.back() = h_in.back();

  adjacent_difference_subtract_right_copy(in.data(), out.data(), num_items, cuda::std::minus<>{}, stream);

  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, reference));
}

struct tuple_diff
{
  template <class T>
  __host__ __device__ constexpr cuda::std::tuple<T, T>
  operator()(const cuda::std::tuple<T, T>& lhs, const cuda::std::tuple<T, T>& rhs) const noexcept
  {
    return {cuda::std::get<0>(lhs) - cuda::std::get<0>(rhs), cuda::std::get<1>(lhs) - cuda::std::get<1>(rhs)};
  }
};

using zip_iterators = c2h::type_list<cuda::zip_iterator<std::int32_t*, std::int32_t*>,
                                     thrust::zip_iterator<cuda::std::tuple<std::int32_t*, std::int32_t*>>>;

CUB_TEST("DeviceAdjacentDifference::SubtractRight works with zip iterators",
         "[device][adjacent_difference]",
         CUB_SMALL,
         zip_iterators)
{
  const auto stream = c2h::make_current_device_stream();

  using zip_iterator = typename c2h::get<0, TestType>;
  using type         = std::int32_t;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input_a        = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items, type{-1000}, type{1000});
  auto& in_a          = input_a.d_items;
  auto input_b        = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items, type{-1000}, type{1000});
  auto& in_b          = input_b.d_items;

  auto& reference_a = input_a.h_items;
  auto& reference_b = input_b.h_items;
  std::adjacent_difference(reference_a.rbegin(), reference_a.rend(), reference_a.rbegin());
  std::adjacent_difference(reference_b.rbegin(), reference_b.rend(), reference_b.rbegin());

  adjacent_difference_subtract_right(zip_iterator{in_a.data(), in_b.data()}, num_items, tuple_diff{}, stream);

  REQUIRE_THAT_QUIET(in_a, c2h::Equals(stream, reference_a));
  REQUIRE_THAT_QUIET(in_b, c2h::Equals(stream, reference_b));
}

CUB_TEST("DeviceAdjacentDifference::SubtractRightCopy works with zip iterators",
         "[device][adjacent_difference]",
         CUB_SMALL,
         zip_iterators)
{
  const auto stream = c2h::make_current_device_stream();

  using zip_iterator = typename c2h::get<0, TestType>;
  using type         = std::int32_t;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input_a        = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items, type{-1000}, type{1000});
  auto& in_a          = input_a.d_items;
  auto input_b        = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items, type{-1000}, type{1000});
  auto& in_b          = input_b.d_items;
  auto out_a          = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto out_b          = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  auto& reference_a = input_a.h_items;
  auto& reference_b = input_b.h_items;
  std::adjacent_difference(reference_a.rbegin(), reference_a.rend(), reference_a.rbegin());
  std::adjacent_difference(reference_b.rbegin(), reference_b.rend(), reference_b.rbegin());

  adjacent_difference_subtract_right_copy(
    zip_iterator{in_a.data(), in_b.data()}, zip_iterator{out_a.data(), out_b.data()}, num_items, tuple_diff{}, stream);

  REQUIRE_THAT_QUIET(out_a, c2h::Equals(stream, reference_a));
  REQUIRE_THAT_QUIET(out_b, c2h::Equals(stream, reference_b));
}

_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG
struct cust_diff
{
  template <class T>
  __host__ __device__ constexpr T operator()(const T& lhs, const T& rhs) const noexcept
  {
    return lhs - rhs;
  }

  __host__ __device__ constexpr ulonglong2 operator()(const ulonglong2& lhs, const ulonglong2& rhs) const noexcept
  {
    return ulonglong2{lhs.x - rhs.x, lhs.y - rhs.y};
  }

  __host__ __device__ constexpr ulonglong4 operator()(const ulonglong4& lhs, const ulonglong4& rhs) const noexcept
  {
    return ulonglong4{lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z, lhs.w - rhs.w};
  }

  __host__ __device__ constexpr long2 operator()(const long2& lhs, const long2& rhs) const noexcept
  {
    return long2{lhs.x - rhs.x, lhs.y - rhs.y};
  }
};
_CCCL_SUPPRESS_DEPRECATED_POP

CUB_TEST("DeviceAdjacentDifference::SubtractRight works with custom difference",
         "[device][adjacent_difference]",
         CUB_SMALL,
         all_types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 5; // GENERATE_COPY(take(2, random(1, 1000000)));
  auto input              = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  auto& in_out            = input.d_items;

  const auto& h_in = input.h_items;
  auto reference   = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), ref_diff<type>{});
  std::rotate(reference.begin(), reference.begin() + 1, reference.end());
  reference.back() = h_in.back();

  adjacent_difference_subtract_right(in_out.data(), num_items, cust_diff{}, stream);

  REQUIRE_THAT_QUIET(in_out, c2h::Equals(stream, reference));
}

CUB_TEST("DeviceAdjacentDifference::SubtractRightCopy works with custom difference",
         "[device][adjacent_difference]",
         CUB_SMALL,
         types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  const auto& h_in = input.h_items;
  auto reference   = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), ref_diff<type>{});
  std::rotate(reference.begin(), reference.begin() + 1, reference.end());
  reference.back() = h_in.back();

  adjacent_difference_subtract_right_copy(in.data(), out.data(), num_items, cust_diff{}, stream);

  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, reference));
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

CUB_TEST("DeviceAdjacentDifference::SubtractRightCopy works with a different output type",
         "[device][adjacent_difference]",
         CUB_SMALL,
         types)
{
  const auto stream = c2h::make_current_device_stream();

  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto input          = c2h::gen_buffers<type>(stream, C2H_SEED(2), num_items);
  const auto& in      = input.d_items;
  auto out            = c2h::make_device_buffer<convertible_from_T<type>>(stream, num_items, cuda::no_init);

  const auto& h_in = input.h_items;
  auto reference   = c2h::make_host_buffer<convertible_from_T<type>>(stream, num_items, cuda::no_init);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), ref_diff<type>{});
  std::rotate(reference.begin(), reference.begin() + 1, reference.end());
  reference.back() = h_in.back();

  adjacent_difference_subtract_right_copy(in.data(), out.data(), num_items, cust_diff{}, stream);

  REQUIRE_THAT_QUIET(out, c2h::Equals(stream, reference));
}

struct check_difference
{
  int* d_error;

  template <class T>
  __device__ T operator()(const T& lhs, const T& rhs) const noexcept
  {
    const T result = rhs - lhs;
    if (result != 1)
    {
      atomicAdd(d_error, 1);
    }
    return result;
  }
};

CUB_TEST("DeviceAdjacentDifference::SubtractRightCopy works with large indexes",
         "[device][adjacent_difference][skip-cs-racecheck][skip-cs-initcheck][skip-cs-synccheck]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr cuda::std::size_t num_items = 1ll << 33;
  auto error                            = c2h::make_device_buffer<int>(stream, 1, 0);
  adjacent_difference_subtract_right_copy(
    cuda::counting_iterator<cuda::std::size_t>{0},
    cuda::discard_iterator{},
    num_items,
    check_difference{error.data()},
    stream);
  REQUIRE(c2h::read_single(stream, error) == 0);
}

struct invocation_counter
{
  __host__ explicit invocation_counter(unsigned long long* addr)
      : counts_(addr)
  {}

  template <class T>
  __device__ T operator()(const T& lhs, const T& rhs) const noexcept
  {
    // Use legacy atomics to support testing on older archs:
    atomicAdd(counts_, 1ull);
    return lhs - rhs;
  }

private:
  unsigned long long* counts_;
};

CUB_TEST("DeviceAdjacentDifference::SubtractRightCopy uses right number of invocations",
         "[device][adjacent_difference]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  auto counts         = c2h::make_device_buffer<unsigned long long>(stream, 1, 0ull);
  adjacent_difference_subtract_right_copy(
    cuda::counting_iterator<cuda::std::size_t>{0},
    cuda::discard_iterator(),
    num_items,
    invocation_counter{counts.data()},
    stream);

  REQUIRE(c2h::read_single(stream, counts) == static_cast<unsigned long long>(num_items - 1));
}
