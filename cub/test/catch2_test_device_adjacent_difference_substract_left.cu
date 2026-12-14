// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_adjacent_difference.cuh>

#include <thrust/device_vector.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/memory.h>

#include <cuda/buffer> // IWYU pragma: keep
#include <cuda/iterator>
#include <cuda/std/cstddef>
#include <cuda/std/functional>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/stream> // IWYU pragma: keep

#include <cstddef> // IWYU pragma: keep
#include <cstdint>
#include <functional>
#include <numeric>

#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h> // IWYU pragma: keep
#include <c2h/vector_generators.h>

DECLARE_LAUNCH_WRAPPER(cub::DeviceAdjacentDifference::SubtractLeft, adjacent_difference_subtract_left);
DECLARE_LAUNCH_WRAPPER(cub::DeviceAdjacentDifference::SubtractLeftCopy, adjacent_difference_subtract_left_copy);

// %PARAM% TEST_LAUNCH lid 0:1:2

using all_types =
  c2h::type_list<std::uint8_t,
                 std::uint64_t,
                 std::int8_t,
                 std::int64_t,
                 ulonglong2,
                 c2h::custom_type_t<c2h::equal_comparable_t, c2h::subtractable_t>>;

using types = c2h::type_list<std::uint8_t, std::int32_t>;

CUB_TEST(
  "DeviceAdjacentDifference::SubtractLeft can run with empty input", "[device][adjacent_difference]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;
  c2h::device_vector<type> in(num_items);

  adjacent_difference_subtract_left(in.begin(), num_items, cuda::std::minus<>{});
}

CUB_TEST("DeviceAdjacentDifference::SubtractLeftCopy can run with empty input",
         "[device][adjacent_difference]",
         CUB_SMALL,
         types)
{
  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;
  c2h::device_vector<type> in(num_items);
  c2h::device_vector<type> out(num_items);

  adjacent_difference_subtract_left_copy(in.begin(), out.begin(), num_items, cuda::std::minus<>{});
}

CUB_TEST("DeviceAdjacentDifference::SubtractLeftCopy does not change the input",
         "[device][adjacent_difference]",
         CUB_SMALL,
         types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  c2h::gen(C2H_SEED(2), in);

  const c2h::device_vector<type> reference = in;
  adjacent_difference_subtract_left_copy(in.begin(), cuda::discard_iterator(), num_items, cuda::std::minus<>{});

  REQUIRE(reference == in);
}

#if TEST_LAUNCH == 0
CUB_TEST("DeviceAdjacentDifference::SubtractLeft works with user provided memory and environment",
         "[device][adjacent_difference]",
         CUB_SMALL,
         types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in(num_items, thrust::default_init);
  c2h::gen(C2H_SEED(2), in);

  c2h::host_vector<type> h_in = in;
  c2h::host_vector<type> reference(num_items, thrust::default_init);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), std::minus<type>{});

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceAdjacentDifference::SubtractLeft(
    static_cast<void*>(nullptr), expected_allocation_size, in.begin(), num_items, cuda::std::minus<>{});
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  auto d_temp        = c2h::device_vector<uint8_t>(expected_allocation_size, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(d_temp.data());

  const auto test_subtract_left = [&](const auto& env) {
    size_t num_bytes = 0;
    error            = cub::DeviceAdjacentDifference::SubtractLeft(
      static_cast<void*>(nullptr), num_bytes, in.begin(), num_items, cuda::std::minus<>{}, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());
    REQUIRE(expected_allocation_size == num_bytes);

    error = cub::DeviceAdjacentDifference::SubtractLeft(
      temp_storage, num_bytes, in.begin(), num_items, cuda::std::minus<>{}, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    // Verify result
    REQUIRE(reference == in);
  };

  test_with_custom_streams(test_subtract_left);
}
#endif // TEST_LAUNCH == 0

CUB_TEST(
  "DeviceAdjacentDifference::SubtractLeft works with iterators", "[device][adjacent_difference]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  c2h::gen(C2H_SEED(2), in);

  c2h::host_vector<type> h_in = in;
  c2h::host_vector<type> reference(num_items);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), std::minus<type>{});

  adjacent_difference_subtract_left(in.begin(), num_items, cuda::std::minus<>{});

  REQUIRE(reference == in);
}

#if TEST_LAUNCH == 0
CUB_TEST("DeviceAdjacentDifference::SubtractLeftCopy works with user provided memory and environment",
         "[device][adjacent_difference]",
         CUB_SMALL,
         types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  c2h::device_vector<type> out(num_items);
  c2h::gen(C2H_SEED(2), in);

  c2h::host_vector<type> h_in = in;
  c2h::host_vector<type> reference(num_items);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), std::minus<type>{});

  size_t expected_allocation_size = 0;
  auto error                      = cub::DeviceAdjacentDifference::SubtractLeftCopy(
    static_cast<void*>(nullptr), expected_allocation_size, in.begin(), out.begin(), num_items, cuda::std::minus<>{});
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  auto d_temp        = c2h::device_vector<uint8_t>(expected_allocation_size, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(d_temp.data());

  const auto test_subtract_left_copy = [&](const auto& env) {
    size_t num_bytes = 0;
    error            = cub::DeviceAdjacentDifference::SubtractLeftCopy(
      static_cast<void*>(nullptr), num_bytes, in.begin(), out.begin(), num_items, cuda::std::minus<>{}, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());
    REQUIRE(expected_allocation_size == num_bytes);

    error = cub::DeviceAdjacentDifference::SubtractLeftCopy(
      temp_storage, num_bytes, in.begin(), out.begin(), num_items, cuda::std::minus<>{}, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    // Verify result
    REQUIRE(reference == out);
  };

  test_with_custom_streams(test_subtract_left_copy);
}

CUB_TEST("DeviceAdjacentDifference::SubtractLeftCopy accepts cuda::device_buffer input",
         "[adjacent_difference][device]",
         CUB_SMALL)
{
  using type = std::int32_t;

  const cuda::stream stream = c2h::make_current_device_stream();
  auto input                = cuda::make_device_buffer<type>(stream, c2h::current_device(), {2, 5, 9, 14, 20});
  c2h::device_vector<type> output(input.size(), thrust::no_init);
  const auto output_it = thrust::raw_pointer_cast(output.data());

  adjacent_difference_subtract_left_copy(input.begin(), output_it, input.size(), cuda::std::minus<>{}, stream.get());
  stream.sync();

  const c2h::host_vector<type> expected{2, 3, 4, 5, 6};
  REQUIRE(output == expected);
}
#endif // TEST_LAUNCH == 0

CUB_TEST(
  "DeviceAdjacentDifference::SubtractLeftCopy works with iterators", "[device][adjacent_difference]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  c2h::device_vector<type> out(num_items);
  c2h::gen(C2H_SEED(2), in);

  c2h::host_vector<type> h_in = in;
  c2h::host_vector<type> reference(num_items);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), std::minus<type>{});

  adjacent_difference_subtract_left_copy(in.begin(), out.begin(), num_items, cuda::std::minus<>{});

  REQUIRE(reference == out);
}

CUB_TEST("DeviceAdjacentDifference::SubtractLeft works with pointers", "[device][adjacent_difference]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  c2h::gen(C2H_SEED(2), in);

  c2h::host_vector<type> h_in = in;
  c2h::host_vector<type> reference(num_items);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), std::minus<type>{});

  adjacent_difference_subtract_left(thrust::raw_pointer_cast(in.data()), num_items, cuda::std::minus<>{});

  REQUIRE(reference == in);
}

CUB_TEST(
  "DeviceAdjacentDifference::SubtractLeftCopy works with pointers", "[device][adjacent_difference]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  c2h::device_vector<type> out(num_items);
  c2h::gen(C2H_SEED(2), in);

  c2h::host_vector<type> h_in = in;
  c2h::host_vector<type> reference(num_items);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), std::minus<type>{});

  adjacent_difference_subtract_left_copy(
    thrust::raw_pointer_cast(in.data()), thrust::raw_pointer_cast(out.data()), num_items, cuda::std::minus<>{});

  REQUIRE(reference == out);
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

CUB_TEST("DeviceAdjacentDifference::SubtractLeft works with zip iterators",
         "[device][adjacent_difference]",
         CUB_SMALL,
         zip_iterators)
{
  using zip_iterator = typename c2h::get<0, TestType>;
  using type         = std::int32_t;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in_a(num_items);
  c2h::device_vector<type> in_b(num_items);
  c2h::gen(C2H_SEED(1), in_a, type{-1000}, type{1000});
  c2h::gen(C2H_SEED(1), in_b, type{-1000}, type{1000});

  c2h::host_vector<type> reference_a = in_a;
  c2h::host_vector<type> reference_b = in_b;
  std::adjacent_difference(reference_a.begin(), reference_a.end(), reference_a.begin());
  std::adjacent_difference(reference_b.begin(), reference_b.end(), reference_b.begin());

  adjacent_difference_subtract_left(
    zip_iterator{thrust::raw_pointer_cast(in_a.data()), thrust::raw_pointer_cast(in_b.data())}, num_items, tuple_diff{});

  REQUIRE(reference_a == in_a);
  REQUIRE(reference_b == in_b);
}

CUB_TEST("DeviceAdjacentDifference::SubtractLeftCopy works with zip iterators",
         "[device][adjacent_difference]",
         CUB_SMALL,
         zip_iterators)
{
  using zip_iterator = typename c2h::get<0, TestType>;
  using type         = std::int32_t;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in_a(num_items);
  c2h::device_vector<type> in_b(num_items);
  c2h::device_vector<type> out_a(num_items);
  c2h::device_vector<type> out_b(num_items);
  c2h::gen(C2H_SEED(1), in_a, type{-1000}, type{1000});
  c2h::gen(C2H_SEED(1), in_b, type{-1000}, type{1000});

  c2h::host_vector<type> reference_a = in_a;
  c2h::host_vector<type> reference_b = in_b;
  std::adjacent_difference(reference_a.begin(), reference_a.end(), reference_a.begin());
  std::adjacent_difference(reference_b.begin(), reference_b.end(), reference_b.begin());

  adjacent_difference_subtract_left_copy(
    zip_iterator{thrust::raw_pointer_cast(in_a.data()), thrust::raw_pointer_cast(in_b.data())},
    zip_iterator{thrust::raw_pointer_cast(out_a.data()), thrust::raw_pointer_cast(out_b.data())},
    num_items,
    tuple_diff{});

  REQUIRE(reference_a == out_a);
  REQUIRE(reference_b == out_b);
}

template <class T>
struct cust_diff
{
  template <class T2, cuda::std::enable_if_t<cuda::std::is_same_v<T, T2>, int> = 0>
  __host__ __device__ constexpr T2 operator()(const T2& lhs, const T2& rhs) const noexcept
  {
    return lhs - rhs;
  }

  __host__ __device__ constexpr ulonglong2 operator()(const ulonglong2& lhs, const ulonglong2& rhs) const noexcept
  {
    return ulonglong2{lhs.x - rhs.x, lhs.y - rhs.y};
  }
};

CUB_TEST("DeviceAdjacentDifference::SubtractLeft works with custom difference",
         "[device][adjacent_difference]",
         CUB_SMALL,
         all_types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  c2h::gen(C2H_SEED(2), in);

  c2h::host_vector<type> h_in = in;
  c2h::host_vector<type> reference(num_items);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), cust_diff<type>{});

  adjacent_difference_subtract_left(in.begin(), num_items, cust_diff<type>{});

  REQUIRE(reference == in);
}

CUB_TEST("DeviceAdjacentDifference::SubtractLeftCopy works with custom difference",
         "[device][adjacent_difference]",
         CUB_SMALL,
         all_types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  c2h::device_vector<type> out(num_items);
  c2h::gen(C2H_SEED(2), in);

  c2h::host_vector<type> h_in = in;
  c2h::host_vector<type> reference(num_items);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), cust_diff<type>{});

  adjacent_difference_subtract_left_copy(in.begin(), out.begin(), num_items, cust_diff<type>{});

  REQUIRE(reference == out);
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
  }
  // Converting back to T helps satisfy all the machinery that T supports
  __host__ __device__ operator T() const noexcept
  {
    return val_;
  }
};

CUB_TEST("DeviceAdjacentDifference::SubtractLeftCopy works with a different output type",
         "[device][adjacent_difference]",
         CUB_SMALL,
         types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  c2h::device_vector<convertible_from_T<type>> out(num_items);
  c2h::gen(C2H_SEED(2), in);

  c2h::host_vector<type> h_in = in;
  c2h::host_vector<type> reference(num_items);
  std::adjacent_difference(h_in.begin(), h_in.end(), reference.begin(), cust_diff<type>{});

  adjacent_difference_subtract_left_copy(in.begin(), out.begin(), num_items, cust_diff<type>{});

  REQUIRE(reference == out);
}

struct check_difference
{
  int* d_error;

  template <class T>
  __device__ T operator()(const T& lhs, const T& rhs) const noexcept
  {
    const T result = lhs - rhs;
    if (result != 1)
    {
      atomicAdd(d_error, 1);
    }
    return result;
  }
};

CUB_TEST("DeviceAdjacentDifference::SubtractLeftCopy works with large indexes",
         "[device][adjacent_difference][skip-cs-racecheck][skip-cs-initcheck][skip-cs-synccheck]",
         CUB_SMALL)
{
  constexpr cuda::std::size_t num_items = 1ll << 33;
  c2h::device_vector<int> error(1);
  int* d_error = thrust::raw_pointer_cast(error.data());
  adjacent_difference_subtract_left_copy(
    cuda::counting_iterator<cuda::std::size_t>{0}, cuda::discard_iterator{}, num_items, check_difference{d_error});
  const int h_error = error[0];
  REQUIRE(h_error == 0);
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

CUB_TEST("DeviceAdjacentDifference::SubtractLeftCopy uses right number of invocations",
         "[device][adjacent_difference]",
         CUB_SMALL)
{
  const int num_items = GENERATE_COPY(take(2, random(1, 1000000)));
  c2h::device_vector<unsigned long long> counts(1, 0);
  adjacent_difference_subtract_left_copy(
    cuda::counting_iterator<cuda::std::size_t>{0},
    cuda::discard_iterator(),
    num_items,
    invocation_counter{thrust::raw_pointer_cast(counts.data())});

  REQUIRE(counts.front() == static_cast<unsigned long long>(num_items - 1));
}
