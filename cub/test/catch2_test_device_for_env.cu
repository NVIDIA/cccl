// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_for.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/tuning/tuning_for.cuh>

#if TEST_LAUNCH == 0
#  include <cuda/algorithm>
#endif
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/execution.policy.h>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/functional>
#include <cuda/std/array>
#include <cuda/std/execution>
#include <cuda/std/mdspan>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <sstream> // IWYU pragma: keep

#include <block_size_extracting_helpers.h>

#include "cub_test_macros.h" // IWYU pragma: keep
#if TEST_LAUNCH == 0
#  include <c2h/buffer_utils.cuh>
#endif
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <catch2_test_launch_helper.h> // IWYU pragma: keep

// %PARAM% TEST_LAUNCH lid 0:1:2

struct square_ref_op
{
  __device__ void operator()(int& i)
  {
    i *= i;
  }
};

struct square_idx_op
{
  int* d_ptr;

  __device__ void operator()(int i) const
  {
    d_ptr[i] *= d_ptr[i];
  }
};

struct odd_count_op
{
  int* d_count;

  __device__ void operator()(int i) const
  {
    if (i % 2 == 1)
    {
      atomicAdd(d_count, 1);
    }
  }
};

// Rank 2 so that layout_left and layout_right disagree, and keyed on the coordinates so that the
// mapping is actually observed rather than just the linear index.
struct store_coords_op
{
  int* output;

  __device__ void operator()(int index, int x, int y) const
  {
    output[index] = (x * 10) + y;
  }
};

using coords_extents = cuda::std::extents<int, 2, 3>;

// layout_right varies the rightmost coordinate fastest, layout_left the leftmost
inline cuda::std::array<int, 6> layout_right_coords()
{
  return cuda::std::array<int, 6>{0, 1, 2, 10, 11, 12};
}

inline cuda::std::array<int, 6> layout_left_coords()
{
  return cuda::std::array<int, 6>{0, 10, 1, 11, 2, 12};
}

template <int ThreadsPerBlock>
struct for_each_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::ForPolicy
  {
    return {ThreadsPerBlock, 2};
  }
};

template <int ThreadsPerBlock>
struct for_each_tuning_transformer
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::ForPolicy policy) const
    -> cub::ForPolicy
  {
    policy.threads_per_block = ThreadsPerBlock;
    return policy;
  }
};

using block_size_check_t = block_size_extracting_op<cuda::always_false>;

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

// Regression guard for stream wrappers (PR #7798): non-copyable types implicitly convertible to
// cudaStream_t must bind to the env APIs by const& without being copied. The conversion operator
// must be const-qualified, since the env is queried through a const reference.
struct non_copyable_stream_wrapper
{
  cudaStream_t stream;

  explicit non_copyable_stream_wrapper(cudaStream_t stream_in)
      : stream(stream_in)
  {}
  non_copyable_stream_wrapper(const non_copyable_stream_wrapper&)            = delete;
  non_copyable_stream_wrapper& operator=(const non_copyable_stream_wrapper&) = delete;

  operator cudaStream_t() const
  {
    return stream;
  }
};

struct with_stream_method
{
  cudaStream_t str;

  cudaStream_t stream() const
  {
    return str;
  }
};

struct with_get_stream_method
{
  cudaStream_t stream;

  cudaStream_t get_stream() const
  {
    return stream;
  }
};

static_assert(cuda::std::__is_callable_v<cuda::get_stream_t, const non_copyable_stream_wrapper&>);

template <class TestFn>
void test_env_kinds(TestFn test_fn)
{
  const cuda::stream stream = c2h::make_current_device_stream();
  const auto default_stream = c2h::default_stream_ref();

  SECTION("default environment")
  {
    test_fn(cuda::std::execution::env<>{}, default_stream);
  }

  SECTION("raw cudaStream_t")
  {
    test_fn(stream.get(), cuda::stream_ref{stream});
  }

  SECTION("cuda::stream_ref")
  {
    test_fn(cuda::stream_ref{stream}, cuda::stream_ref{stream});
  }

  SECTION("cuda::stream")
  {
    test_fn(stream, cuda::stream_ref{stream});
  }

  SECTION("environment with stream")
  {
    test_fn(cuda::std::execution::env{cuda::stream_ref{stream}}, cuda::stream_ref{stream});
  }

  SECTION("non-copyable wrapper convertible to cudaStream_t")
  {
    const non_copyable_stream_wrapper wrapper{stream.get()};
    test_fn(wrapper, cuda::stream_ref{stream});
  }

  SECTION("type with a stream() member")
  {
    test_fn(with_stream_method{stream.get()}, cuda::stream_ref{stream});
  }

  SECTION("type with a get_stream() member")
  {
    test_fn(with_get_stream_method{stream.get()}, cuda::stream_ref{stream});
  }

  SECTION("environment with a get_stream prop")
  {
    // MSVC has trouble nesting two aggregate initializations with CTAD
    auto stream_prop = cuda::std::execution::prop{cuda::get_stream, cuda::stream_ref{stream}};
    test_fn(cuda::std::execution::env{cuda::std::move(stream_prop)}, cuda::stream_ref{stream});
  }

  SECTION("cuda::execution::gpu")
  {
    test_fn(cuda::execution::gpu, default_stream);
  }

  SECTION("cuda::execution::gpu with stream")
  {
    test_fn(cuda::execution::gpu.with(cuda::get_stream, cuda::stream_ref{stream}), cuda::stream_ref{stream});
  }
}

struct capture_args
{
  int* data;
  int* count;
  int num_items;
  void* d_temp_storage;
  size_t temp_storage_bytes;
};

// A failed REQUIRE unwinds past EndCapture, and an abandoned capture poisons every later
// default-stream CUDA call in the process, so the destructor closes the capture on unwind.
struct stream_capture_guard
{
  cudaStream_t stream;
  bool active = true;

  explicit stream_capture_guard(cudaStream_t stream_in)
      : stream(stream_in)
  {
    REQUIRE(cudaSuccess == cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  }

  stream_capture_guard(const stream_capture_guard&)            = delete;
  stream_capture_guard& operator=(const stream_capture_guard&) = delete;

  ~stream_capture_guard()
  {
    if (active)
    {
      cudaGraph_t graph{};
      static_cast<void>(cudaStreamEndCapture(stream, &graph));
      static_cast<void>(cudaGraphDestroy(graph));
      static_cast<void>(cudaGetLastError()); // reset the sticky error state left by the aborted capture
    }
  }

  size_t finish_and_count_nodes()
  {
    active = false;
    cudaGraph_t graph{};
    REQUIRE(cudaSuccess == cudaStreamEndCapture(stream, &graph));
    size_t num_nodes = 0;
    REQUIRE(cudaSuccess == cudaGraphGetNodes(graph, nullptr, &num_nodes));
    REQUIRE(cudaSuccess == cudaGraphDestroy(graph));
    return num_nodes;
  }
};

template <class LaunchFn>
void test_env_stream_routing(LaunchFn launch)
{
  const cuda::stream stream = c2h::make_current_device_stream();

  // allocation is not capturable, so everything the launches touch is set up before capture begins
  auto vec          = c2h::make_device_buffer<int>(stream, coords_extents{}.extent(0) * coords_extents{}.extent(1), 1);
  auto count        = c2h::make_device_buffer<int>(stream, {0});
  auto temp_storage = c2h::make_device_buffer<std::uint8_t>(stream, 1, cuda::no_init);
  const capture_args args{
    vec.data(), count.data(), static_cast<int>(vec.size()), temp_storage.data(), temp_storage.size()};

  stream_capture_guard capture{stream.get()};

  SECTION("raw cudaStream_t")
  {
    launch(args, stream.get());
  }

  SECTION("cuda::stream_ref")
  {
    launch(args, cuda::stream_ref{stream});
  }

  SECTION("cuda::stream")
  {
    launch(args, stream);
  }

  SECTION("environment with stream")
  {
    launch(args, cuda::std::execution::env{cuda::stream_ref{stream}});
  }

  SECTION("non-copyable wrapper convertible to cudaStream_t")
  {
    const non_copyable_stream_wrapper wrapper{stream.get()};
    launch(args, wrapper);
  }

  SECTION("type with a stream() member")
  {
    launch(args, with_stream_method{stream.get()});
  }

  SECTION("type with a get_stream() member")
  {
    launch(args, with_get_stream_method{stream.get()});
  }

  SECTION("environment with a get_stream prop")
  {
    // MSVC has trouble nesting two aggregate initializations with CTAD
    auto stream_prop = cuda::std::execution::prop{cuda::get_stream, cuda::stream_ref{stream}};
    launch(args, cuda::std::execution::env{cuda::std::move(stream_prop)});
  }

  SECTION("cuda::execution::gpu with stream")
  {
    launch(args, cuda::execution::gpu.with(cuda::get_stream, cuda::stream_ref{stream}));
  }

  CHECK(capture.finish_and_count_nodes() == 2); // one for the single-phase call, one for the two-phase call
}

// None of the tests below use the launch wrappers, so they would run identically in every
// TEST_LAUNCH variant; restrict them to the host-launch variant to avoid redundant runs.
#if TEST_LAUNCH == 0

// -----------------------------------------------------------------------
// Bulk
// -----------------------------------------------------------------------

CUB_TEST("DeviceFor::Bulk env uses custom stream", "[for][env]", CUB_SMALL)
{
  const cuda::stream stream = c2h::make_current_device_stream();

  auto vec = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  const square_idx_op op{vec.data()};

  const auto env = cuda::std::execution::env{cuda::stream_ref{stream}};

  const auto error = cub::DeviceFor::Bulk(4, op, env);
  REQUIRE(error == cudaSuccess);

  const cuda::std::array<int, 4> expected{1, 4, 9, 16};
  REQUIRE_THAT_QUIET(vec, c2h::Equals(stream, expected));
}

// -----------------------------------------------------------------------
// ForEachN
// -----------------------------------------------------------------------

CUB_TEST("DeviceFor::ForEachN env uses custom stream", "[for][env]", CUB_SMALL)
{
  const cuda::stream stream = c2h::make_current_device_stream();

  auto vec = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  const square_ref_op op{};

  const auto env = cuda::std::execution::env{cuda::stream_ref{stream}};

  const auto error = cub::DeviceFor::ForEachN(vec.begin(), static_cast<int>(vec.size()), op, env);
  REQUIRE(error == cudaSuccess);

  const cuda::std::array<int, 4> expected{1, 4, 9, 16};
  REQUIRE_THAT_QUIET(vec, c2h::Equals(stream, expected));
}

// __for_each_n is the internal two-phase entry point other device algorithms compose with
CUB_TEST("DeviceFor::__for_each_n two-phase overload takes an environment", "[for][env]", CUB_SMALL)
{
  const cuda::stream stream = c2h::make_current_device_stream();

  auto vec = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  const square_ref_op op{};
  const auto num_items = static_cast<int>(vec.size());

  const auto env = cuda::std::execution::env{cuda::stream_ref{stream}};

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceFor::__for_each_n(nullptr, temp_storage_bytes, vec.begin(), num_items, op, env));
  REQUIRE(temp_storage_bytes > 0);

  auto temp_storage          = c2h::make_device_buffer<std::uint8_t>(stream, temp_storage_bytes, cuda::no_init);
  void* const d_temp_storage = temp_storage.data();
  REQUIRE(
    cudaSuccess == cub::DeviceFor::__for_each_n(d_temp_storage, temp_storage_bytes, vec.begin(), num_items, op, env));

  const cuda::std::array<int, 4> expected{1, 4, 9, 16};
  REQUIRE_THAT_QUIET(vec, c2h::Equals(stream, expected));
}

// -----------------------------------------------------------------------
// ForEach
// -----------------------------------------------------------------------

CUB_TEST("DeviceFor::ForEach env uses custom stream", "[for][env]", CUB_SMALL)
{
  const cuda::stream stream = c2h::make_current_device_stream();

  auto vec = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  const square_ref_op op{};

  const auto env = cuda::std::execution::env{cuda::stream_ref{stream}};

  const auto error = cub::DeviceFor::ForEach(vec.begin(), vec.end(), op, env);
  REQUIRE(error == cudaSuccess);

  const cuda::std::array<int, 4> expected{1, 4, 9, 16};
  REQUIRE_THAT_QUIET(vec, c2h::Equals(stream, expected));
}

// -----------------------------------------------------------------------
// ForEachCopyN
// -----------------------------------------------------------------------

CUB_TEST("DeviceFor::ForEachCopyN env uses custom stream", "[for][env]", CUB_SMALL)
{
  const cuda::stream stream = c2h::make_current_device_stream();

  auto vec   = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  auto count = c2h::make_device_buffer<int>(stream, {0});
  const odd_count_op op{count.data()};

  const auto env = cuda::std::execution::env{cuda::stream_ref{stream}};

  const auto error = cub::DeviceFor::ForEachCopyN(vec.begin(), static_cast<int>(vec.size()), op, env);
  REQUIRE(error == cudaSuccess);

  const cuda::std::array<int, 1> expected_count{2};
  REQUIRE_THAT_QUIET(count, c2h::Equals(stream, expected_count));
}

// -----------------------------------------------------------------------
// ForEachCopy
// -----------------------------------------------------------------------

CUB_TEST("DeviceFor::ForEachCopy env uses custom stream", "[for][env]", CUB_SMALL)
{
  const cuda::stream stream = c2h::make_current_device_stream();

  auto vec   = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  auto count = c2h::make_device_buffer<int>(stream, {0});
  const odd_count_op op{count.data()};

  const auto env = cuda::std::execution::env{cuda::stream_ref{stream}};

  const auto error = cub::DeviceFor::ForEachCopy(vec.begin(), vec.end(), op, env);
  REQUIRE(error == cudaSuccess);

  const cuda::std::array<int, 1> expected_count{2};
  REQUIRE_THAT_QUIET(count, c2h::Equals(stream, expected_count));
}

// -----------------------------------------------------------------------
// Environment kinds accepted by the single-phase and two-phase APIs
// -----------------------------------------------------------------------

CUB_TEST("DeviceFor::Bulk single-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto vec = c2h::make_device_buffer<int>(stream, c2h::current_device(), {1, 2, 3, 4});
    const square_idx_op op{vec.data()};

    REQUIRE(cudaSuccess == cub::DeviceFor::Bulk(4, op, env));

    const cuda::std::array<int, 4> expected{1, 4, 9, 16};
    REQUIRE_THAT_QUIET(vec, c2h::Equals(stream, expected));
  });
}

CUB_TEST("DeviceFor::Bulk two-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto vec = c2h::make_device_buffer<int>(stream, c2h::current_device(), {1, 2, 3, 4});
    const square_idx_op op{vec.data()};

    size_t temp_storage_bytes = 0;
    REQUIRE(cudaSuccess == cub::DeviceFor::Bulk(nullptr, temp_storage_bytes, 4, op, env));
    REQUIRE(temp_storage_bytes > 0);

    auto temp_storage =
      c2h::make_device_buffer<std::uint8_t>(stream, c2h::current_device(), temp_storage_bytes, cuda::no_init);
    void* const d_temp_storage = temp_storage.data();
    REQUIRE(cudaSuccess == cub::DeviceFor::Bulk(d_temp_storage, temp_storage_bytes, 4, op, env));

    const cuda::std::array<int, 4> expected{1, 4, 9, 16};
    REQUIRE_THAT_QUIET(vec, c2h::Equals(stream, expected));
  });
}

CUB_TEST("DeviceFor::ForEachN single-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto vec = c2h::make_device_buffer<int>(stream, c2h::current_device(), {1, 2, 3, 4});
    const square_ref_op op{};

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachN(vec.begin(), static_cast<int>(vec.size()), op, env));

    const cuda::std::array<int, 4> expected{1, 4, 9, 16};
    REQUIRE_THAT_QUIET(vec, c2h::Equals(stream, expected));
  });
}

CUB_TEST("DeviceFor::ForEachN two-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto vec = c2h::make_device_buffer<int>(stream, c2h::current_device(), {1, 2, 3, 4});
    const square_ref_op op{};
    const auto num_items = static_cast<int>(vec.size());

    size_t temp_storage_bytes = 0;
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachN(nullptr, temp_storage_bytes, vec.begin(), num_items, op, env));
    REQUIRE(temp_storage_bytes > 0);

    auto temp_storage =
      c2h::make_device_buffer<std::uint8_t>(stream, c2h::current_device(), temp_storage_bytes, cuda::no_init);
    void* const d_temp_storage = temp_storage.data();
    REQUIRE(
      cudaSuccess == cub::DeviceFor::ForEachN(d_temp_storage, temp_storage_bytes, vec.begin(), num_items, op, env));

    const cuda::std::array<int, 4> expected{1, 4, 9, 16};
    REQUIRE_THAT_QUIET(vec, c2h::Equals(stream, expected));
  });
}

CUB_TEST("DeviceFor::ForEach single-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto vec = c2h::make_device_buffer<int>(stream, c2h::current_device(), {1, 2, 3, 4});
    const square_ref_op op{};

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEach(vec.begin(), vec.end(), op, env));

    const cuda::std::array<int, 4> expected{1, 4, 9, 16};
    REQUIRE_THAT_QUIET(vec, c2h::Equals(stream, expected));
  });
}

CUB_TEST("DeviceFor::ForEach two-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto vec = c2h::make_device_buffer<int>(stream, c2h::current_device(), {1, 2, 3, 4});
    const square_ref_op op{};

    size_t temp_storage_bytes = 0;
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEach(nullptr, temp_storage_bytes, vec.begin(), vec.end(), op, env));
    REQUIRE(temp_storage_bytes > 0);

    auto temp_storage =
      c2h::make_device_buffer<std::uint8_t>(stream, c2h::current_device(), temp_storage_bytes, cuda::no_init);
    void* const d_temp_storage = temp_storage.data();
    REQUIRE(
      cudaSuccess == cub::DeviceFor::ForEach(d_temp_storage, temp_storage_bytes, vec.begin(), vec.end(), op, env));

    const cuda::std::array<int, 4> expected{1, 4, 9, 16};
    REQUIRE_THAT_QUIET(vec, c2h::Equals(stream, expected));
  });
}

CUB_TEST("DeviceFor::ForEachCopyN single-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto vec   = c2h::make_device_buffer<int>(stream, c2h::current_device(), {1, 2, 3, 4});
    auto count = c2h::make_device_buffer<int>(stream, c2h::current_device(), {0});
    const odd_count_op op{count.data()};

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachCopyN(vec.begin(), static_cast<int>(vec.size()), op, env));

    const cuda::std::array<int, 1> expected{2};
    REQUIRE_THAT_QUIET(count, c2h::Equals(stream, expected));
  });
}

CUB_TEST("DeviceFor::ForEachCopyN two-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto vec             = c2h::make_device_buffer<int>(stream, c2h::current_device(), {1, 2, 3, 4});
    auto count           = c2h::make_device_buffer<int>(stream, c2h::current_device(), {0});
    const auto num_items = static_cast<int>(vec.size());
    const odd_count_op op{count.data()};

    size_t temp_storage_bytes = 0;
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachCopyN(nullptr, temp_storage_bytes, vec.begin(), num_items, op, env));
    REQUIRE(temp_storage_bytes > 0);

    auto temp_storage =
      c2h::make_device_buffer<std::uint8_t>(stream, c2h::current_device(), temp_storage_bytes, cuda::no_init);
    REQUIRE(cudaSuccess
            == cub::DeviceFor::ForEachCopyN(temp_storage.data(), temp_storage_bytes, vec.begin(), num_items, op, env));

    const cuda::std::array<int, 1> expected{2};
    REQUIRE_THAT_QUIET(count, c2h::Equals(stream, expected));
  });
}

CUB_TEST("DeviceFor::ForEachCopy single-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto vec   = c2h::make_device_buffer<int>(stream, c2h::current_device(), {1, 2, 3, 4});
    auto count = c2h::make_device_buffer<int>(stream, c2h::current_device(), {0});
    const odd_count_op op{count.data()};

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachCopy(vec.begin(), vec.end(), op, env));

    const cuda::std::array<int, 1> expected{2};
    REQUIRE_THAT_QUIET(count, c2h::Equals(stream, expected));
  });
}

CUB_TEST("DeviceFor::ForEachCopy two-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto vec   = c2h::make_device_buffer<int>(stream, c2h::current_device(), {1, 2, 3, 4});
    auto count = c2h::make_device_buffer<int>(stream, c2h::current_device(), {0});
    const odd_count_op op{count.data()};

    size_t temp_storage_bytes = 0;
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachCopy(nullptr, temp_storage_bytes, vec.begin(), vec.end(), op, env));
    REQUIRE(temp_storage_bytes > 0);

    auto temp_storage =
      c2h::make_device_buffer<std::uint8_t>(stream, c2h::current_device(), temp_storage_bytes, cuda::no_init);
    REQUIRE(cudaSuccess
            == cub::DeviceFor::ForEachCopy(temp_storage.data(), temp_storage_bytes, vec.begin(), vec.end(), op, env));

    const cuda::std::array<int, 1> expected{2};
    REQUIRE_THAT_QUIET(count, c2h::Equals(stream, expected));
  });
}

CUB_TEST("DeviceFor::ForEachInExtents single-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto output = c2h::make_device_buffer<int>(
      stream, c2h::current_device(), coords_extents{}.extent(0) * coords_extents{}.extent(1), cuda::no_init);
    const store_coords_op op{output.data()};

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInExtents(coords_extents{}, op, env));

    REQUIRE_THAT_QUIET(output, c2h::Equals(stream, layout_right_coords()));
  });
}

CUB_TEST("DeviceFor::ForEachInExtents two-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto output = c2h::make_device_buffer<int>(
      stream, c2h::current_device(), coords_extents{}.extent(0) * coords_extents{}.extent(1), cuda::no_init);
    const store_coords_op op{output.data()};

    size_t temp_storage_bytes = 0;
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInExtents(nullptr, temp_storage_bytes, coords_extents{}, op, env));
    REQUIRE(temp_storage_bytes > 0);

    auto temp_storage =
      c2h::make_device_buffer<std::uint8_t>(stream, c2h::current_device(), temp_storage_bytes, cuda::no_init);
    REQUIRE(cudaSuccess
            == cub::DeviceFor::ForEachInExtents(temp_storage.data(), temp_storage_bytes, coords_extents{}, op, env));

    REQUIRE_THAT_QUIET(output, c2h::Equals(stream, layout_right_coords()));
  });
}

CUB_TEST("DeviceFor::ForEachInLayout single-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto output = c2h::make_device_buffer<int>(
      stream, c2h::current_device(), coords_extents{}.extent(0) * coords_extents{}.extent(1), cuda::no_init);
    const auto mapping = cuda::std::layout_left::mapping<coords_extents>{};
    const store_coords_op op{output.data()};

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInLayout(mapping, op, env));

    REQUIRE_THAT_QUIET(output, c2h::Equals(stream, layout_left_coords()));
  });
}

CUB_TEST("DeviceFor::ForEachInLayout two-phase API accepts environments", "[for][env]", CUB_SMALL)
{
  test_env_kinds([](const auto& env, cuda::stream_ref stream) {
    auto output = c2h::make_device_buffer<int>(
      stream, c2h::current_device(), coords_extents{}.extent(0) * coords_extents{}.extent(1), cuda::no_init);
    const auto mapping = cuda::std::layout_left::mapping<coords_extents>{};
    const store_coords_op op{output.data()};

    size_t temp_storage_bytes = 0;
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInLayout(nullptr, temp_storage_bytes, mapping, op, env));
    REQUIRE(temp_storage_bytes > 0);

    auto temp_storage =
      c2h::make_device_buffer<std::uint8_t>(stream, c2h::current_device(), temp_storage_bytes, cuda::no_init);
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInLayout(temp_storage.data(), temp_storage_bytes, mapping, op, env));

    REQUIRE_THAT_QUIET(output, c2h::Equals(stream, layout_left_coords()));
  });
}

// -----------------------------------------------------------------------
// Stream routing
// -----------------------------------------------------------------------

// Value checks alone do not reliably expose a launch routed to the wrong stream.
// Capturing the environment's stream
// makes the routing observable -- a launch into any other stream fails the capture.

CUB_TEST("DeviceFor::Bulk launches on the environment's stream", "[for][env]", CUB_SMALL)
{
  test_env_stream_routing([](const capture_args& args, const auto& env) {
    size_t bytes = args.temp_storage_bytes;
    const square_idx_op op{args.data};

    REQUIRE(cudaSuccess == cub::DeviceFor::Bulk(args.num_items, op, env));
    REQUIRE(cudaSuccess == cub::DeviceFor::Bulk(args.d_temp_storage, bytes, args.num_items, op, env));
  });
}

CUB_TEST("DeviceFor::ForEachN launches on the environment's stream", "[for][env]", CUB_SMALL)
{
  test_env_stream_routing([](const capture_args& args, const auto& env) {
    size_t bytes = args.temp_storage_bytes;
    const square_ref_op op{};

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachN(args.data, args.num_items, op, env));
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachN(args.d_temp_storage, bytes, args.data, args.num_items, op, env));
  });
}

CUB_TEST("DeviceFor::ForEach launches on the environment's stream", "[for][env]", CUB_SMALL)
{
  test_env_stream_routing([](const capture_args& args, const auto& env) {
    size_t bytes = args.temp_storage_bytes;
    const square_ref_op op{};
    int* last = args.data + args.num_items;

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEach(args.data, last, op, env));
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEach(args.d_temp_storage, bytes, args.data, last, op, env));
  });
}

CUB_TEST("DeviceFor::ForEachCopyN launches on the environment's stream", "[for][env]", CUB_SMALL)
{
  test_env_stream_routing([](const capture_args& args, const auto& env) {
    size_t bytes = args.temp_storage_bytes;
    const odd_count_op op{args.count};

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachCopyN(args.data, args.num_items, op, env));
    REQUIRE(
      cudaSuccess == cub::DeviceFor::ForEachCopyN(args.d_temp_storage, bytes, args.data, args.num_items, op, env));
  });
}

CUB_TEST("DeviceFor::ForEachCopy launches on the environment's stream", "[for][env]", CUB_SMALL)
{
  test_env_stream_routing([](const capture_args& args, const auto& env) {
    size_t bytes = args.temp_storage_bytes;
    const odd_count_op op{args.count};
    int* last = args.data + args.num_items;

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachCopy(args.data, last, op, env));
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachCopy(args.d_temp_storage, bytes, args.data, last, op, env));
  });
}

CUB_TEST("DeviceFor::ForEachInExtents launches on the environment's stream", "[for][env]", CUB_SMALL)
{
  test_env_stream_routing([](const capture_args& args, const auto& env) {
    size_t bytes = args.temp_storage_bytes;
    const store_coords_op op{args.data};

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInExtents(coords_extents{}, op, env));
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInExtents(args.d_temp_storage, bytes, coords_extents{}, op, env));
  });
}

CUB_TEST("DeviceFor::ForEachInLayout launches on the environment's stream", "[for][env]", CUB_SMALL)
{
  test_env_stream_routing([](const capture_args& args, const auto& env) {
    size_t bytes = args.temp_storage_bytes;
    const store_coords_op op{args.data};
    const auto mapping = cuda::std::layout_left::mapping<coords_extents>{};

    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInLayout(mapping, op, env));
    REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInLayout(args.d_temp_storage, bytes, mapping, op, env));
  });
}

CUB_TEST("DeviceFor::Bulk can be tuned", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};

  REQUIRE(cudaSuccess == cub::DeviceFor::Bulk(4, op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceFor::ForEachN can be tuned", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_data                              = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};

  REQUIRE(cudaSuccess == cub::DeviceFor::ForEachN(d_data.begin(), static_cast<int>(d_data.size()), op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceFor::ForEach can be tuned", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_data                              = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};

  REQUIRE(cudaSuccess == cub::DeviceFor::ForEach(d_data.begin(), d_data.end(), op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceFor::ForEachCopyN can be tuned", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_data                              = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};

  REQUIRE(cudaSuccess == cub::DeviceFor::ForEachCopyN(d_data.begin(), static_cast<int>(d_data.size()), op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceFor::ForEachCopy can be tuned", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_data                              = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};

  REQUIRE(cudaSuccess == cub::DeviceFor::ForEachCopy(d_data.begin(), d_data.end(), op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceFor::Bulk two-phase API propagates tuning", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceFor::Bulk(nullptr, temp_storage_bytes, 4, op, env));

  auto temp_storage          = c2h::make_device_buffer<std::uint8_t>(stream, temp_storage_bytes, cuda::no_init);
  void* const d_temp_storage = temp_storage.data();
  REQUIRE(cudaSuccess == cub::DeviceFor::Bulk(d_temp_storage, temp_storage_bytes, 4, op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceFor::ForEachN two-phase API propagates tuning", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_data                              = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};
  const auto num_items = static_cast<int>(d_data.size());

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceFor::ForEachN(nullptr, temp_storage_bytes, d_data.begin(), num_items, op, env));

  auto temp_storage          = c2h::make_device_buffer<std::uint8_t>(stream, temp_storage_bytes, cuda::no_init);
  void* const d_temp_storage = temp_storage.data();
  REQUIRE(
    cudaSuccess == cub::DeviceFor::ForEachN(d_temp_storage, temp_storage_bytes, d_data.begin(), num_items, op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceFor::ForEach two-phase API propagates tuning", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_data                              = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceFor::ForEach(nullptr, temp_storage_bytes, d_data.begin(), d_data.end(), op, env));

  auto temp_storage          = c2h::make_device_buffer<std::uint8_t>(stream, temp_storage_bytes, cuda::no_init);
  void* const d_temp_storage = temp_storage.data();
  REQUIRE(
    cudaSuccess == cub::DeviceFor::ForEach(d_temp_storage, temp_storage_bytes, d_data.begin(), d_data.end(), op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceFor::ForEachCopyN two-phase API propagates tuning", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_data                              = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};
  const auto num_items = static_cast<int>(d_data.size());

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceFor::ForEachCopyN(nullptr, temp_storage_bytes, d_data.begin(), num_items, op, env));

  auto temp_storage          = c2h::make_device_buffer<std::uint8_t>(stream, temp_storage_bytes, cuda::no_init);
  void* const d_temp_storage = temp_storage.data();
  REQUIRE(cudaSuccess
          == cub::DeviceFor::ForEachCopyN(d_temp_storage, temp_storage_bytes, d_data.begin(), num_items, op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceFor::ForEachCopy two-phase API propagates tuning", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_data                              = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4});
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};

  size_t temp_storage_bytes = 0;
  REQUIRE(
    cudaSuccess == cub::DeviceFor::ForEachCopy(nullptr, temp_storage_bytes, d_data.begin(), d_data.end(), op, env));

  auto temp_storage          = c2h::make_device_buffer<std::uint8_t>(stream, temp_storage_bytes, cuda::no_init);
  void* const d_temp_storage = temp_storage.data();
  REQUIRE(cudaSuccess
          == cub::DeviceFor::ForEachCopy(d_temp_storage, temp_storage_bytes, d_data.begin(), d_data.end(), op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceFor::ForEachInExtents two-phase API propagates tuning", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  using extents_type                       = cuda::std::extents<int, 4>;
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInExtents(nullptr, temp_storage_bytes, extents_type{}, op, env));

  auto temp_storage          = c2h::make_device_buffer<std::uint8_t>(stream, temp_storage_bytes, cuda::no_init);
  void* const d_temp_storage = temp_storage.data();
  REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInExtents(d_temp_storage, temp_storage_bytes, extents_type{}, op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceFor::ForEachInLayout two-phase API propagates tuning", "[for][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  using extents_type                       = cuda::std::extents<int, 4>;
  const auto mapping                       = cuda::std::layout_left::mapping<extents_type>{};
  const block_size_check_t op{d_block_size.data()};
  const auto env =
    cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning<target_block_size>{})};

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInLayout(nullptr, temp_storage_bytes, mapping, op, env));

  auto temp_storage          = c2h::make_device_buffer<std::uint8_t>(stream, temp_storage_bytes, cuda::no_init);
  void* const d_temp_storage = temp_storage.data();
  REQUIRE(cudaSuccess == cub::DeviceFor::ForEachInLayout(d_temp_storage, temp_storage_bytes, mapping, op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

#endif // TEST_LAUNCH == 0

// DeviceFor::Bulk allocates no temporary storage, so it cannot be driven through a launch wrapper
#if TEST_LAUNCH == 0

CUB_TEST("DeviceFor::Bulk tuning can be modified", "[for][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, {0u});
  const block_size_check_t op{d_block_size.data()};

  {
    const auto default_stream = c2h::default_stream_ref();
    default_stream.wait(stream);
    REQUIRE(cudaSuccess == cub::DeviceFor::Bulk(4, op, cuda::std::execution::env<>{}));
    const unsigned int default_block_size = c2h::read_single(default_stream, d_block_size);
    REQUIRE(default_block_size != target_block_size);
    cuda::fill_bytes(stream, d_block_size, 0);
  }

  const auto env = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::tune(for_each_tuning_transformer<target_block_size>{})};

  REQUIRE(cudaSuccess == cub::DeviceFor::Bulk(4, op, env));
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

#endif // TEST_LAUNCH == 0

// Compile-time checks; cheap enough to keep a test in every TEST_LAUNCH variant.
#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test ForPolicy properties", "[for][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::ForPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::ForPolicy>);

  // aggregate init
  constexpr auto p1 = cub::ForPolicy{128, 4};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::ForPolicy{.threads_per_block = 128, .items_per_thread = 4};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2 = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  auto to_string = [](const auto& p) {
    std::ostringstream os;
    os << p;
    // the stream that CUB logs the policy with must format it like a standard stream with std::boolalpha
    std::ostringstream alpha_os;
    alpha_os << std::boolalpha << p;
    cub::detail::log_stream log_os;
    log_os << p;
    REQUIRE(alpha_os.str() == log_os.c_str());
    return os.str();
  };
  REQUIRE(to_string(p1) == "ForPolicy { .threads_per_block = 128, .items_per_thread = 4 }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
