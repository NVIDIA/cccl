// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <thrust/detail/config.h>

#include <cub/device/device_for.cuh> // IWYU pragma: keep
#include <cub/device/device_transform.cuh>
#include <cub/device/dispatch/kernels/kernel_transform.cuh>
#include <cub/device/dispatch/tuning/tuning_transform.cuh> // IWYU pragma: keep
#include <cub/iterator/cache_modified_output_iterator.cuh>
#include <cub/thread/thread_store.cuh>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/functional.h>
#include <thrust/iterator/detail/normal_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/logical.h>
#include <thrust/reduce.h> // IWYU pragma: keep
#include <thrust/sequence.h>
#include <thrust/system/cuda/detail/core/triple_chevron_launch.h> // IWYU pragma: keep
#include <thrust/system/cuda/execution_policy.h> // IWYU pragma: keep
#include <thrust/zip_function.h>

#include <cuda/__memory/aligned_ptr.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/devices> // IWYU pragma: keep
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/iterator>
#include <cuda/memory_resource>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/memory>
#include <cuda/std/span>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda/type_traits>

#include <nv/target>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <numeric>
#include <ostream>
#include <sstream>
#include <string>

#include "catch2_large_problem_helper.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_allocation_failure.h>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>
#include <c2h/device_policy.h>
#include <c2h/test_util_vec.h> // IWYU pragma: keep
#include <c2h/vector_generators.h>

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceTransform::Transform, transform_many);
DECLARE_LAUNCH_WRAPPER(cub::DeviceTransform::TransformStableArgumentAddresses, transform_many_stable);
DECLARE_LAUNCH_WRAPPER(cub::DeviceTransform::Generate, generate);
DECLARE_LAUNCH_WRAPPER(cub::DeviceTransform::Fill, fill);

CUB_TEST("DeviceTransform::Transform BabelStream add",
         "[device][transform]",
         CUB_SMALL,
         c2h::type_list<std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t, uchar3>)
{
  const auto stream = c2h::make_current_device_stream();

  using type     = c2h::get<0, TestType>;
  using offset_t = cuda::std::int64_t;

  // test edge cases around 16, 128, page size, and full tile
  const offset_t num_items = GENERATE(0, 1, 15, 16, 17, 127, 128, 129, 4095, 4096, 4097, 100'000);
  CAPTURE(c2h::type_name<type>(), c2h::type_name<offset_t>(), num_items);

  const auto a = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items);
  const auto b = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items);

  auto result = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  transform_many(cuda::std::make_tuple(a.d_items.data(), b.d_items.data()),
                 result.data(),
                 num_items,
                 cuda::std::plus<type>{},
                 stream);

  // compute reference and verify
  auto reference_h = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::transform(a.h_items.begin(), a.h_items.end(), b.h_items.begin(), reference_h.begin(), std::plus<type>{});
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference_h));
}

// note: because this uses a fancy iterator type, it will only test the fallback kernel
CUB_TEST("DeviceTransform::Transform works for large number of items",
         "[device][transform][skip-cs-initcheck][skip-cs-racecheck][skip-cs-synccheck]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using offset_t = cuda::std::int64_t;
  CAPTURE(c2h::type_name<offset_t>());
  const auto num_items = detail::make_large_offset<offset_t>();

  const auto in_it              = cuda::counting_iterator(offset_t{0});
  const auto expected_result_it = in_it;

  // Prepare helper to check results
  auto check_result_helper   = detail::large_problem_test_helper(stream, num_items);
  const auto check_result_it = check_result_helper.get_flagging_output_iterator(expected_result_it);

  transform_many(in_it, check_result_it, num_items, cuda::std::identity{}, stream);

  check_result_helper.check_all_results_correct();
}

CUB_TEST("DeviceTransform::Transform with multiple inputs works for large number of items",
         "[device][transform][skip-cs-initcheck][skip-cs-racecheck][skip-cs-synccheck]",
         CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using offset_t = cuda::std::int64_t;
  CAPTURE(c2h::type_name<offset_t>());
  const offset_t num_items = detail::make_large_offset<offset_t>();

  const auto a_it               = cuda::counting_iterator(offset_t{0});
  const auto b_it               = cuda::constant_iterator(offset_t{42});
  const auto expected_result_it = cuda::counting_iterator(offset_t{42});

  // Prepare helper to check results
  auto check_result_helper   = detail::large_problem_test_helper(stream, num_items);
  const auto check_result_it = check_result_helper.get_flagging_output_iterator(expected_result_it);

  transform_many(cuda::std::make_tuple(a_it, b_it), check_result_it, num_items, cuda::std::plus<offset_t>{}, stream);

  check_result_helper.check_all_results_correct();
}

struct times_seven
{
  template <typename T>
  __host__ __device__ auto operator()(T v) const -> T
  {
    return static_cast<T>(v * 7);
  }
};

// Exercises the 32-bit byte-offset overflow regime in transform_kernel_ublkcp (NVIDIA/cccl#8800).
// num_items = 2^30 +/- a few thread blocks: combined with sizeof(type) = 4, byte product
// straddles 4 GiB (negative delta -> just under, positive -> just over). Both deltas fit in I32
// and I64 offset types.
CUB_TEST("DeviceTransform::Transform works with large input",
         "[device][transform][skip-cs-initcheck][skip-cs-racecheck][skip-cs-synccheck]",
         CUB_LARGE)
try
{
  using type     = std::uint32_t;
  using offset_t = cuda::std::int64_t;

  const auto delta         = GENERATE(-123456, 123456);
  const offset_t num_items = static_cast<offset_t>((offset_t{1} << 30) + delta);
  CAPTURE(c2h::type_name<offset_t>(), num_items);

  const auto stream = c2h::make_current_device_stream();
  auto input        = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  c2h::gen(C2H_SEED(1), input);

  auto result = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  transform_many(cuda::std::make_tuple(input.data()), result.data(), num_items, times_seven{}, stream);

  // Compute the expected values on demand to avoid copying the multi-GiB buffers to the host.
  const auto expected = cuda::transform_iterator(input.data(), times_seven{});
  REQUIRE(thrust::equal(c2h::device_policy.on(stream.get()), result.data(), result.data() + num_items, expected));
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}

template <int Alignment>
struct overaligned_addable_and_equal_comparable_policy
{
  template <typename CustomType>
  struct alignas(Alignment) type
  {
    __host__ __device__ static void check(const CustomType& obj)
    {
      _CCCL_VERIFY(cuda::std::is_sufficiently_aligned<Alignment>(&obj),
                   "overaligned_addable_policy_t<Alignment> is not sufficiently aligned");
    }

    __host__ __device__ friend auto operator==(const CustomType& a, const CustomType& b) -> bool
    {
      check(a);
      check(b);
      return a.key == b.key;
    }

    __host__ __device__ friend auto operator+(char u, const CustomType& b) -> CustomType
    {
      check(b);
      CustomType result{};
      result.key = static_cast<size_t>(u) + b.key;
      result.val = b.val;
      return result;
    }
  };
};

template <int Alignment>
using overaligned_t = c2h::custom_type_t<overaligned_addable_and_equal_comparable_policy<Alignment>::template type>;

using huge_t = c2h::custom_type_t<c2h::equal_comparable_t, c2h::accumulateable_t, c2h::huge_data<672>::type>;
static_assert(alignof(huge_t) == 8, "Need a large type with alignment < 16");

using uncommon_types = c2h::type_list<
  // these vector types have a non-power-of-two size, and size and alignment are different
  char3,
  short3,
  int3,
  longlong3,
  // these exceed the memcpy_async (Hopper/Blackwell) and bulk copy alignments (only Blackwell), but are still smaller
  // than the bulk copy alignment on Hopper, so their buffers can start with a head padding there
  overaligned_t<16>,
  overaligned_t<32>,
  overaligned_t<64>,
#if !_CCCL_COMPILER(MSVC) // error C2719: [...] formal parameter with requested alignment of 256 won't be aligned
  overaligned_t<256>, // exceeds copy alignment on Hopper
                      // and exhausts guaranteed shared memory on Hopper (threads_per_block = 256, req. smem = 64KiB)
  overaligned_t<512>, // exhausts guaranteed shared memory on Blackwell (threads_per_block = 128, req. smem = 64KiB)
#endif // !_CCCL_COMPILER(MSVC)
  huge_t>;

struct uncommon_plus
{
  // vector types
  template <typename T>
  __host__ __device__ auto operator()(int8_t a, const T& b) const -> T
  {
    return T{a, 0, 0} + b;
  }

  __host__ __device__ auto operator()(int8_t a, const huge_t& b) const -> huge_t
  {
    huge_t r = b;
    r.key += static_cast<size_t>(a);
    return r;
  }

  __host__ __device__ auto operator()(int8_t a, const overaligned_t<16>& b) const -> overaligned_t<16>
  {
    return a + b;
  }

  __host__ __device__ auto operator()(int8_t a, const overaligned_t<32>& b) const -> overaligned_t<32>
  {
    return a + b;
  }

  __host__ __device__ auto operator()(int8_t a, const overaligned_t<64>& b) const -> overaligned_t<64>
  {
    return a + b;
  }

  __host__ __device__ auto operator()(int8_t a, const overaligned_t<256>& b) const -> overaligned_t<256>
  {
    return a + b;
  }

  __host__ __device__ auto operator()(int8_t a, const overaligned_t<512>& b) const -> overaligned_t<512>
  {
    return a + b;
  }
};

template <typename T>
cuda::std::span<T> aligned_items(cuda::device_buffer<cuda::std::byte>& storage, std::size_t count)
{
  if (count == 0)
  {
    return {};
  }
  auto space          = storage.size();
  void* data          = storage.data();
  auto* const aligned = static_cast<T*>(cuda::std::align(alignof(T), count * sizeof(T), data, space));
  REQUIRE(aligned != nullptr);
  return {aligned, count};
}

CUB_TEST("DeviceTransform::Transform uncommon types", "[device][transform]", CUB_SMALL, uncommon_types)
{
  using type = c2h::get<0, TestType>;

  const int num_items = GENERATE(0, 1, 100, 1'000, 100'000); // try to hit the small and full tile code paths
  // start the second buffer at an element offset, so it is not aligned to the copy alignment for overaligned types
  const int offset_b = GENERATE(0, 1, 3);
  CAPTURE(num_items, offset_b, c2h::type_name<type>());

  const auto stream = c2h::make_current_device_stream();
  // put some bytes at the front, so SMEM has to handle
  // padding between tiles to align them
  const auto a    = c2h::gen_buffers<int8_t>(stream, C2H_SEED(1), num_items, int8_t{0}, int8_t{100});
  const auto seed = C2H_SEED(1);
  const auto run  = [&](cuda::std::span<const type> b, cuda::std::span<const type> b_h, cuda::std::span<type> result) {
    if (!result.empty())
    {
      cuda::fill_bytes(stream, result, 0x5a);
    }
    transform_many(cuda::std::make_tuple(a.d_items.data(), b.subspan(offset_b).data()),
                   result.data(),
                   num_items,
                   uncommon_plus{},
                   stream);

    auto reference_h = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
    std::transform(
      a.h_items.begin(), a.h_items.end(), b_h.subspan(offset_b).begin(), reference_h.begin(), uncommon_plus{});
    auto result_h = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
    c2h::copy_to_host(stream, result, result_h);
    REQUIRE(std::equal(result_h.begin(), result_h.end(), reference_h.begin()));
  };

  const auto count   = static_cast<std::size_t>(num_items);
  const auto b_count = count + static_cast<std::size_t>(offset_b);
  if constexpr (alignof(type) > cuda::mr::default_cuda_malloc_alignment)
  {
    // The checked CUDA resource guarantees 256-byte alignment. Manually align views for larger alignments.
    const auto storage_size = [](std::size_t size) {
      return size == 0 ? 0 : (size * sizeof(type)) + alignof(type) - 1;
    };
    auto b_storage      = c2h::make_device_buffer<cuda::std::byte>(stream, storage_size(b_count), cuda::no_init);
    auto result_storage = c2h::make_device_buffer<cuda::std::byte>(stream, storage_size(count), cuda::no_init);
    const auto b        = aligned_items<type>(b_storage, b_count);
    if (!b.empty())
    {
      cuda::fill_bytes(stream, b, 0);
      c2h::detail::gen_custom_type_state(
        stream,
        seed,
        reinterpret_cast<char*>(b.data()),
        cuda::std::numeric_limits<type>::lowest(),
        cuda::std::numeric_limits<type>::max(),
        b_count,
        sizeof(type));
    }
    auto b_h = c2h::make_host_buffer<type>(stream, b_count, cuda::no_init);
    c2h::copy_to_host(stream, b, b_h);
    run(b, b_h.first(b_h.size()), aligned_items<type>(result_storage, count));
  }
  else
  {
    const auto b = c2h::gen_buffers<type>(stream, seed, b_count);
    auto result  = c2h::make_device_buffer<type>(stream, count, cuda::no_init);
    run(b.d_items.first(b.d_items.size()), b.h_items.first(b.h_items.size()), result.first(result.size()));
  }
}

struct copy_op
{
  template <typename T>
  __host__ __device__ auto operator()(const T& value) const -> T
  {
    return value;
  }
};

// On Ampere, the tiles are staged in shared memory together with the bytes before and after them that pad the copy to
// 16 bytes. This padding is largest when the input starts at the smallest offset that its alignment permits. With
// assertions enabled, the kernel checks that the staged tiles fit into the requested shared memory.
CUB_TEST("DeviceTransform::Transform input with largest padding in shared memory",
         "[device][transform]",
         CUB_SMALL,
         c2h::type_list<char3, short3, int3, longlong3>)
{
  using type = c2h::get<0, TestType>;

  const int num_items = GENERATE(1, 100, 1'000, 100'000); // try to hit the small and full tile code paths
  CAPTURE(num_items, c2h::type_name<type>());

  c2h::device_vector<char> bytes((num_items + 1) * sizeof(type), thrust::no_init);
  c2h::gen(C2H_SEED(1), bytes);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  const auto* input = reinterpret_cast<const type*>(thrust::raw_pointer_cast(bytes.data()) + alignof(type));

  c2h::device_vector<type> result(num_items, thrust::default_init);
  transform_many(input, result.begin(), num_items, copy_op{});

  c2h::host_vector<char> bytes_h = bytes;
  c2h::host_vector<type> reference_h(num_items);
  std::memcpy(reference_h.data(), bytes_h.data() + alignof(type), num_items * sizeof(type));
  REQUIRE(c2h::host_vector<type>(result) == reference_h);
}

struct non_default_constructible
{
  int data;

  non_default_constructible()                                            = delete;
  non_default_constructible(const non_default_constructible&)            = default;
  non_default_constructible& operator=(const non_default_constructible&) = default;
  ~non_default_constructible()                                           = default;

  __host__ __device__ explicit non_default_constructible(int data)
      : data(data)
  {}

  friend __host__ __device__ auto operator==(non_default_constructible a, non_default_constructible b) -> bool
  {
    return a.data == b.data;
  }

  friend auto operator<<(std::ostream& os, const non_default_constructible& value) -> std::ostream&
  {
    return os << value.data;
  }
};
static_assert(!cuda::std::is_trivially_default_constructible_v<non_default_constructible>);
static_assert(!cuda::std::is_default_constructible_v<non_default_constructible>);
static_assert(cuda::std::is_trivially_copyable_v<non_default_constructible>); // as required by the standard
static_assert(::cuda::is_trivially_copyable_v<non_default_constructible>); // CUB uses this check internally

CUB_TEST("DeviceTransform::Transform non-default constructible types", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type          = non_default_constructible;
  const int num_items = GENERATE(0, 1, 100, 1'000, 100'000); // try to hit the small and full tile code paths

  const auto input = c2h::make_device_buffer<type>(stream, num_items, non_default_constructible{42});
  auto result      = c2h::make_device_buffer<type>(stream, num_items, non_default_constructible{0});

  transform_many(cuda::std::make_tuple(input.data()), result.data(), num_items, cuda::std::identity{}, stream);

  const auto reference_h = c2h::make_host_buffer<type>(stream, num_items, non_default_constructible{42});
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference_h));
}

template <typename T>
struct nstream_kernel
{
  static constexpr T scalar = 42;

  __host__ __device__ T operator()(const T& ai, const T& bi, const T& ci) const
  {
    return ai + bi + scalar * ci;
  }
};

// overwrites one input stream
CUB_TEST("DeviceTransform::Transform BabelStream nstream",
         "[device][transform]",
         CUB_SMALL,
         c2h::type_list<std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t>)
{
  const auto stream = c2h::make_current_device_stream();

  using type     = c2h::get<0, TestType>;
  using offset_t = cuda::std::int64_t;

  const offset_t num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  auto a                   = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items);
  const auto b             = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items);
  const auto c             = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items);

  // copy to host before changing

  transform_many(cuda::std::make_tuple(a.d_items.data(), b.d_items.data(), c.d_items.data()),
                 a.d_items.data(),
                 num_items,
                 nstream_kernel<type>{},
                 stream);

  // compute reference and verify
  const auto z = thrust::make_zip_iterator(a.h_items.begin(), b.h_items.begin(), c.h_items.begin());
  std::transform(z, z + num_items, a.h_items.begin(), thrust::make_zip_function(nstream_kernel<type>{}));
  REQUIRE_THAT_QUIET(a.d_items, c2h::Equals(stream, a.h_items));
}

struct sum_five
{
  __host__ __device__ auto operator()(std::int8_t a, std::int16_t b, std::int32_t c, std::int64_t d, float e) const
    -> double
  {
    return static_cast<double>(a) + static_cast<double>(b) + static_cast<double>(c) + static_cast<double>(d)
         + static_cast<double>(e);
  }
};

CUB_TEST("DeviceTransform::Transform add five streams", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const auto a = c2h::gen_buffers<std::int8_t>(stream, C2H_SEED(1), num_items, std::int8_t{10}, std::int8_t{100});
  const auto b = c2h::gen_buffers<std::int16_t>(stream, C2H_SEED(1), num_items, std::int16_t{10}, std::int16_t{100});
  const auto c = c2h::gen_buffers<std::int32_t>(stream, C2H_SEED(1), num_items, std::int32_t{10}, std::int32_t{100});
  const auto d = c2h::gen_buffers<std::int64_t>(stream, C2H_SEED(1), num_items, std::int64_t{10}, std::int64_t{100});
  const auto e = c2h::gen_buffers<float>(stream, C2H_SEED(1), num_items, float{10}, float{100});

  auto result = c2h::make_device_buffer<double>(stream, num_items, cuda::no_init);
  transform_many(
    cuda::std::make_tuple(a.d_items.data(), b.d_items.data(), c.d_items.data(), d.d_items.data(), e.d_items.data()),
    result.data(),
    num_items,
    sum_five{},
    stream);

  // compute reference and verify
  auto reference_h = c2h::make_host_buffer<double>(stream, num_items, cuda::no_init);
  const auto zip =
    thrust::zip_iterator{a.h_items.begin(), b.h_items.begin(), c.h_items.begin(), d.h_items.begin(), e.h_items.begin()};
  std::transform(zip, zip + num_items, reference_h.begin(), thrust::zip_function{sum_five{}});
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference_h));
}

struct sum_two_traceable
{
  __host__ __device__ auto operator()(int a, int b) const -> int
  {
    return a + b;
  }
};

// specializing zip_function for sum_two_traceable and making its call operator return a wrong result means the
// tests below can only pass if DeviceTransform actually unwraps the zip_iterator/zip_function
_CCCL_BEGIN_NAMESPACE_CUDA
template <>
class zip_function<sum_two_traceable>
{
  sum_two_traceable fun;

public:
  __host__ __device__ zip_function(sum_two_traceable fun)
      : fun(fun)
  {}

  __host__ __device__ sum_two_traceable& __fun()
  {
    return fun;
  }

  template <typename Tuple>
  __host__ __device__ int operator()(Tuple&&) const
  {
    return -1; // wrong on purpose; only reached if not unwrapped
  }
};
_CCCL_END_NAMESPACE_CUDA

THRUST_NAMESPACE_BEGIN
template <>
class zip_function<sum_two_traceable>
{
  mutable sum_two_traceable fun;

public:
  __host__ __device__ zip_function(sum_two_traceable fun)
      : fun(fun)
  {}

  __host__ __device__ sum_two_traceable& underlying_function() const
  {
    return fun;
  }

  template <typename Tuple>
  __host__ __device__ int operator()(Tuple&&) const
  {
    return -1; // wrong on purpose; only reached if not unwrapped
  }
};
THRUST_NAMESPACE_END

struct sum_diff_two_traceable
{
  __host__ __device__ auto operator()(int a, int b) const -> cuda::std::tuple<int, int>
  {
    return {a + b, a - b};
  }
};

// specializing zip_function for sum_diff_two_traceable and making its call operator return a wrong result means the
// tests below can only pass if DeviceTransform actually unwraps the zip_iterator/zip_function. These also guard
// against the __transform_internal overload ambiguity between a single zipped input and multiple outputs (#11255).
_CCCL_BEGIN_NAMESPACE_CUDA
template <>
class zip_function<sum_diff_two_traceable>
{
  sum_diff_two_traceable fun;

public:
  __host__ __device__ zip_function(sum_diff_two_traceable fun)
      : fun(fun)
  {}

  __host__ __device__ sum_diff_two_traceable& __fun()
  {
    return fun;
  }

  template <typename Tuple>
  __host__ __device__ cuda::std::tuple<int, int> operator()(Tuple&&) const
  {
    return {-1, -1}; // wrong on purpose; only reached if not unwrapped
  }
};
_CCCL_END_NAMESPACE_CUDA

THRUST_NAMESPACE_BEGIN
template <>
class zip_function<sum_diff_two_traceable>
{
  mutable sum_diff_two_traceable fun;

public:
  __host__ __device__ zip_function(sum_diff_two_traceable fun)
      : fun(fun)
  {}

  __host__ __device__ sum_diff_two_traceable& underlying_function() const
  {
    return fun;
  }

  template <typename Tuple>
  __host__ __device__ ::cuda::std::tuple<int, int> operator()(Tuple&&) const
  {
    return {-1, -1}; // wrong on purpose; only reached if not unwrapped
  }
};
THRUST_NAMESPACE_END

CUB_TEST("DeviceTransform::Transform unpacks cuda::zip_iterator", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr int num_items = 1337;
  const auto a            = c2h::make_device_buffer<int>(stream, num_items, 3);
  const auto b            = c2h::make_device_buffer<int>(stream, num_items, 1);
  const auto zip          = cuda::make_zip_iterator(a.data(), b.data());

  auto result = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);
  transform_many(cuda::std::make_tuple(zip),
                 result.data(),
                 num_items,
                 cuda::zip_function<sum_two_traceable>{sum_two_traceable{}},
                 stream);

  const auto reference = c2h::make_host_buffer<int>(stream, num_items, 3 + 1);
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference));

  // also unpacks when transforming into multiple outputs
  auto sum  = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);
  auto diff = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);
  transform_many(cuda::std::make_tuple(zip),
                 cuda::std::make_tuple(sum.data(), diff.data()),
                 num_items,
                 cuda::zip_function<sum_diff_two_traceable>{sum_diff_two_traceable{}},
                 stream);

  const auto reference_sum  = c2h::make_host_buffer<int>(stream, num_items, 3 + 1);
  const auto reference_diff = c2h::make_host_buffer<int>(stream, num_items, 3 - 1);
  REQUIRE_THAT_QUIET(sum, c2h::Equals(stream, reference_sum));
  REQUIRE_THAT_QUIET(diff, c2h::Equals(stream, reference_diff));
}

CUB_TEST("DeviceTransform::Transform unpacks thrust::zip_iterator", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr int num_items = 1337;
  const auto a            = c2h::make_device_buffer<int>(stream, num_items, 3);
  const auto b            = c2h::make_device_buffer<int>(stream, num_items, 1);
  const auto zip          = thrust::make_zip_iterator(a.data(), b.data());

  auto result = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);
  transform_many(cuda::std::make_tuple(zip),
                 result.data(),
                 num_items,
                 thrust::zip_function<sum_two_traceable>{sum_two_traceable{}},
                 stream);

  const auto reference = c2h::make_host_buffer<int>(stream, num_items, 3 + 1);
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference));

  // also unpacks when transforming into multiple outputs
  auto sum  = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);
  auto diff = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);
  transform_many(cuda::std::make_tuple(zip),
                 cuda::std::make_tuple(sum.data(), diff.data()),
                 num_items,
                 thrust::zip_function<sum_diff_two_traceable>{sum_diff_two_traceable{}},
                 stream);

  const auto reference_sum  = c2h::make_host_buffer<int>(stream, num_items, 3 + 1);
  const auto reference_diff = c2h::make_host_buffer<int>(stream, num_items, 3 - 1);
  REQUIRE_THAT_QUIET(sum, c2h::Equals(stream, reference_sum));
  REQUIRE_THAT_QUIET(diff, c2h::Equals(stream, reference_diff));
}

struct give_me_five
{
  __device__ auto operator()() const -> int
  {
    return 5;
  }
};

CUB_TEST("DeviceTransform::Generate", "[device][transform]", CUB_SMALL)
{
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  c2h::device_vector<int> result(num_items, thrust::no_init);
  generate(result.begin(), num_items, give_me_five{});

  // compute reference and verify
  const c2h::device_vector<int> reference(num_items, 5);
  REQUIRE(reference == result);
}

CUB_TEST("DeviceTransform::Fill", "[device][transform]", CUB_SMALL)
{
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  c2h::device_vector<int> result(num_items, thrust::no_init);
  fill(result.begin(), num_items, 5);

  // compute reference and verify
  const c2h::device_vector<int> reference(num_items, 5);
  REQUIRE(reference == result);
}

CUB_TEST("DeviceTransform::Transform fancy input iterator types", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type          = int;
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const cuda::counting_iterator<type> a{0};
  const cuda::counting_iterator<type> b{10};

  auto result = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  transform_many(cuda::std::make_tuple(a, b), result.data(), num_items, cuda::std::plus<type>{}, stream);

  // compute reference and verify
  auto reference_h = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::transform(a, a + num_items, b, reference_h.begin(), std::plus<type>{});
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference_h));
}

CUB_TEST("DeviceTransform::Transform fancy output iterator type", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type          = int;
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const auto a        = c2h::make_device_buffer<type>(stream, num_items, 13);
  const auto b        = c2h::make_device_buffer<type>(stream, num_items, 35);
  auto result         = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  using thrust::placeholders::_1;
  const auto out = cuda::transform_output_iterator(result.data(), _1 + 4);
  transform_many(cuda::std::make_tuple(a.data(), b.data()), out, num_items, cuda::std::plus<type>{}, stream);
  const auto reference = c2h::make_host_buffer<type>(stream, num_items, (13 + 35) + 4);
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference));
}

CUB_TEST("DeviceTransform::Transform fancy output iterator type with void value type", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type          = int;
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const auto a        = c2h::make_device_buffer<type>(stream, num_items, 1);
  const auto b        = c2h::make_device_buffer<type>(stream, num_items, 2);
  auto result         = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);

  using it_t = cub::detail::CacheModifiedOutputIterator<cub::CacheStoreModifier::STORE_DEFAULT, int>;
  static_assert(cuda::std::is_void_v<it_t::value_type>);
  const auto out = it_t{result.data()};
  transform_many(cuda::std::make_tuple(a.data(), b.data()), out, num_items, cuda::std::plus<type>{}, stream);
  const auto reference = c2h::make_host_buffer<type>(stream, num_items, 3);
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference));
}

struct plus_mul_neg
{
  template <typename T>
  __host__ __device__ auto operator()(T a, T b) const
  {
    return cuda::std::tuple{a + b, a * b, -a};
  }
};

CUB_TEST("DeviceTransform::Transform mixed iterator types 2 -> 3", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type          = unsigned; // overflow is defined
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const cuda::counting_iterator<type> a{0};
  const auto b = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items);

  auto result_a = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto result_b = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto result_c = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  transform_many(
    cuda::std::make_tuple(a, b.d_items.data()),
    cuda::std::make_tuple(
      result_a.data(), result_b.data(), thrust::make_transform_output_iterator(result_c.data(), cuda::std::negate{})),
    num_items,
    plus_mul_neg{},
    stream);

  // compute reference and verify
  auto reference_a_h = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::transform(a, a + num_items, b.h_items.begin(), reference_a_h.begin(), cuda::std::plus<type>{});
  auto reference_b_h = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::transform(a, a + num_items, b.h_items.begin(), reference_b_h.begin(), cuda::std::multiplies<type>{});
  CHECK_THAT_QUIET(result_a, c2h::Equals(stream, reference_a_h));
  CHECK_THAT_QUIET(result_b, c2h::Equals(stream, reference_b_h));
  CHECK(thrust::equal(c2h::device_policy.on(stream.get()), result_c.data(), result_c.data() + num_items, a));
}

struct plus_needs_stable_address
{
  const int* a;
  const int* b;

  __host__ __device__ int operator()(const int& v) const
  {
    const auto i = &v - a;
    return v + b[i];
  }
};

CUB_TEST("DeviceTransform::Transform address stability", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using type          = int;
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const auto a        = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items);
  const auto b        = c2h::gen_buffers<type>(stream, C2H_SEED(1), num_items);

  auto result = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  transform_many_stable(
    cuda::std::make_tuple(a.d_items.data()),
    result.data(),
    num_items,
    plus_needs_stable_address{a.d_items.data(), b.d_items.data()},
    stream);

  // compute reference and verify
  auto reference_h = c2h::make_host_buffer<type>(stream, num_items, cuda::no_init);
  std::transform(a.h_items.begin(), a.h_items.end(), b.h_items.begin(), reference_h.begin(), std::plus<type>{});
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference_h));
}

// Non-trivially-copyable/relocatable type which cannot be copied using std::memcpy or cudaMemcpy
struct non_trivial
{
  int data;

  non_trivial() = default;

  __host__ __device__ explicit non_trivial(int data)
      : data(data)
  {}

  // NOLINTNEXTLINE(modernize-use-equals-default)
  __host__ __device__ non_trivial(const non_trivial& nt)
      : data(nt.data)
  {}

  // NOLINTNEXTLINE(modernize-use-equals-default)
  __host__ __device__ auto operator=(const non_trivial& nt) -> non_trivial&
  {
    data = nt.data;
    return *this;
  }

  __host__ __device__ auto operator-() const -> non_trivial
  {
    return non_trivial{-data};
  }
};
static_assert(!cuda::std::is_trivially_copyable_v<non_trivial>); // as required by the standard
static_assert(!::cuda::is_trivially_copyable_v<non_trivial>); // CUB uses this check internally
static_assert(cuda::std::is_trivially_destructible_v<non_trivial>);

struct construct_non_trivial
{
  non_trivial* input;
  non_trivial* result;

  __device__ void operator()(int index) const
  {
    ::new (static_cast<void*>(input + index)) non_trivial{42};
    ::new (static_cast<void*>(result + index)) non_trivial{0};
  }
};

struct is_negated_non_trivial
{
  __host__ __device__ bool operator()(const non_trivial& value) const
  {
    return value.data == -42;
  }
};

CUB_TEST("DeviceTransform::Transform not trivially relocatable", "[device][transform]", CUB_SMALL)
{
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  const auto stream   = c2h::make_current_device_stream();
  // cuda::buffer owns the bytes, and the kernel starts the objects' lifetimes on the device.
  const auto storage_size = num_items * sizeof(non_trivial);
  auto input_storage      = c2h::make_device_buffer<cuda::std::byte>(stream, storage_size, cuda::no_init);
  auto result_storage     = c2h::make_device_buffer<cuda::std::byte>(stream, storage_size, cuda::no_init);
  const auto input        = aligned_items<non_trivial>(input_storage, num_items);
  const auto result       = aligned_items<non_trivial>(result_storage, num_items);
  REQUIRE(cudaSuccess == cub::DeviceFor::Bulk(num_items, construct_non_trivial{input.data(), result.data()}, stream));
  transform_many(cuda::std::make_tuple(input.data()), result.data(), num_items, cuda::std::negate<>{}, stream);

  REQUIRE(thrust::all_of(
    c2h::device_policy.on(stream.get()), result.data(), result.data() + num_items, is_negated_non_trivial{}));
}

// The vectorized kernel loads the elements in memory of an unwrappable input, so it must not be selected when those
// cannot be copied or loaded in vectors, regardless of the value type of the iterator.
struct record3
{
  unsigned char bytes[3];
};

struct sum_record3_op
{
  __host__ __device__ auto operator()(const record3& r) const -> int
  {
    return r.bytes[0] + r.bytes[1] + r.bytes[2];
  }
};

struct non_trivial_data_op
{
  __host__ __device__ auto operator()(const non_trivial& nt) const -> int
  {
    return nt.data;
  }
};

template <typename It>
constexpr bool selects_vectorized(int cc_major, int cc_minor)
{
  using selector = cub::detail::transform::policy_selector_from_types<false, true, cuda::std::tuple<It>, int*>;
  return selector{}(cuda::compute_capability{cc_major, cc_minor}).algorithm == cub::TransformAlgorithm::vectorized;
}

using record3_it     = cuda::transform_iterator<sum_record3_op, const record3*>;
using non_trivial_it = cuda::transform_iterator<non_trivial_data_op, const non_trivial*>;
static_assert(!selects_vectorized<record3_it>(7, 5) && !selects_vectorized<non_trivial_it>(7, 5));
static_assert(!selects_vectorized<record3_it>(8, 0) && !selects_vectorized<non_trivial_it>(8, 0));
static_assert(!selects_vectorized<record3_it>(9, 0) && !selects_vectorized<non_trivial_it>(9, 0));
static_assert(!selects_vectorized<record3_it>(10, 0) && !selects_vectorized<non_trivial_it>(10, 0));

CUB_TEST("DeviceTransform::Transform with transform_iterator over elements that cannot be loaded in vectors",
         "[device][transform]",
         CUB_SMALL)
{
  const int num_items = GENERATE(100, 100'000); // try to hit the small and full tile code paths
  c2h::device_vector<int> result(num_items, thrust::no_init);

  SECTION("size is not a power of two")
  {
    c2h::device_vector<record3> input(num_items, record3{{1, 2, 3}});
    transform_many(cuda::std::make_tuple(cuda::make_transform_iterator(
                     static_cast<const record3*>(thrust::raw_pointer_cast(input.data())), sum_record3_op{})),
                   result.begin(),
                   num_items,
                   cuda::std::identity{});
    REQUIRE((c2h::device_vector<int>(num_items, 6) == result));
  }

  SECTION("not trivially relocatable")
  {
    c2h::device_vector<non_trivial> input(num_items, non_trivial{42});
    transform_many(cuda::std::make_tuple(cuda::make_transform_iterator(
                     static_cast<const non_trivial*>(thrust::raw_pointer_cast(input.data())), non_trivial_data_op{})),
                   result.begin(),
                   num_items,
                   cuda::std::identity{});
    REQUIRE((c2h::device_vector<int>(num_items, 42) == result));
  }
}

CUB_TEST("DeviceTransform::Transform buffer start alignment",
         "[device][transform]",
         CUB_SMALL,
         c2h::type_list<std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t>)
{
  const auto stream = c2h::make_current_device_stream();

  using type          = c2h::get<0, TestType>;
  const int num_items = GENERATE(
    10, // try to hit sub-size-alignment, small and full tile code paths
    130,
    100'000,
    (128 * 22) /* blackwell u8 tilesize */ + 2,
    (128 * 11) /* blackwell u16 tilesize */ + 2,
    (128 * 6) /* blackwell u32 tilesize */ + 2,
    (128 * 3) /* blackwell u64 tilesize */ + 2);

  // we should hit byte offsets up until 64 (128 is the highest bulk_copy_alignment)
  const int offset_a = GENERATE(1, 2, 4, 8, 15, 16, 32, 64, 127);
  const int offset_b = GENERATE(1, 2, 4, 8, 15, 16, 32, 64, 127);
  if (num_items <= offset_a || num_items <= offset_b || offset_a * sizeof(type) > 64 || offset_b * sizeof(type) > 64)
  {
    return;
  }
  const int offset_r = offset_a;
  CAPTURE(c2h::type_name<type>(), num_items, offset_a, offset_b);

  auto a = c2h::make_device_buffer<type>(stream, num_items + offset_a, cuda::no_init);
  auto b = c2h::make_device_buffer<type>(stream, num_items + offset_b, cuda::no_init);
  thrust::sequence(c2h::device_policy.on(stream.get()), a.data(), a.data() + a.size());
  thrust::sequence(c2h::device_policy.on(stream.get()), b.data(), b.data() + b.size(), num_items + offset_a);
  auto result = c2h::make_device_buffer<type>(stream, num_items + offset_r, type{});
  transform_many(cuda::std::make_tuple(a.data() + offset_a, b.data() + offset_b),
                 result.data() + offset_r,
                 num_items,
                 cuda::std::plus{},
                 stream);

  auto reference     = c2h::make_host_buffer<type>(stream, num_items + offset_r, type{});
  const auto indices = cuda::counting_iterator(0);
  std::transform(indices, indices + num_items, reference.begin() + offset_r, [=](int i) {
    const auto ref_value = ((i + offset_a) * 2) + offset_b + num_items;
    return static_cast<type>(ref_value);
  });
  REQUIRE_THAT_QUIET(result, c2h::Equals(stream, reference));
}

namespace Catch
{
template <typename T>
struct StringMaker<cuda::device::__aligned_ptr<T>>
{
  static auto convert(cuda::device::__aligned_ptr<T> abp) -> std::string
  {
    std::stringstream ss;
    ss << "{ptr: " << static_cast<const void*>(abp.__ptr_) << ", head_padding: " << abp.__head_padding_ << "}";
    return ss.str();
  }
};
} // namespace Catch

// TODO(bgruber): rewrite this example using int3
CUB_TEST("DeviceTransform::Transform aligned_ptr", "[device][transform]", CUB_SMALL)
{
  alignas(128) int arr[256];
  using namespace cub::detail::transform;
  CHECK(cuda::device::__make_aligned_ptr(&arr[0], 128)
        == cuda::device::__aligned_ptr<int>{reinterpret_cast<char*>(&arr[0]), 0});
  CHECK(cuda::device::__make_aligned_ptr(&arr[1], 128)
        == cuda::device::__aligned_ptr<int>{reinterpret_cast<char*>(&arr[0]), 4});
  CHECK(cuda::device::__make_aligned_ptr(&arr[5], 128)
        == cuda::device::__aligned_ptr<int>{reinterpret_cast<char*>(&arr[0]), 20});
  CHECK(cuda::device::__make_aligned_ptr(&arr[31], 128)
        == cuda::device::__aligned_ptr<int>{reinterpret_cast<char*>(&arr[0]), 124});
  CHECK(cuda::device::__make_aligned_ptr(&arr[32], 128)
        == cuda::device::__aligned_ptr<int>{reinterpret_cast<char*>(&arr[32]), 0});
  CHECK(cuda::device::__make_aligned_ptr(&arr[33], 128)
        == cuda::device::__aligned_ptr<int>{reinterpret_cast<char*>(&arr[32]), 4});
  CHECK(cuda::device::__make_aligned_ptr(&arr[127], 128)
        == cuda::device::__aligned_ptr<int>{reinterpret_cast<char*>(&arr[96]), 124});
  CHECK(cuda::device::__make_aligned_ptr(&arr[128], 128)
        == cuda::device::__aligned_ptr<int>{reinterpret_cast<char*>(&arr[128]), 0});
  CHECK(cuda::device::__make_aligned_ptr(&arr[129], 128)
        == cuda::device::__aligned_ptr<int>{reinterpret_cast<char*>(&arr[128]), 4});
}

CUB_TEST("DeviceTransform::Transform aligned_ptr", "[device][transform]", CUB_SMALL)
{
  using It         = thrust::device_vector<int>::reverse_iterator;
  using kernel_arg = cub::detail::transform::kernel_arg<It>;

  STATIC_REQUIRE(cuda::std::is_constructible_v<kernel_arg>);
  STATIC_REQUIRE(cuda::std::is_copy_constructible_v<kernel_arg>);
}

// See discussion on: https://github.com/NVIDIA/cccl/pull/4815
CUB_TEST("DeviceTransform::Transform vectorized output bug", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using thrust::placeholders::_1;

  const int num_items = std::numeric_limits<std::uint16_t>::max() - 1;
  auto input          = c2h::make_device_buffer<std::uint16_t>(stream, num_items, cuda::no_init);
  auto output         = c2h::make_device_buffer<std::uint16_t>(stream, num_items, cuda::no_init);
  thrust::sequence(c2h::device_policy.on(stream.get()), input.data(), input.data() + input.size());

  const auto out_it = cuda::transform_output_iterator(output.data(), _1);
  transform_many(input.data(), out_it, num_items, _1 + 1, stream);

  auto reference = c2h::make_host_buffer<std::uint16_t>(stream, num_items, cuda::no_init);
  std::iota(reference.begin(), reference.end(), std::uint16_t{1});
  CHECK_THAT_QUIET(output, c2h::Equals(stream, reference));
}

// See discussion on: https://github.com/NVIDIA/cccl/pull/4815
struct A
{
  int value;
};

struct B
{
  int value;
};

struct C
{
  int value;

  __host__ __device__ friend auto operator==(C a, C b) -> bool
  {
    return a.value == b.value;
  }

  friend auto operator<<(std::ostream& os, C c) -> std::ostream&
  {
    return os << "C{" << c.value << "}";
  }
};

struct AtoB
{
  __host__ __device__ B operator()(A a) const
  {
    return B{a.value + 1};
  }
};

struct BtoC
{
  __host__ __device__ C operator()(B b) const
  {
    return C{-b.value};
  }
};

CUB_TEST("DeviceTransform::Transform function/output_iter return type not convertible", "[device][transform]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_items = 10'000;
  const auto input    = c2h::make_device_buffer<A>(stream, num_items, A{42});
  auto output         = c2h::make_device_buffer<C>(stream, num_items, cuda::no_init);

  const auto out_it = cuda::transform_output_iterator(output.data(), BtoC{});
  transform_many(input.data(), out_it, num_items, AtoB{}, stream);

  const auto reference = c2h::make_host_buffer<C>(stream, num_items, C{-43});
  CHECK_THAT_QUIET(output, c2h::Equals(stream, reference));
}

__global__ void unrelated_kernel()
{
  __shared__ int ssmem; // 4 bytes
  extern __shared__ int dsmem[]; // aligned to 16 by default, so 12 bytes padding needed
  asm("" : "+r"(ssmem));
  asm("" : "+r"(dsmem[0]));
}

CUB_TEST("DeviceTransform::Transform does not effect unrelated kernel's static SMEM consumption",
         "[device][transform]",
         CUB_SMALL)
{
  cudaFuncAttributes attrs;
  REQUIRE(cudaFuncGetAttributes(&attrs, unrelated_kernel) == cudaSuccess);
  REQUIRE(attrs.sharedSizeBytes == 4 + 12);
}

#if TEST_LAUNCH == 0

template <int ThreadsPerBlock, int ItemsPerPthread, typename T>
__global__ void fill_pdl_kernel(T* data, size_t n, T value)
{
  // we trigger the next kernel's launch very soon and wait a bit for it to spin up before starting to write. this way
  // we try to expose the next kernel reading uninitialized data, if it contains a bug.
  _CCCL_PDL_GRID_DEPENDENCY_SYNC();
  _CCCL_PDL_TRIGGER_NEXT_LAUNCH();
  NV_IF_TARGET(NV_PROVIDES_SM_70, __nanosleep(100'000);); // must be enough to cover the next kernel's launch overhead

  const int tile_size = ItemsPerPthread * ThreadsPerBlock;
  const size_t offset = size_t{blockIdx.x} * tile_size;

  data += offset;
  n -= offset;

  for (int j = 0; j < ItemsPerPthread; j++)
  {
    const int i = threadIdx.x + (j * ThreadsPerBlock);
    if (i < n)
    {
      data[i] = value;
    }
  }
}

template <typename T>
void fill_pdl(cuda::stream_ref stream, T* data, size_t n, T value)
{
  constexpr auto threads_per_block = 256;
  constexpr auto items_per_thread  = 4;
  const auto blocks                = static_cast<unsigned>(::cuda::ceil_div(n, threads_per_block * items_per_thread));

  THRUST_NS_QUALIFIER::cuda_cub::detail::triple_chevron(
    blocks, threads_per_block, /* smem */ 0, stream.get(), /* pdl */ true)
    .doit(fill_pdl_kernel<threads_per_block, items_per_thread, T>, data, n, value);
}

CUB_TEST("DeviceTransform::Transform PDL overlap check", "[device][transform]", CUB_SMALL)
{
  using type = int;
  // need a warmup run to lazy load kernels and perform some setup, then a problem size that occupies 1/2 of all SMs
  const int num_items = GENERATE(1, 50 * 128);

  const auto stream = c2h::make_current_device_stream();
  auto data         = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  auto flags        = c2h::make_device_buffer<bool>(stream, num_items, cuda::no_init);
  auto result       = c2h::make_device_buffer<type>(stream, 1, cuda::no_init);

  using thrust::placeholders::_1;

  // completely async work of filling, 2x transforming and 1x reduction. we also avoid using the launch wrapper, since
  // it would synchronize
  fill_pdl(stream, data.data(), num_items, 42);
  REQUIRE(cudaSuccess
          == cub::DeviceTransform::Transform(
            cuda::std::make_tuple(data.data()), data.data(), num_items, cuda::std::negate{}, stream));
  REQUIRE(
    cudaSuccess
    == cub::DeviceTransform::Transform(cuda::std::make_tuple(data.data()), flags.data(), num_items, _1 == -42, stream));
  thrust::reduce_into(
    c2h::nosync_device_policy.on(stream.get()),
    flags.data(),
    flags.data() + num_items,
    result.data(),
    true,
    cuda::std::logical_and{});
  REQUIRE(c2h::read_single(stream, result) == 1);
}
#endif

// nvcc from CUDA 12.0 requires typename for the nested type of aligned_unwrapped_ptr, even outside of a template
template <typename AlignedPtr>
using aligned_ptr_value_t = typename AlignedPtr::value_type;

CUB_TEST("aligned_unwrapped_ptr", "[device][transform]", CUB_SMALL)
{
  using namespace cub::detail::transform;

  using thrust::placeholders::_1;

  // the elements in memory (short) are narrower than the iterator's value type (int)
  alignas(128) short arr[256];
  alignas(128) short staged[256];
  for (int i = 0; i < 256; ++i)
  {
    staged[i] = static_cast<short>(i);
  }

  // contiguous iterators only store the aligned pointer
  STATIC_REQUIRE(sizeof(aligned_unwrapped_ptr<const int*>) == sizeof(cuda::device::__aligned_ptr<int>));
  STATIC_REQUIRE(cuda::std::is_same_v<aligned_ptr_value_t<aligned_unwrapped_ptr<const int*>>, int>);

  // for iterators that can be unwrapped, the aligned pointer describes the memory of the underlying pointer
  auto plus_one = _1 + 1; // promotes short -> int
  auto it       = cuda::transform_iterator{&arr[5], plus_one};
  using ptr_t   = aligned_unwrapped_ptr<decltype(it)>;
  auto aligned  = ptr_t{it, 128};
  STATIC_REQUIRE(cuda::std::is_same_v<aligned_ptr_value_t<ptr_t>, short>);
  STATIC_REQUIRE(cuda::std::is_same_v<cuda::std::iter_value_t<decltype(it)>, int>);
  CHECK(aligned.__ptr_ == reinterpret_cast<char*>(&arr[0]));
  CHECK(aligned.__head_padding_ == 10);
  CHECK(aligned.data() == &arr[5]);

  // the original iterator, rebuilt over staged elements, applies the transformation and widens to int
  auto rebound = aligned.original;
  cuda::__rebind_iterator_adaptor(rebound, &staged[3]);
  STATIC_REQUIRE(cuda::std::is_same_v<cuda::std::iter_value_t<decltype(rebound)>, int>);
  CHECK(rebound[0] == 4);
  CHECK(rebound[1] == 5);
  CHECK(rebound[10] == 14);

  // a transform_iterator over thrust iterators unwraps too
  using thrust_it =
    cuda::transform_iterator<decltype(plus_one), thrust::detail::normal_iterator<thrust::device_ptr<short>>>;
  STATIC_REQUIRE(cuda::std::is_same_v<aligned_ptr_value_t<aligned_unwrapped_ptr<thrust_it>>, short>);
}

#if TEST_LAUNCH == 0
// checks that the default policy selects (or does not select) the bulk copy kernel, from sm_90 on
template <bool ExpectBulkCopy>
struct check_bulk_copy_policy
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc, cub::TransformPolicy policy) const
    -> cub::TransformPolicy
  {
    if (cc >= cuda::compute_capability{9, 0})
    {
      _CCCL_VERIFY((policy.algorithm == cub::TransformAlgorithm::ublkcp) == ExpectBulkCopy,
                   "unexpected algorithm selected");
    }
    return policy;
  }
};

CUB_TEST("DeviceTransform::Transform selects the bulk copy kernel for unwrappable iterators",
         "[device][transform]",
         CUB_SMALL)
{
  using thrust::placeholders::_1;

  const int num_items = 1000;
  c2h::device_vector<short> input(num_items);
  thrust::sequence(input.begin(), input.end());
  c2h::device_vector<int> result(num_items, thrust::no_init);

  // a transform_iterator over a pointer can be bulk copied
  auto env = cuda::execution::tune(check_bulk_copy_policy<true>{});
  REQUIRE(
    cudaSuccess
    == cub::DeviceTransform::Transform(
      // nvcc from CUDA 12.0 with MSVC fails to deduce the template arguments of cuda::transform_iterator here
      cuda::std::make_tuple(cuda::make_transform_iterator(thrust::raw_pointer_cast(input.data()), _1 + 1),
                            thrust::raw_pointer_cast(input.data())),
      result.begin(),
      num_items,
      cuda::std::plus<>{},
      env));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  c2h::host_vector<int> expected(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    expected[i] = (2 * i) + 1;
  }
  c2h::host_vector<int> result_h = result;
  REQUIRE(result_h == expected);

  // an iterator that cannot be unwrapped to a pointer cannot be bulk copied
  auto no_bulk_copy_env = cuda::execution::tune(check_bulk_copy_policy<false>{});
  REQUIRE(cudaSuccess
          == cub::DeviceTransform::Transform(
            cuda::std::make_tuple(cuda::counting_iterator<int>{0}, thrust::raw_pointer_cast(input.data())),
            result.begin(),
            num_items,
            cuda::std::plus<>{},
            no_bulk_copy_env));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  for (int i = 0; i < num_items; ++i)
  {
    expected[i] = 2 * i;
  }
  result_h = result;
  REQUIRE(result_h == expected);
}
#endif // TEST_LAUNCH == 0

#if TEST_LAUNCH == 0
struct force_prefetch_policy
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::TransformPolicy policy) const
    -> cub::TransformPolicy
  {
    policy.algorithm = cub::TransformAlgorithm::prefetch;
    return policy;
  }
};

struct plus_1000
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(int value) const -> int
  {
    return value + 1000;
  }
};

// the prefetch kernel cannot prefetch volatile memory, but must still compile
CUB_TEST("DeviceTransform::Transform prefetch kernel with transform_iterator over a pointer to volatile",
         "[device][transform]",
         CUB_SMALL)
{
  const int num_items = 10'000;
  c2h::device_vector<int> input(num_items, thrust::no_init);
  thrust::sequence(input.begin(), input.end());
  c2h::device_vector<int> result(num_items, thrust::no_init);

  volatile int* input_ptr = thrust::raw_pointer_cast(input.data());
  auto env                = cuda::execution::tune(force_prefetch_policy{});
  REQUIRE(
    cudaSuccess
    == cub::DeviceTransform::Transform(
      cuda::make_transform_iterator(input_ptr, plus_1000{}), result.begin(), num_items, cuda::std::identity{}, env));

  c2h::device_vector<int> expected(num_items, thrust::no_init);
  thrust::sequence(expected.begin(), expected.end(), 1000);
  REQUIRE(expected == result);
}
#endif // TEST_LAUNCH == 0

CUB_TEST("DeviceTransform::Transform with transform_iterator inputs", "[device][transform]", CUB_SMALL)
{
  using thrust::placeholders::_1;

  // the elements in memory (int8_t, int16_t) are smaller than the iterators' value type (int)
  const int num_items = GENERATE(1, 15, 1000, 123457);
  const int offset_a  = GENERATE(0, 1, 3); // misalign the inputs
  const int offset_b  = GENERATE(0, 2);

  c2h::device_vector<std::int8_t> a(num_items + offset_a, thrust::no_init);
  c2h::device_vector<std::int16_t> b(num_items + offset_b, thrust::no_init);
  c2h::gen(C2H_SEED(1), a);
  c2h::gen(C2H_SEED(1), b);

  c2h::host_vector<std::int8_t> a_h  = a;
  c2h::host_vector<std::int16_t> b_h = b;
  c2h::host_vector<int> expected_result(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    expected_result[i] = (a_h[i + offset_a] + 1000) + (b_h[i + offset_b] * 3);
  }

  c2h::device_vector<int> result(num_items, thrust::no_init);
  transform_many(cuda::std::make_tuple(cuda::transform_iterator{a.begin() + offset_a, _1 + 1000},
                                       cuda::transform_iterator{b.begin() + offset_b, _1 * 3}),
                 result.begin(),
                 num_items,
                 cuda::std::plus<int>{});

  REQUIRE(expected_result == result);
}

// a single input that produces a tuple must not be flattened into the operands of the transformation
struct make_pair_op
{
  __host__ __device__ cuda::std::tuple<int, int> operator()(int x) const
  {
    return {x, x + 1};
  }
};

struct sum_pair_op
{
  __host__ __device__ int operator()(const cuda::std::tuple<int, int>& t) const
  {
    return cuda::std::get<0>(t) + cuda::std::get<1>(t);
  }
};

CUB_TEST("DeviceTransform::Transform with a single transform_iterator input producing a tuple",
         "[device][transform]",
         CUB_SMALL)
{
  const int num_items = GENERATE(1, 15, 1000, 123457);
  c2h::device_vector<int> input(num_items, thrust::no_init);
  thrust::sequence(input.begin(), input.end());
  c2h::device_vector<int> result(num_items, thrust::no_init);
  transform_many(
    cuda::std::make_tuple(cuda::transform_iterator{thrust::raw_pointer_cast(input.data()), make_pair_op{}}),
    result.begin(),
    num_items,
    sum_pair_op{});
  c2h::host_vector<int> expected(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    expected[i] = (2 * i) + 1;
  }
  REQUIRE(expected == result);
}

// the iterator can produce elements that cannot be copied, only moved
struct move_only3
{
  char bytes[3];
  move_only3()                        = default;
  move_only3(move_only3&&)            = default;
  move_only3& operator=(move_only3&&) = default;
};

struct table_lookup_op
{
  const char* table;
  __host__ __device__ move_only3 operator()(int i) const
  {
    move_only3 r{};
    for (int b = 0; b < 3; ++b)
    {
      r.bytes[b] = table[(3 * i) + b];
    }
    return r;
  }
};

struct read_move_only_op
{
  __host__ __device__ int operator()(const move_only3& r) const
  {
    return int{r.bytes[0]};
  }
};

CUB_TEST("DeviceTransform::Transform with transform_iterator inputs producing move-only values",
         "[device][transform]",
         CUB_SMALL)
{
  constexpr int table_size = 16;
  const int num_items      = GENERATE(1, 15, 1000, 123457);

  c2h::host_vector<char> table_h(3 * table_size);
  for (int i = 0; i < 3 * table_size; ++i)
  {
    table_h[i] = static_cast<char>(i);
  }
  c2h::device_vector<char> table = table_h;

  c2h::host_vector<int> indices_h(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    indices_h[i] = i % table_size;
  }
  c2h::device_vector<int> indices = indices_h;

  c2h::device_vector<int> result(num_items, thrust::no_init);
  transform_many(cuda::std::make_tuple(cuda::transform_iterator{
                   thrust::raw_pointer_cast(indices.data()), table_lookup_op{thrust::raw_pointer_cast(table.data())}}),
                 result.begin(),
                 num_items,
                 read_move_only_op{});

  c2h::host_vector<int> expected(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    expected[i] = 3 * (i % table_size);
  }
  REQUIRE(expected == result);
}
