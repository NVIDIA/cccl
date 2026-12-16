#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/system/cuda/pointer.h>

#include <cuda/std/__type_traits/type_list_operations.h>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception> // IWYU pragma: keep
#include <new>

#include <unittest/unittest.h>

#if _CCCL_HAS_NVFP16()
#  include <cuda_fp16.h>
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
#  include <cuda_bf16.h>
#endif // _CCCL_HAS_NVBF16()

template <typename T>
struct my_less
{
  _CCCL_HOST_DEVICE bool operator()(const T& lhs, const T& rhs) const
  {
    return lhs < rhs;
  }
};

#ifdef THRUST_TEST_DEVICE_SIDE
template <typename ExecutionPolicy, typename Iterator, typename Compare>
__global__ void sort_kernel(ExecutionPolicy exec, Iterator first, Iterator last, Compare comp)
{
  thrust::sort(exec, first, last, comp);
}

template <typename T, typename ExecutionPolicy, typename Compare>
void TestComparisonSortDevice(ExecutionPolicy exec, const size_t n, Compare comp)
{
  thrust::host_vector<T> h_data   = unittest::random_integers<T>(n);
  thrust::device_vector<T> d_data = h_data;

  sort_kernel<<<1, 1>>>(exec, d_data.begin(), d_data.end(), comp);
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  thrust::sort(h_data.begin(), h_data.end(), comp);

  REQUIRE(h_data == d_data);
};

template <typename T>
struct TestComparisonSortDeviceSeq
{
  void operator()(const size_t n)
  {
    TestComparisonSortDevice<T>(thrust::seq, n, my_less<T>());
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestComparisonSortDeviceSeq,
                                          unittest::type_list<unittest::int8_t, unittest::int32_t>);

template <typename T>
struct TestComparisonSortDeviceDevice
{
  void operator()(const size_t n)
  {
    TestComparisonSortDevice<T>(thrust::device, n, my_less<T>());
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestComparisonSortDeviceDevice,
                                          unittest::type_list<unittest::int8_t, unittest::int32_t>);

template <typename T, typename ExecutionPolicy>
void TestSortDevice(ExecutionPolicy exec, const size_t n)
{
  TestComparisonSortDevice<T>(exec, n, ::cuda::std::less<T>());
};

template <typename T>
struct TestSortDeviceSeq
{
  void operator()(const size_t n)
  {
    TestSortDevice<T>(thrust::seq, n);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestSortDeviceSeq, unittest::type_list<unittest::int8_t, unittest::int32_t>);

template <typename T>
struct TestSortDeviceDevice
{
  void operator()(const size_t n)
  {
    TestSortDevice<T>(thrust::device, n);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestSortDeviceDevice,
                                          unittest::type_list<unittest::int8_t, unittest::int32_t>);
#endif

TEST_CASE("TestSortCudaStreams", "[sort]")
{
  thrust::device_vector<int> keys{9, 3, 2, 0, 4, 7, 8, 1, 5, 6};

  cudaStream_t s;
  REQUIRE(cudaSuccess == cudaStreamCreate(&s));

  thrust::sort(thrust::cuda::par.on(s), keys.begin(), keys.end());
  REQUIRE(cudaSuccess == cudaStreamSynchronize(s));

  REQUIRE(thrust::is_sorted(keys.begin(), keys.end()));

  REQUIRE(cudaSuccess == cudaStreamDestroy(s));
}

TEST_CASE("TestComparisonSortCudaStreams", "[sort]")
{
  thrust::device_vector<int> keys{9, 3, 2, 0, 4, 7, 8, 1, 5, 6};

  cudaStream_t s;
  REQUIRE(cudaSuccess == cudaStreamCreate(&s));

  thrust::sort(thrust::cuda::par.on(s), keys.begin(), keys.end(), my_less<int>());
  REQUIRE(cudaSuccess == cudaStreamSynchronize(s));

  REQUIRE(thrust::is_sorted(keys.begin(), keys.end(), my_less<int>()));

  REQUIRE(cudaSuccess == cudaStreamDestroy(s));
}

template <typename T>
struct TestRadixSortDispatch
{
  static_assert(cub::__can_use_radix_sort<T*, ::cuda::std::less<T>>);
  static_assert(cub::__can_use_radix_sort<T*, ::cuda::std::greater<T>>);
  static_assert(cub::__can_use_radix_sort<T*, ::cuda::std::less<T>>);
  static_assert(cub::__can_use_radix_sort<T*, ::cuda::std::greater<T>>);

  static_assert(cub::__can_use_radix_sort<T*, ::cuda::std::less<>>);
  static_assert(cub::__can_use_radix_sort<T*, ::cuda::std::greater<>>);
  static_assert(cub::__can_use_radix_sort<T*, ::cuda::std::less<>>);
  static_assert(cub::__can_use_radix_sort<T*, ::cuda::std::greater<>>);

  static_assert(cub::__can_use_radix_sort<const T*, ::cuda::std::less<T>>);
  static_assert(cub::__can_use_radix_sort<const T*, ::cuda::std::greater<T>>);
  static_assert(cub::__can_use_radix_sort<const T*, ::cuda::std::less<T>>);
  static_assert(cub::__can_use_radix_sort<const T*, ::cuda::std::greater<T>>);

  static_assert(cub::__can_use_radix_sort<const T*, ::cuda::std::less<>>);
  static_assert(cub::__can_use_radix_sort<const T*, ::cuda::std::greater<>>);
  static_assert(cub::__can_use_radix_sort<const T*, ::cuda::std::less<>>);
  static_assert(cub::__can_use_radix_sort<const T*, ::cuda::std::greater<>>);

  static_assert(cub::__can_use_radix_sort<T*, const ::cuda::std::less<T>>);
  static_assert(cub::__can_use_radix_sort<T*, const ::cuda::std::greater<T>>);
  static_assert(cub::__can_use_radix_sort<T*, const ::cuda::std::less<T>>);
  static_assert(cub::__can_use_radix_sort<T*, const ::cuda::std::greater<T>>);

  static_assert(cub::__can_use_radix_sort<T*, const ::cuda::std::less<>>);
  static_assert(cub::__can_use_radix_sort<T*, const ::cuda::std::greater<>>);
  static_assert(cub::__can_use_radix_sort<T*, const ::cuda::std::less<>>);
  static_assert(cub::__can_use_radix_sort<T*, const ::cuda::std::greater<>>);

  static_assert(cub::__can_use_radix_sort<cuda::std::reverse_iterator<T*>, ::cuda::std::less<T>>);
  static_assert(cub::__can_use_radix_sort<cuda::std::reverse_iterator<T*>, ::cuda::std::greater<T>>);
  static_assert(cub::__can_use_radix_sort<cuda::std::reverse_iterator<T*>, ::cuda::std::less<T>>);
  static_assert(cub::__can_use_radix_sort<cuda::std::reverse_iterator<T*>, ::cuda::std::greater<T>>);

  static_assert(cub::__can_use_radix_sort<cuda::std::reverse_iterator<T*>, ::cuda::std::less<>>);
  static_assert(cub::__can_use_radix_sort<cuda::std::reverse_iterator<T*>, ::cuda::std::greater<>>);
  static_assert(cub::__can_use_radix_sort<cuda::std::reverse_iterator<T*>, ::cuda::std::less<>>);
  static_assert(cub::__can_use_radix_sort<cuda::std::reverse_iterator<T*>, ::cuda::std::greater<>>);

  void operator()() const {}
};
using test_types_radix_sort = cuda::std::__type_concat<
  IntegralTypes,
  FloatingPointTypes
// nvcc's tile codegen does not support 128-bit integer types
#if _CCCL_HAS_INT128() && !defined(__CUDACC_TILE__)
  ,
  unittest::type_list<__int128_t, __uint128_t>
#endif // _CCCL_HAS_INT128() && !defined(__CUDACC_TILE__)
#if _CCCL_HAS_NVFP16()
  ,
  unittest::type_list<__half>
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
  ,
  unittest::type_list<__nv_bfloat16>
#endif // _CCCL_HAS_NVBF16()
  >;
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestRadixSortDispatch, test_types_radix_sort);

/**
 * Copy of CUB testing utility
 */
template <typename UnsignedIntegralKeyT>
struct index_to_key_value_op
{
  static constexpr std::size_t max_key_value =
    static_cast<std::size_t>(::cuda::std::numeric_limits<UnsignedIntegralKeyT>::max());
  static constexpr std::size_t lowest_key_value =
    static_cast<std::size_t>(::cuda::std::numeric_limits<UnsignedIntegralKeyT>::lowest());
  static_assert(sizeof(UnsignedIntegralKeyT) < sizeof(std::size_t),
                "Calculation of num_distinct_key_values would overflow");
  static constexpr std::size_t num_distinct_key_values = (max_key_value - lowest_key_value + std::size_t{1ULL});

  __device__ __host__ UnsignedIntegralKeyT operator()(std::size_t index)
  {
    return static_cast<UnsignedIntegralKeyT>(index % num_distinct_key_values);
  }
};

/**
 * Copy of CUB testing utility
 */
template <typename UnsignedIntegralKeyT>
class index_to_expected_key_op
{
  static constexpr std::size_t max_key_value =
    static_cast<std::size_t>(::cuda::std::numeric_limits<UnsignedIntegralKeyT>::max());
  static constexpr std::size_t lowest_key_value =
    static_cast<std::size_t>(::cuda::std::numeric_limits<UnsignedIntegralKeyT>::lowest());
  static_assert(sizeof(UnsignedIntegralKeyT) < sizeof(std::size_t),
                "Calculation of num_distinct_key_values would overflow");
  static constexpr std::size_t num_distinct_key_values = (max_key_value - lowest_key_value + std::size_t{1ULL});

  // item_count / num_distinct_key_values
  std::size_t expected_count_per_item;
  // num remainder items: item_count%num_distinct_key_values
  std::size_t num_remainder_items;
  // remainder item_count: expected_count_per_item+1
  std::size_t remainder_item_count;

public:
  index_to_expected_key_op(std::size_t num_total_items)
      : expected_count_per_item(num_total_items / num_distinct_key_values)
      , num_remainder_items(num_total_items % num_distinct_key_values)
      , remainder_item_count(expected_count_per_item + std::size_t{1ULL})
  {}

  __device__ __host__ UnsignedIntegralKeyT operator()(std::size_t index)
  {
    // The first (num_remainder_items * remainder_item_count) are items that appear once more often than the items that
    // follow remainder_items_offset
    const std::size_t remainder_items_offset = num_remainder_items * remainder_item_count;

    UnsignedIntegralKeyT target_item_index =
      (index <= remainder_items_offset)
        ?
        // This is one of the remainder items
        static_cast<UnsignedIntegralKeyT>(index / remainder_item_count)
        :
        // This is an item that appears exactly expected_count_per_item times
        static_cast<UnsignedIntegralKeyT>(
          num_remainder_items + ((index - remainder_items_offset) / expected_count_per_item));
    return target_item_index;
  }
};

void test_sort_with_magnitude(int magnitude)
{
  try
  {
    const std::size_t num_items = 1ull << magnitude;
    thrust::device_vector<std::uint8_t> vec(num_items);
    const auto counting_it   = thrust::make_counting_iterator(std::size_t{0});
    const auto key_value_it  = thrust::make_transform_iterator(counting_it, index_to_key_value_op<std::uint8_t>{});
    const auto rev_sorted_it = cuda::std::make_reverse_iterator(key_value_it + static_cast<std::ptrdiff_t>(num_items));
    thrust::copy(rev_sorted_it, rev_sorted_it + static_cast<std::ptrdiff_t>(num_items), vec.begin());
    thrust::sort(vec.begin(), vec.end());
    const auto expected_result_it = thrust::make_transform_iterator(
      thrust::make_counting_iterator(std::size_t{}), index_to_expected_key_op<std::uint8_t>(num_items));
    const bool ok =
      thrust::equal(expected_result_it, expected_result_it + static_cast<std::ptrdiff_t>(num_items), vec.cbegin());
    REQUIRE(ok);
  }
  catch (std::bad_alloc&)
  {
    return;
  }
}

TEST_CASE("TestSortWithLargeNumberOfItems", "[sort]")
{
  test_sort_with_magnitude(30);
  // These still require 64-bit dispatches when magnitude < 32.
#ifndef THRUST_FORCE_32_BIT_OFFSET_TYPE
  test_sort_with_magnitude(31);
  test_sort_with_magnitude(32);
  test_sort_with_magnitude(33);
  test_sort_with_magnitude(39);
#endif
}

template <typename T>
struct TestSortAscendingKey
{
  void operator()() const
  {
    constexpr int n = 10000;

    thrust::host_vector<T> h_data   = unittest::random_integers<T>(n);
    thrust::device_vector<T> d_data = h_data;

    std::sort(h_data.begin(), h_data.end(), ::cuda::std::less<T>{});
    thrust::sort(d_data.begin(), d_data.end(), ::cuda::std::less<T>{});

    REQUIRE((h_data == d_data));
  }
};

using test_types_ascending_key = cuda::std::__type_concat<
  unittest::type_list<>
// nvcc's tile codegen does not support 128-bit integer types
#if _CCCL_HAS_INT128() && !defined(__CUDACC_TILE__)
  ,
  unittest::type_list<__int128_t, __uint128_t>
#endif // _CCCL_HAS_INT128() && !defined(__CUDACC_TILE__)
// CTK 12.2 offers __host__ __device__ operators for __half and __nv_bfloat16, so we can use std::sort
#if _CCCL_CTK_AT_LEAST(12, 2)
#  if _CCCL_HAS_NVFP16() || !defined(__CUDA_NO_HALF_OPERATORS__) && !defined(__CUDA_NO_HALF_CONVERSIONS__)
  ,
  unittest::type_list<__half>
#  endif
#  if _CCCL_HAS_NVBF16() || !defined(__CUDA_NO_BFLOAT16_OPERATORS__) && !defined(__CUDA_NO_BFLOAT16_CONVERSIONS__)
  ,
  unittest::type_list<__nv_bfloat16>
#  endif
#endif // _CCCL_CTK_AT_LEAST(12, 2)
  >;
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestSortAscendingKey, test_types_ascending_key);

// allocator that records whether the stream still had work pending when memory was returned
struct stream_checking_allocator
{
  using value_type = char;
  using pointer    = thrust::cuda::pointer<char>;

  pointer allocate(std::size_t n)
  {
    void* ptr = nullptr;
    REQUIRE(cudaMalloc(&ptr, n) == cudaSuccess);
    return pointer(static_cast<char*>(ptr));
  }

  void deallocate(pointer ptr, std::size_t)
  {
    freed_while_busy |= cudaStreamQuery(stream) != cudaSuccess;
    (void) cudaFree(ptr.get());
  }

  cudaStream_t stream{};
  bool freed_while_busy = false;
};

// radix sort must not return its temporary storage to the allocator before the sort has finished
TEST_CASE("TestRadixSortFreesTemporaryStorageAfterCompletion", "[sort]")
{
  thrust::device_vector<int> keys(1 << 24); // large enough that the sort outlives the call into CUB

  cudaStream_t stream{};
  REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
  stream_checking_allocator alloc{stream};

  thrust::sort(thrust::cuda::par(alloc).on(stream), keys.begin(), keys.end());
  REQUIRE(!alloc.freed_while_busy);

  REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}
