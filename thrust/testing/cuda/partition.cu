#include <thrust/count.h> // IWYU pragma: keep
#include <thrust/device_vector.h>
#include <thrust/equal.h> // IWYU pragma: keep
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h> // IWYU pragma: keep
#include <thrust/iterator/discard_iterator.h> // IWYU pragma: keep
#include <thrust/iterator/transform_iterator.h> // IWYU pragma: keep
#include <thrust/partition.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cuda/functional>
#include <cuda/std/iterator>
#include <cuda/std/utility>

#include <cstddef> // IWYU pragma: keep

#include "thrust/detail/raw_pointer_cast.h" // IWYU pragma: keep
#include <unittest/unittest.h>

template <typename T>
struct mod_n
{
  T mod;
  bool negate;
  _CCCL_HOST_DEVICE bool operator()(T x)
  {
    return (x % mod == 0) ? (!negate) : negate;
  }
};

template <typename T>
struct multiply_n
{
  T multiplier;
  _CCCL_HOST_DEVICE T operator()(T x)
  {
    return x * multiplier;
  }
};

#ifdef THRUST_TEST_DEVICE_SIDE
template <typename ExecutionPolicy, typename Iterator1, typename Predicate, typename Iterator2>
__global__ void partition_kernel(ExecutionPolicy exec, Iterator1 first, Iterator1 last, Predicate pred, Iterator2 result)
{
  *result = thrust::partition(exec, first, last, pred);
}

template <typename ExecutionPolicy>
void TestPartitionDevice(ExecutionPolicy exec)
{
  using T        = int;
  using iterator = typename thrust::device_vector<T>::iterator;

  thrust::device_vector<T> data(5);
  data[0] = 1;
  data[1] = 2;
  data[2] = 1;
  data[3] = 1;
  data[4] = 2;

  thrust::device_vector<iterator> result(1);

  partition_kernel<<<1, 1>>>(exec, data.begin(), data.end(), cuda::__is_even{}, result.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  thrust::device_vector<T> ref(5);
  ref[0] = 2;
  ref[1] = 2;
  ref[2] = 1;
  ref[3] = 1;
  ref[4] = 1;

  REQUIRE(2 == (iterator) result[0] - data.begin());
  REQUIRE(ref == data);
}

TEST_CASE("TestPartitionDeviceSeq", "[partition]")
{
  TestPartitionDevice(thrust::seq);
}

TEST_CASE("TestPartitionDeviceDevice", "[partition]")
{
  TestPartitionDevice(thrust::device);
}

TEST_CASE("TestPartitionDeviceNoSync", "[partition]")
{
  TestPartitionDevice(thrust::cuda::par_nosync);
}

template <typename ExecutionPolicy, typename Iterator1, typename Iterator2, typename Predicate, typename Iterator3>
__global__ void partition_kernel(
  ExecutionPolicy exec, Iterator1 first, Iterator1 last, Iterator2 stencil_first, Predicate pred, Iterator3 result)
{
  *result = thrust::partition(exec, first, last, stencil_first, pred);
}

template <typename ExecutionPolicy>
void TestPartitionStencilDevice(ExecutionPolicy exec)
{
  using T        = int;
  using iterator = typename thrust::device_vector<T>::iterator;

  thrust::device_vector<T> data(5);
  data[0] = 0;
  data[1] = 1;
  data[2] = 0;
  data[3] = 0;
  data[4] = 1;

  thrust::device_vector<T> stencil(5);
  stencil[0] = 1;
  stencil[1] = 2;
  stencil[2] = 1;
  stencil[3] = 1;
  stencil[4] = 2;

  thrust::device_vector<iterator> result(1);

  partition_kernel<<<1, 1>>>(exec, data.begin(), data.end(), stencil.begin(), cuda::__is_even{}, result.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  thrust::device_vector<T> ref(5);
  ref[0] = 1;
  ref[1] = 1;
  ref[2] = 0;
  ref[3] = 0;
  ref[4] = 0;

  REQUIRE(2 == (iterator) result[0] - data.begin());
  REQUIRE(ref == data);
}

TEST_CASE("TestPartitionStencilDeviceSeq", "[partition]")
{
  TestPartitionStencilDevice(thrust::seq);
}

TEST_CASE("TestPartitionStencilDeviceDevice", "[partition]")
{
  TestPartitionStencilDevice(thrust::device);
}

TEST_CASE("TestPartitionStencilDeviceNoSync", "[partition]")
{
  TestPartitionStencilDevice(thrust::cuda::par_nosync);
}

template <typename ExecutionPolicy,
          typename Iterator1,
          typename Iterator2,
          typename Iterator3,
          typename Predicate,
          typename Iterator4>
__global__ void partition_copy_kernel(
  ExecutionPolicy exec,
  Iterator1 first,
  Iterator1 last,
  Iterator2 true_result,
  Iterator3 false_result,
  Predicate pred,
  Iterator4 result)
{
  *result = thrust::partition_copy(exec, first, last, true_result, false_result, pred);
}

template <typename ExecutionPolicy>
void TestPartitionCopyDevice(ExecutionPolicy exec)
{
  using T        = int;
  using iterator = thrust::device_vector<T>::iterator;

  thrust::device_vector<T> data(5);
  data[0] = 1;
  data[1] = 2;
  data[2] = 1;
  data[3] = 1;
  data[4] = 2;

  thrust::device_vector<int> true_results(2);
  thrust::device_vector<int> false_results(3);

  using pair_type = cuda::std::pair<iterator, iterator>;
  thrust::device_vector<pair_type> iterators(1);

  partition_copy_kernel<<<1, 1>>>(
    exec, data.begin(), data.end(), true_results.begin(), false_results.begin(), cuda::__is_even{}, iterators.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  thrust::device_vector<T> true_ref(2);
  true_ref[0] = 2;
  true_ref[1] = 2;

  thrust::device_vector<T> false_ref(3);
  false_ref[0] = 1;
  false_ref[1] = 1;
  false_ref[2] = 1;

  pair_type ends = iterators[0];

  REQUIRE(2 == ends.first - true_results.begin());
  REQUIRE(3 == ends.second - false_results.begin());
  REQUIRE(true_ref == true_results);
  REQUIRE(false_ref == false_results);
}

TEST_CASE("TestPartitionCopyDeviceSeq", "[partition]")
{
  TestPartitionCopyDevice(thrust::seq);
}

TEST_CASE("TestPartitionCopyDeviceDevice", "[partition]")
{
  TestPartitionCopyDevice(thrust::device);
}

TEST_CASE("TestPartitionCopyDeviceNoSync", "[partition]")
{
  TestPartitionCopyDevice(thrust::cuda::par_nosync);
}

template <typename ExecutionPolicy,
          typename Iterator1,
          typename Iterator2,
          typename Iterator3,
          typename Iterator4,
          typename Predicate,
          typename Iterator5>
__global__ void partition_copy_kernel(
  ExecutionPolicy exec,
  Iterator1 first,
  Iterator1 last,
  Iterator2 stencil_first,
  Iterator3 true_result,
  Iterator4 false_result,
  Predicate pred,
  Iterator5 result)
{
  *result = thrust::partition_copy(exec, first, last, stencil_first, true_result, false_result, pred);
}

template <typename ExecutionPolicy>
void TestPartitionCopyStencilDevice(ExecutionPolicy exec)
{
  using T = int;

  thrust::device_vector<int> data(5);
  data[0] = 0;
  data[1] = 1;
  data[2] = 0;
  data[3] = 0;
  data[4] = 1;

  thrust::device_vector<int> stencil(5);
  stencil[0] = 1;
  stencil[1] = 2;
  stencil[2] = 1;
  stencil[3] = 1;
  stencil[4] = 2;

  thrust::device_vector<int> true_results(2);
  thrust::device_vector<int> false_results(3);

  using iterator  = typename thrust::device_vector<int>::iterator;
  using pair_type = cuda::std::pair<iterator, iterator>;
  thrust::device_vector<pair_type> iterators(1);

  partition_copy_kernel<<<1, 1>>>(
    exec,
    data.begin(),
    data.end(),
    stencil.begin(),
    true_results.begin(),
    false_results.begin(),
    cuda::__is_even{},
    iterators.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  pair_type ends = iterators[0];

  thrust::device_vector<int> true_ref(2);
  true_ref[0] = 1;
  true_ref[1] = 1;

  thrust::device_vector<int> false_ref(3);
  false_ref[0] = 0;
  false_ref[1] = 0;
  false_ref[2] = 0;

  REQUIRE(2 == ends.first - true_results.begin());
  REQUIRE(3 == ends.second - false_results.begin());
  REQUIRE(true_ref == true_results);
  REQUIRE(false_ref == false_results);
}

TEST_CASE("TestPartitionCopyStencilDeviceSeq", "[partition]")
{
  TestPartitionCopyStencilDevice(thrust::seq);
}

TEST_CASE("TestPartitionCopyStencilDeviceDevice", "[partition]")
{
  TestPartitionCopyStencilDevice(thrust::device);
}

TEST_CASE("TestPartitionCopyStencilDeviceNoSync", "[partition]")
{
  TestPartitionCopyStencilDevice(thrust::cuda::par_nosync);
}

template <typename ExecutionPolicy, typename Iterator1, typename Predicate, typename Iterator2>
__global__ void
stable_partition_kernel(ExecutionPolicy exec, Iterator1 first, Iterator1 last, Predicate pred, Iterator2 result)
{
  *result = thrust::stable_partition(exec, first, last, pred);
}

template <typename ExecutionPolicy>
void TestStablePartitionDevice(ExecutionPolicy exec)
{
  using T        = int;
  using iterator = typename thrust::device_vector<T>::iterator;

  thrust::device_vector<T> data(5);
  data[0] = 1;
  data[1] = 2;
  data[2] = 1;
  data[3] = 1;
  data[4] = 2;

  thrust::device_vector<iterator> result(1);

  stable_partition_kernel<<<1, 1>>>(exec, data.begin(), data.end(), cuda::__is_even{}, result.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  thrust::device_vector<T> ref(5);
  ref[0] = 2;
  ref[1] = 2;
  ref[2] = 1;
  ref[3] = 1;
  ref[4] = 1;

  REQUIRE(2 == (iterator) result[0] - data.begin());
  REQUIRE(ref == data);
}

TEST_CASE("TestStablePartitionDeviceSeq", "[partition]")
{
  TestStablePartitionDevice(thrust::seq);
}

TEST_CASE("TestStablePartitionDeviceDevice", "[partition]")
{
  TestStablePartitionDevice(thrust::device);
}

TEST_CASE("TestStablePartitionDeviceNoSync", "[partition]")
{
  TestStablePartitionDevice(thrust::cuda::par_nosync);
}

template <typename ExecutionPolicy, typename Iterator1, typename Iterator2, typename Predicate, typename Iterator3>
__global__ void stable_partition_kernel(
  ExecutionPolicy exec, Iterator1 first, Iterator1 last, Iterator2 stencil_first, Predicate pred, Iterator3 result)
{
  *result = thrust::stable_partition(exec, first, last, stencil_first, pred);
}

template <typename ExecutionPolicy>
void TestStablePartitionStencilDevice(ExecutionPolicy exec)
{
  using T        = int;
  using iterator = typename thrust::device_vector<T>::iterator;

  thrust::device_vector<T> data(5);
  data[0] = 0;
  data[1] = 1;
  data[2] = 0;
  data[3] = 0;
  data[4] = 1;

  thrust::device_vector<T> stencil(5);
  stencil[0] = 1;
  stencil[1] = 2;
  stencil[2] = 1;
  stencil[3] = 1;
  stencil[4] = 2;

  thrust::device_vector<iterator> result(1);

  stable_partition_kernel<<<1, 1>>>(exec, data.begin(), data.end(), stencil.begin(), cuda::__is_even{}, result.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  thrust::device_vector<T> ref(5);
  ref[0] = 1;
  ref[1] = 1;
  ref[2] = 0;
  ref[3] = 0;
  ref[4] = 0;

  REQUIRE(2 == (iterator) result[0] - data.begin());
  REQUIRE(ref == data);
}

TEST_CASE("TestStablePartitionStencilDeviceSeq", "[partition]")
{
  TestStablePartitionStencilDevice(thrust::seq);
}

TEST_CASE("TestStablePartitionStencilDeviceDevice", "[partition]")
{
  TestStablePartitionStencilDevice(thrust::device);
}

TEST_CASE("TestStablePartitionStencilDeviceNoSync", "[partition]")
{
  TestStablePartitionStencilDevice(thrust::cuda::par_nosync);
}

template <typename ExecutionPolicy,
          typename Iterator1,
          typename Iterator2,
          typename Iterator3,
          typename Predicate,
          typename Iterator4>
__global__ void stable_partition_copy_kernel(
  ExecutionPolicy exec,
  Iterator1 first,
  Iterator1 last,
  Iterator2 true_result,
  Iterator3 false_result,
  Predicate pred,
  Iterator4 result)
{
  *result = thrust::stable_partition_copy(exec, first, last, true_result, false_result, pred);
}

template <typename ExecutionPolicy>
void TestStablePartitionCopyDevice(ExecutionPolicy exec)
{
  using T        = int;
  using iterator = thrust::device_vector<T>::iterator;

  thrust::device_vector<T> data(5);
  data[0] = 1;
  data[1] = 2;
  data[2] = 1;
  data[3] = 1;
  data[4] = 2;

  thrust::device_vector<int> true_results(2);
  thrust::device_vector<int> false_results(3);

  using pair_type = cuda::std::pair<iterator, iterator>;
  thrust::device_vector<pair_type> iterators(1);

  stable_partition_copy_kernel<<<1, 1>>>(
    exec, data.begin(), data.end(), true_results.begin(), false_results.begin(), cuda::__is_even{}, iterators.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  thrust::device_vector<T> true_ref(2);
  true_ref[0] = 2;
  true_ref[1] = 2;

  thrust::device_vector<T> false_ref(3);
  false_ref[0] = 1;
  false_ref[1] = 1;
  false_ref[2] = 1;

  pair_type ends = iterators[0];

  REQUIRE(2 == ends.first - true_results.begin());
  REQUIRE(3 == ends.second - false_results.begin());
  REQUIRE(true_ref == true_results);
  REQUIRE(false_ref == false_results);
}

TEST_CASE("TestStablePartitionCopyDeviceSeq", "[partition]")
{
  TestStablePartitionCopyDevice(thrust::seq);
}

TEST_CASE("TestStablePartitionCopyDeviceDevice", "[partition]")
{
  TestStablePartitionCopyDevice(thrust::device);
}

TEST_CASE("TestStablePartitionCopyDeviceNoSync", "[partition]")
{
  TestStablePartitionCopyDevice(thrust::cuda::par_nosync);
}

template <typename ExecutionPolicy,
          typename Iterator1,
          typename Iterator2,
          typename Iterator3,
          typename Iterator4,
          typename Predicate,
          typename Iterator5>
__global__ void stable_partition_copy_kernel(
  ExecutionPolicy exec,
  Iterator1 first,
  Iterator1 last,
  Iterator2 stencil_first,
  Iterator3 true_result,
  Iterator4 false_result,
  Predicate pred,
  Iterator5 result)
{
  *result = thrust::stable_partition_copy(exec, first, last, stencil_first, true_result, false_result, pred);
}

template <typename ExecutionPolicy>
void TestStablePartitionCopyStencilDevice(ExecutionPolicy exec)
{
  using T = int;

  thrust::device_vector<int> data(5);
  data[0] = 0;
  data[1] = 1;
  data[2] = 0;
  data[3] = 0;
  data[4] = 1;

  thrust::device_vector<int> stencil(5);
  stencil[0] = 1;
  stencil[1] = 2;
  stencil[2] = 1;
  stencil[3] = 1;
  stencil[4] = 2;

  thrust::device_vector<int> true_results(2);
  thrust::device_vector<int> false_results(3);

  using iterator  = typename thrust::device_vector<int>::iterator;
  using pair_type = cuda::std::pair<iterator, iterator>;
  thrust::device_vector<pair_type> iterators(1);

  stable_partition_copy_kernel<<<1, 1>>>(
    exec,
    data.begin(),
    data.end(),
    stencil.begin(),
    true_results.begin(),
    false_results.begin(),
    cuda::__is_even{},
    iterators.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  pair_type ends = iterators[0];

  thrust::device_vector<int> true_ref(2);
  true_ref[0] = 1;
  true_ref[1] = 1;

  thrust::device_vector<int> false_ref(3);
  false_ref[0] = 0;
  false_ref[1] = 0;
  false_ref[2] = 0;

  REQUIRE(2 == ends.first - true_results.begin());
  REQUIRE(3 == ends.second - false_results.begin());
  REQUIRE(true_ref == true_results);
  REQUIRE(false_ref == false_results);
}

TEST_CASE("TestStablePartitionCopyStencilDeviceSeq", "[partition]")
{
  TestStablePartitionCopyStencilDevice(thrust::seq);
}

TEST_CASE("TestStablePartitionCopyStencilDeviceDevice", "[partition]")
{
  TestStablePartitionCopyStencilDevice(thrust::device);
}

TEST_CASE("TestStablePartitionCopyStencilDeviceNoSync", "[partition]")
{
  TestStablePartitionCopyStencilDevice(thrust::cuda::par_nosync);
}

void TestPartitionIfWithMagnitude(int magnitude)
{
  using offset_t = std::size_t;

  // Prepare input
  offset_t num_items = offset_t{1ull} << magnitude;
  thrust::counting_iterator<offset_t> begin(offset_t{0});
  auto end = begin + num_items;
  thrust::counting_iterator<offset_t> stencil(offset_t{0});
  REQUIRE(static_cast<offset_t>(::cuda::std::distance(begin, end)) == num_items);

  // Run algorithm on large number of items
  offset_t match_every_nth      = 1000000;
  offset_t expected_num_written = (num_items + match_every_nth - 1) / match_every_nth;

  // Tests input is correctly dereferenced for large offsets and selected items are correctly written
  {
    // Initialize input
    thrust::device_vector<offset_t> partitioned_out(expected_num_written);

    // Run test
    constexpr bool negate_matches = false;
    auto select_op                = mod_n<offset_t>{match_every_nth, negate_matches};
    auto partitioned_out_ends =
      thrust::stable_partition_copy(begin, end, partitioned_out.begin(), thrust::make_discard_iterator(), select_op);
    const auto selected_out_end = partitioned_out_ends.first;

    // Ensure number of selected items are correct
    const offset_t num_selected_out =
      static_cast<offset_t>(::cuda::std::distance(partitioned_out.begin(), selected_out_end));
    REQUIRE(num_selected_out == expected_num_written);
    partitioned_out.resize(expected_num_written);

    // Ensure selected items are correct
    auto expected_out_it     = thrust::make_transform_iterator(begin, multiply_n<offset_t>{match_every_nth});
    bool all_results_correct = thrust::equal(partitioned_out.begin(), partitioned_out.end(), expected_out_it);
    REQUIRE(all_results_correct);
  }

  // Tests input is correctly dereferenced for large offsets and rejected items are correctly written
  {
    // Initialize input
    thrust::device_vector<offset_t> partitioned_out(expected_num_written);

    // Run test
    constexpr bool negate_matches = true;
    auto select_op                = mod_n<offset_t>{match_every_nth, negate_matches};
    const auto partitioned_out_ends =
      thrust::stable_partition_copy(begin, end, thrust::make_discard_iterator(), partitioned_out.begin(), select_op);
    const auto rejected_out_end = partitioned_out_ends.second;

    // Ensure number of rejected items are correct
    const offset_t num_rejected_out =
      static_cast<offset_t>(::cuda::std::distance(partitioned_out.begin(), rejected_out_end));
    REQUIRE(num_rejected_out == expected_num_written);
    partitioned_out.resize(expected_num_written);

    // Ensure rejected items are correct
    auto expected_out_it     = thrust::make_transform_iterator(begin, multiply_n<offset_t>{match_every_nth});
    bool all_results_correct = thrust::equal(partitioned_out.begin(), partitioned_out.end(), expected_out_it);
    REQUIRE(all_results_correct);
  }
}

TEST_CASE("TestPartitionIfWithLargeNumberOfItems", "[partition]")
{
  TestPartitionIfWithMagnitude(30);
  // These require 64-bit dispatches even when magnitude < 32.
#  ifndef THRUST_FORCE_32_BIT_OFFSET_TYPE
  TestPartitionIfWithMagnitude(31);
  TestPartitionIfWithMagnitude(32);
  TestPartitionIfWithMagnitude(33);
#  endif
}
#endif

template <typename ExecutionPolicy>
void test_partition_cuda_streams(ExecutionPolicy policy)
{
  using Vector   = thrust::device_vector<int>;
  using T        = Vector::value_type;
  using Iterator = Vector::iterator;

  Vector data(5);
  data[0] = 1;
  data[1] = 2;
  data[2] = 1;
  data[3] = 1;
  data[4] = 2;

  cudaStream_t s;
  REQUIRE(cudaSuccess == cudaStreamCreate(&s));

  const auto streampolicy = policy.on(s);

  const Iterator iter = thrust::partition(streampolicy, data.begin(), data.end(), cuda::__is_even{});

  Vector ref(5);
  ref[0] = 2;
  ref[1] = 2;
  ref[2] = 1;
  ref[3] = 1;
  ref[4] = 1;

  REQUIRE(iter - data.begin() == 2);
  REQUIRE(data == ref);

  REQUIRE(cudaSuccess == cudaStreamDestroy(s));
}

TEST_CASE("TestPartitionCudaStreamsSync", "[partition]")
{
  test_partition_cuda_streams(thrust::cuda::par);
}

TEST_CASE("TestPartitionCudaStreamsNoSync", "[partition]")
{
  test_partition_cuda_streams(thrust::cuda::par_nosync);
}
