#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <cuda/std/functional>

#include <cstddef>

#include <unittest/unittest.h>

template <typename T>
struct TestTransformOutputIteratorReduceByKey
{
  void operator()(const size_t n)
  {
    thrust::host_vector<T> h_keys = unittest::random_samples<T>(n);
    thrust::sort(h_keys.begin(), h_keys.end());
    thrust::device_vector<T> d_keys = h_keys;

    thrust::host_vector<T> h_values   = unittest::random_samples<T>(n);
    thrust::device_vector<T> d_values = h_values;

    thrust::host_vector<T> h_result(n);
    thrust::device_vector<T> d_result(n);

    // run on host
    thrust::reduce_by_key(
      thrust::host,
      h_keys.begin(),
      h_keys.end(),
      thrust::make_transform_iterator(h_values.begin(), ::cuda::std::negate<T>()),
      thrust::discard_iterator<T>{},
      h_result.begin());
    // run on device
    thrust::reduce_by_key(
      thrust::device,
      d_keys.begin(),
      d_keys.end(),
      d_values.begin(),
      thrust::discard_iterator<T>{},
      thrust::make_transform_output_iterator(d_result.begin(), ::cuda::std::negate<T>()));

    REQUIRE(h_result == d_result);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestTransformOutputIteratorReduceByKey, SignedIntegralTypes);

TEST_CASE("TestTransformOutputIteratorReduceByKeyLongSegments", "[reduce_by_key]")
{
  // Segments longer than the intervals of the parallel TBB implementation, so partial sums are carried over
  // intervals, including intervals that produce no output
  constexpr int n              = 100000;
  constexpr int segment_length = 25000;
  constexpr int num_segments   = n / segment_length;

  thrust::host_vector<int> h_keys(n);
  for (int i = 0; i < n; ++i)
  {
    h_keys[i] = i / segment_length;
  }
  thrust::device_vector<int> d_keys = h_keys;
  thrust::device_vector<int> d_values(n, 1);

  thrust::device_vector<int> d_keys_result(num_segments);
  thrust::device_vector<int> d_values_result(num_segments);

  const auto ends = thrust::reduce_by_key(
    thrust::device,
    d_keys.begin(),
    d_keys.end(),
    d_values.begin(),
    d_keys_result.begin(),
    thrust::make_transform_output_iterator(d_values_result.begin(), ::cuda::std::negate<int>()));

  REQUIRE(ends.first == d_keys_result.end());
  REQUIRE(ends.second.base() == d_values_result.end());
  REQUIRE(d_keys_result == (thrust::device_vector<int>{0, 1, 2, 3}));
  REQUIRE(d_values_result == thrust::device_vector<int>(num_segments, -segment_length));
}
