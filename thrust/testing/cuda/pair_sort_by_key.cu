#include <thrust/device_vector.h> // IWYU pragma: keep
#include <thrust/execution_policy.h> // IWYU pragma: keep
#include <thrust/host_vector.h> // IWYU pragma: keep
#include <thrust/sequence.h> // IWYU pragma: keep
#include <thrust/sort.h> // IWYU pragma: keep
#include <thrust/transform.h> // IWYU pragma: keep

#include <cuda/std/utility> // IWYU pragma: keep

#include <cstddef> // IWYU pragma: keep

#include <unittest/unittest.h> // IWYU pragma: keep

#ifdef THRUST_TEST_DEVICE_SIDE
template <typename ExecutionPolicy, typename Iterator1, typename Iterator2>
__global__ void
stable_sort_by_key_kernel(ExecutionPolicy exec, Iterator1 keys_first, Iterator1 keys_last, Iterator2 values_first)
{
  thrust::stable_sort_by_key(exec, keys_first, keys_last, values_first);
}

struct make_pair_functor
{
  template <typename T1, typename T2>
  _CCCL_HOST_DEVICE cuda::std::pair<T1, T2> operator()(const T1& x, const T2& y)
  {
    return cuda::std::make_pair(x, y);
  } // end operator()()
}; // end make_pair_functor

template <typename ExecutionPolicy>
void TestPairStableSortByKeyDevice(ExecutionPolicy exec)
{
  size_t n = 10000;
  using P  = cuda::std::pair<int, int>;

  // host arrays
  thrust::host_vector<int> h_p1 = unittest::random_integers<int>(n);
  thrust::host_vector<int> h_p2 = unittest::random_integers<int>(n);
  thrust::host_vector<P> h_pairs(n);

  thrust::host_vector<int> h_values(n);
  thrust::sequence(h_values.begin(), h_values.end());

  // zip up pairs on the host
  thrust::transform(h_p1.begin(), h_p1.end(), h_p2.begin(), h_pairs.begin(), make_pair_functor());

  // device arrays
  thrust::device_vector<P> d_pairs    = h_pairs;
  thrust::device_vector<int> d_values = h_values;

  // sort on the device
  stable_sort_by_key_kernel<<<1, 1>>>(exec, d_pairs.begin(), d_pairs.end(), d_values.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  // sort on the host
  thrust::stable_sort_by_key(h_pairs.begin(), h_pairs.end(), h_values.begin());

  REQUIRE((h_pairs == d_pairs));
  REQUIRE(h_values == d_values);
};

TEST_CASE("TestPairStableSortByKeyDeviceSeq", "[pair_sort_by_key]")
{
  TestPairStableSortByKeyDevice(thrust::seq);
}

TEST_CASE("TestPairStableSortByKeyDeviceDevice", "[pair_sort_by_key]")
{
  TestPairStableSortByKeyDevice(thrust::device);
}
#endif
