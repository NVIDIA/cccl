#include <thrust/device_vector.h> // IWYU pragma: keep
#include <thrust/execution_policy.h> // IWYU pragma: keep
#include <thrust/host_vector.h> // IWYU pragma: keep
#include <thrust/sort.h> // IWYU pragma: keep
#include <thrust/transform.h> // IWYU pragma: keep

#include <cuda/std/utility> // IWYU pragma: keep

#include <cstddef> // IWYU pragma: keep

#include <unittest/unittest.h> // IWYU pragma: keep

#ifdef THRUST_TEST_DEVICE_SIDE
template <typename ExecutionPolicy, typename Iterator>
__global__ void stable_sort_kernel(ExecutionPolicy exec, Iterator first, Iterator last)
{
  thrust::stable_sort(exec, first, last);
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
void TestPairStableSortDevice(ExecutionPolicy exec)
{
  size_t n = 10000;
  using P  = cuda::std::pair<int, int>;

  thrust::host_vector<int> h_p1 = unittest::random_integers<int>(n);
  thrust::host_vector<int> h_p2 = unittest::random_integers<int>(n);
  thrust::host_vector<P> h_pairs(n);

  // zip up pairs on the host
  thrust::transform(h_p1.begin(), h_p1.end(), h_p2.begin(), h_pairs.begin(), make_pair_functor());

  thrust::device_vector<P> d_pairs = h_pairs;

  stable_sort_kernel<<<1, 1>>>(exec, d_pairs.begin(), d_pairs.end());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  // sort on the host
  thrust::stable_sort(h_pairs.begin(), h_pairs.end());

  REQUIRE((h_pairs == d_pairs));
};

TEST_CASE("TestPairStableSortDeviceSeq", "[pair_sort]")
{
  TestPairStableSortDevice(thrust::seq);
}

TEST_CASE("TestPairStableSortDeviceDevice", "[pair_sort]")
{
  TestPairStableSortDevice(thrust::device);
}
#endif
