#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h> // IWYU pragma: keep
#include <thrust/inner_product.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cstddef> // IWYU pragma: keep

#include <unittest/unittest.h>

#ifdef THRUST_TEST_DEVICE_SIDE
template <typename ExecutionPolicy, typename Iterator1, typename Iterator2, typename T, typename Iterator3>
__global__ void inner_product_kernel(
  ExecutionPolicy exec, Iterator1 first1, Iterator1 last1, Iterator2 first2, T init, Iterator3 result)
{
  *result = thrust::inner_product(exec, first1, last1, first2, init);
}

template <typename ExecutionPolicy>
void TestInnerProductDevice(ExecutionPolicy exec)
{
  size_t n = 1000;

  thrust::host_vector<int> h_v1 = unittest::random_integers<int>(n);
  thrust::host_vector<int> h_v2 = unittest::random_integers<int>(n);

  thrust::device_vector<int> d_v1 = h_v1;
  thrust::device_vector<int> d_v2 = h_v2;

  thrust::device_vector<int> result(1);

  int init = 13;

  int expected = thrust::inner_product(h_v1.begin(), h_v1.end(), h_v2.begin(), init);

  inner_product_kernel<<<1, 1>>>(exec, d_v1.begin(), d_v1.end(), d_v2.begin(), init, result.begin());
  {
    cudaError_t const err = cudaDeviceSynchronize();
    REQUIRE(cudaSuccess == err);
  }

  REQUIRE(expected == result[0]);
}

TEST_CASE("TestInnerProductDeviceSeq", "[inner_product]")
{
  TestInnerProductDevice(thrust::seq);
}

TEST_CASE("TestInnerProductDeviceDevice", "[inner_product]")
{
  TestInnerProductDevice(thrust::device);
}
#endif

TEST_CASE("TestInnerProductCudaStreams", "[inner_product]")
{
  thrust::device_vector<int> v1 = {1, -2, 3};
  thrust::device_vector<int> v2 = {-4, 5, 6};

  cudaStream_t s;
  REQUIRE(cudaSuccess == cudaStreamCreate(&s));

  const int init   = 3;
  const int result = thrust::inner_product(thrust::cuda::par.on(s), v1.begin(), v1.end(), v2.begin(), init);
  REQUIRE(result == 7);

  REQUIRE(cudaSuccess == cudaStreamDestroy(s));
}
